"""Minimal OpenAI Chat-Completions-compatible HTTP adapter configured via INI."""

import json
import configparser
from pathlib import Path
from time import perf_counter, sleep
from threading import Event, Thread
import math
from http.client import HTTPException
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from ..domain import ContractError, ErrorCode
from .provider import ProviderResponse


def ini_text(value):
    """Accept plain INI values and the quoted strings commonly copied from YAML."""
    value = value.strip()
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        return value[1:-1]
    return value


class HttpProvider:
    def __init__(self, config):
        path = Path(config["config_file"])
        self.config_path = path
        parser = configparser.ConfigParser(interpolation=None)
        try:
            with path.open(encoding="utf-8-sig") as source:
                parser.read_file(source)
            llm = parser["llm"]
            self.api_key = ini_text(llm.get("api_key", ""))
            self.base_url = ini_text(llm.get("base_url", "")).rstrip("/")
            self.model = ini_text(llm.get("model", ""))
            self.timeout_seconds = llm.getfloat("timeout_seconds", 600)
            self.max_retries = llm.getint("max_retries", 3)
            self.retry_delay_seconds = llm.getfloat("retry_delay_seconds", 2)
            if self.max_retries < 0 or not math.isfinite(self.retry_delay_seconds) or self.retry_delay_seconds < 0:
                raise ValueError("Retry count and delay must be nonnegative")
            self.request_extra = {name: json.loads(value) for name, value in parser.items("request")} if parser.has_section("request") else {}
            self.request_extra.setdefault("stream", True)
        except (OSError, configparser.Error, KeyError, ValueError) as exc:
            # Config parse errors may quote source lines containing the key.
            raise ContractError(ErrorCode.PROVIDER, "response_parse", f"Cannot load API config {path} ({type(exc).__name__})") from exc

    def public_config(self):
        """Record effective request settings without copying the credential."""
        return {"base_url": self.base_url, "model": self.model, "timeout_seconds": self.timeout_seconds,
                "max_retries": self.max_retries, "retry_delay_seconds": self.retry_delay_seconds,
                "request_extra": self.request_extra}

    def _read_stream(self, response, role, started, progress):
        """拼接 SSE 正文；思考只计字符，不混入待解析的 G/S JSON。"""
        parts, usage, data_lines = [], {}, []
        finish_reason = None
        first_event = True
        done = False
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
                continue
            if line or not data_lines:  # 忽略 SSE 注释、心跳和其他字段。
                continue
            data = "\n".join(data_lines)
            data_lines.clear()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                detail = json.dumps(chunk["error"], ensure_ascii=False).replace(self.api_key, "<REDACTED>")[:1000]
                low = detail.lower()
                if any(k in low for k in ("upstream_error", "temporarily unavailable", "overloaded", "rate_limit", "server_error", "timeout", "502", "503", "504", "520", "522", "524")):
                    raise HTTPException(f"Transient stream error: {detail}")
                raise ContractError(ErrorCode.PROVIDER, "response_parse", f"Provider stream error: {detail}", role)
            if first_event:
                print(f"[LLM] {role}: first stream event at {perf_counter() - started:.1f}s.", flush=True)
                progress["stage"] = "receiving stream events"
                first_event = False
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                for field, counter in (("reasoning_content", "thinking_chars"), ("content", "content_chars")):
                    fragment = delta.get(field)
                    if not fragment:
                        continue
                    if not isinstance(fragment, str):
                        raise ValueError(f"Expected string delta.{field}")
                    if progress[counter] == 0:
                        print(f"[LLM] {role}: first {field} at {perf_counter() - started:.1f}s.", flush=True)
                    progress[counter] += len(fragment)
                    progress["stage"] = "receiving content" if progress["content_chars"] else "receiving thinking"
                    if field == "content":
                        parts.append(fragment)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
        # 无结束标志的 EOF 属于传输中断，交给原有网络重试；新尝试从空正文开始。
        if not done:
            raise HTTPException("Stream ended before [DONE]")
        if finish_reason != "stop":
            raise ContractError(ErrorCode.PROVIDER, "response_parse",
                                f"Provider stream did not finish normally (finish_reason={finish_reason}); partial output discarded.", role)
        text = "".join(parts)
        if not text.strip():
            raise ContractError(ErrorCode.PROVIDER, "response_parse", "Provider stream completed without content", role)
        return {"choices": [{"message": {"content": text}}], "usage": usage}

    def _request(self, request, role):
        """网络重试复用原消息，不占用 ModuleAgent 的格式修复次数。"""
        for attempt in range(self.max_retries + 1):
            started = perf_counter()
            progress = {"stage": "waiting for response headers", "thinking_chars": 0, "content_chars": 0}
            stopped = Event()

            def report_progress():
                while not stopped.wait(30):
                    print(f"[LLM] {role}: attempt {attempt + 1}/{self.max_retries + 1}, "
                          f"{perf_counter() - started:.1f}s; {progress['stage']}; "
                          f"thinking chars={progress['thinking_chars']}, content chars={progress['content_chars']}.", flush=True)

            reporter = Thread(target=report_progress, daemon=True)
            reporter.start()
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    print(f"[LLM] {role}: response headers received at {perf_counter() - started:.1f}s.", flush=True)
                    if self.request_extra.get("stream", True):
                        progress["stage"] = "waiting for first stream event"
                        return self._read_stream(response, role, started, progress)
                    progress["stage"] = "waiting for complete JSON response"
                    return json.load(response)
            except HTTPError as exc:
                if exc.code not in (408, 429, 500, 502, 503, 504, 520, 522, 524) or attempt == self.max_retries:
                    raise
                reason = f"HTTP {exc.code}"
                exc.close()
            except (URLError, TimeoutError, HTTPException, OSError) as exc:
                if attempt == self.max_retries:
                    raise
                reason = type(exc).__name__
            finally:
                stopped.set()
                reporter.join()
            print(f"[LLM] {role}: {reason}; retry {attempt + 1}/{self.max_retries} "
                  f"in {self.retry_delay_seconds:g}s...", flush=True)
            sleep(self.retry_delay_seconds)

    def generate(self, *, role, messages):
        if not self.api_key or not self.base_url or not self.model:
            raise ContractError(ErrorCode.PROVIDER, "response_parse", "Fill api_key, base_url and model in the [llm] section of your API config", role)
        endpoint = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        body = {**self.request_extra, "model": self.model, "messages": messages}
        body.setdefault("stream", True)
        if body["stream"]:
            body.setdefault("stream_options", {"include_usage": True})
        request = Request(endpoint, data=json.dumps(body).encode("utf-8"),
                          headers={
                              "Content-Type": "application/json",
                              "Accept": "text/event-stream" if body["stream"] else "application/json",
                              "Authorization": f"Bearer {self.api_key}",
                              "User-Agent": "OpenAI/Python 1.0",
                          })
        started = perf_counter()
        print(f"[LLM] {role}: requesting {self.model}; stream={body['stream']}; "
              f"API socket timeout={self.timeout_seconds:g}s. Waiting for response...", flush=True)
        try:
            payload = self._request(request, role)
            text = payload["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("Expected message.content string")
        except HTTPError as exc:
            detail = ""
            try:
                error_body = json.loads(exc.read(16384).decode("utf-8"))
                error = error_body.get("error", {})
                if isinstance(error, dict):
                    detail = f"code={error.get('code', '')}; message={error.get('message', '')}"
                    detail = detail.replace(self.api_key, "<REDACTED>")[:1000]
            except (ValueError, OSError):
                pass
            finally:
                exc.close()
            raise ContractError(ErrorCode.PROVIDER, "response_parse", f"Provider HTTP status {exc.code}. {detail}".strip(), role) from exc
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                raise ContractError(
                    ErrorCode.TIMEOUT, "response_parse",
                    f"LLM API wait timed out after {perf_counter() - started:.1f}s elapsed "
                    f"(network timeout={self.timeout_seconds:g}s). Check [llm].timeout_seconds in {self.config_path}. "
                    "execution.timeout_seconds only controls generated-code workers. "
                    f"Request attempts exhausted ({self.max_retries + 1} total).", role,
                ) from exc
            raise ContractError(ErrorCode.PROVIDER, "response_parse", f"Provider connection failed ({type(exc.reason).__name__})", role) from exc
        except KeyboardInterrupt as exc:
            raise ContractError(ErrorCode.INTERRUPTED, "response_parse",
                                f"LLM API wait interrupted after {perf_counter() - started:.1f}s. "
                                "No further retry will be sent.", role) from exc
        except (HTTPException, OSError) as exc:
            # RemoteDisconnected 等连接中断属于 API 阶段，不应被 pipeline 误记为配置错误。
            raise ContractError(ErrorCode.PROVIDER, "response_parse",
                                f"Provider connection interrupted ({type(exc).__name__})", role) from exc
        except (KeyError, IndexError, ValueError) as exc:
            raise ContractError(ErrorCode.PROVIDER, "response_parse", f"Provider request/response failed ({type(exc).__name__})", role) from exc
        print(f"[LLM] {role}: response received in {perf_counter() - started:.1f}s.", flush=True)
        usage = payload.get("usage") or {}
        return ProviderResponse(text, usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("cost"))
