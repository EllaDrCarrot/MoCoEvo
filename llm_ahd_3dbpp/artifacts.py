"""Unified run-artifact writer for prompts, source snapshots, traces, and summaries."""

from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import time
from uuid import uuid4
from .domain import SCHEMA_VERSION, ContractError, ErrorCode, to_data


def _atomic_replace(temporary: Path, target: Path, retries: int = 12) -> None:
    """Retry atomic replace on transient Windows Defender/indexer WinError 5/32 locks."""
    last_exc = None
    for attempt in range(retries):
        try:
            temporary.replace(target)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05 * (attempt + 1))
        except OSError as exc:
            if getattr(exc, "winerror", None) in (5, 32):
                last_exc = exc
                time.sleep(0.05 * (attempt + 1))
            else:
                raise
    if last_exc is not None:
        raise last_exc

def utc_now():
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    """path 是本次实验目录；text/json/jsonl 均接收相对该目录的文件名。"""
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, root, label):
        # 新目录使用北京时间；历史目录不重命名。
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%dT%H%M%S")
        return cls(Path(root) / f"{stamp}_{label}_{uuid4().hex[:8]}")

    def text(self, relative, content):
        target = self.path / relative
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            # 完整写入后再替换，避免中断留下半份 JSON。
            temporary.write_text(content, encoding="utf-8")
            _atomic_replace(temporary, target)
        except OSError as exc:
            raise ContractError(ErrorCode.ARTIFACT, "artifacts", str(exc)) from exc
        return target

    def json(self, relative, value):
        data = {"schema_version": SCHEMA_VERSION, **to_data(value)}
        return self.text(relative, json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

    def jsonl(self, relative, rows):
        target = self.path / relative
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(to_data(row), ensure_ascii=False, allow_nan=False))
                    handle.write("\n")
            _atomic_replace(temporary, target)
        except OSError as exc:
            raise ContractError(ErrorCode.ARTIFACT, "artifacts", str(exc)) from exc
        return target
