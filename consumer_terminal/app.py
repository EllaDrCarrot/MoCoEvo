"""Local-only HTTP application; no model API, search, training or benchmark."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import webbrowser
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from runtime import HERE, Terminal, write_json
from measurements import latency_report, pilot_plan


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, value, code=200, content_type="application/json; charset=utf-8", attachment=None):
        data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:
            self.send({"error": "Local loopback access only (127.0.0.1 / localhost)."}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{h}" for h in hosts}:
            self.send({"error": "Request origin does not match local service host."}, 403)
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                 "/style.css": ("style.css", "text/css; charset=utf-8")}
        try:
            if url.path in files:
                filename, mime = files[url.path]
                self.send((HERE / "static" / filename).read_bytes(), content_type=mime)
            elif url.path == "/api/info":
                self.send(self.server.terminal.bundle.public_info())
            elif url.path == "/api/state":
                current = self.server.terminal.current
                self.send(current.state() if current else None)
            elif url.path == "/api/export":
                sid = parse_qs(url.query).get("session_id", [""])[0]
                session = self.server.terminal.session(sid)
                self.send(session.export(), attachment=f"packing-session-{sid[:8]}.json")
            elif url.path == "/api/check":
                path = HERE / "artifacts" / "consistency_latest.json"
                self.send(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "not_run"})
            elif url.path == "/api/pilot-plan":
                self.send(pilot_plan(self.server.terminal.bundle))
            elif url.path == "/api/measurements":
                reports = {}
                for kind in ("latency", "memory"):
                    path = HERE / "artifacts" / f"{kind}_pilot_latest.json"
                    reports[kind] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
                self.send(reports)
            else:
                self.send({"error": "Resource not found."}, 404)
        except (ValueError, KeyError) as exc:
            self.send({"error": str(exc)}, 400)

    def do_POST(self):
        if not self.allowed():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise ValueError("Invalid request payload length.")
            data = json.loads(self.rfile.read(length))
            terminal = self.server.terminal
            if self.path == "/api/session":
                self.send(terminal.start(data["case_id"], policy_id=data.get("policy_id", "default")))
            elif self.path == "/api/step":
                self.send(terminal.session(data["session_id"]).step(data["revision"]))
            elif self.path == "/api/run-to-end":
                max_steps = data.get("max_steps")
                if max_steps is not None:
                    max_steps = int(max_steps)
                self.send(terminal.session(data["session_id"]).run_to_end(data["revision"], max_steps=max_steps))
            elif self.path == "/api/compare":
                policy_ids = data.get("policy_ids") or ["heightmap_contact", "eoh_deepseek", "mocoevo_ds_s12", "mocoevo_gpt"]
                self.send(terminal.compare(data["case_id"], policy_ids))
            elif self.path == "/api/client-timing":
                self.send(terminal.session(data["session_id"]).record_client_timing(data))
            elif self.path == "/api/pilot-report":
                client = {key: str(data.get("client", {}).get(key, "unknown"))[:500]
                          for key in ("user_agent", "viewport", "device_pixel_ratio", "hardware_concurrency")}
                self.send(latency_report(terminal.bundle, data["session_ids"], client))
            elif self.path == "/api/shutdown":
                self.send({"status": "stopping"})
                Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.send({"error": "API endpoint not found."}, 404)
        except (ValueError, KeyError, TypeError) as exc:
            self.send({"error": str(exc)}, 400)
        except (RuntimeError, OSError) as exc:
            self.send({"error": str(exc)}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open local packing terminal in the default browser")
    parser.add_argument("--stop", action="store_true", help="Stop the local prototype service running on --port")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stop:
        request = Request(f"http://127.0.0.1:{args.port}/api/shutdown", data=b"{}",
                          headers={"Content-Type": "application/json"})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=5) as response:
                json.load(response)
            print("Local prototype service received shutdown signal.", flush=True)
            return 0
        except OSError:
            print("Could not reach local prototype service; it may already be stopped.", flush=True)
            return 1
    terminal = Terminal()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        terminal.close()
        if args.open:
            address = f"http://127.0.0.1:{args.port}"
            try:
                with build_opener(ProxyHandler({})).open(address + "/api/info", timeout=3) as response:
                    existing = json.load(response)
                if existing.get("pair_id") == terminal.bundle.pair_id:
                    webbrowser.open(address)
                    print(f"Opened already running local prototype: {address}", flush=True)
                    return 0
            except (OSError, ValueError):
                pass
        print(f"Port {args.port} is unavailable. Try --port 8766.", flush=True)
        return 1
    server.terminal = terminal
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}"
    if args.ready_file:
        write_json(args.ready_file, {"url": address, "service_pid": os.getpid()})
    print(f"MoCoEvo Local 3D Packing Assistant: {address}\nPress Ctrl+C to stop the local service.", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        terminal.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
