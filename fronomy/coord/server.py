"""Stdlib HTTP front-end. Run:  python3 -m fronomy.coord.server --port 8080
Demo keys only. Add TLS (reverse proxy), real key management and per-device credentials before any real use."""
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .config import CoordConfig
from .coordinator import Coordinator
from .auditlog import AuditLog

HUBS = {"H0": (1250, 1250), "H1": (3750, 1250), "H2": (1250, 3750), "H3": (3750, 3750)}   # chat s.1 order
PAD_KEY = b"pad-meter-demo-only"
OPERATORS = {"OP-A": b"key-A-demo-only", "OP-B": b"key-B-demo-only"}
DRONES = {f"D{i:03d}": ("OP-A" if i % 2 == 0 else "OP-B") for i in range(100)}
MAX_BODY_BYTES = 1024 * 1024


def make_handler(co, lock, static):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                with lock:
                    return self._send(200, {"ok": True, "mode": co.cfg.mode, "version": co.version})
            now = time.time()
            with lock:
                co.tick(now)
                if path == "/v1/status":
                    return self._send(200, co.status(now))
                if path == "/v1/guidance":
                    return self._send(200, co.guidance_msgs[-1] if co.guidance_msgs else {})
                if path == "/v1/audit/verify":
                    ok, bad = AuditLog.verify(co.log.entries)
                    return self._send(200, {"ok": ok, "first_bad": bad, "entries": len(co.log.entries), "head": co.log.head})
                if path == "/v1/shadow/report":
                    return self._send(200, co.shadow_report())
            if path in ("/", "/index.html"):
                return self._send(200, (static / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            self._send(404, {"error": "not_found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send(400, {"ok": False, "reason": "bad_content_length"})
            if length < 0:
                return self._send(400, {"ok": False, "reason": "bad_content_length"})
            if length > MAX_BODY_BYTES:
                return self._send(413, {"ok": False, "reason": "payload_too_large"})
            try:
                raw = self.rfile.read(length)
                env = json.loads(raw)
            except Exception:
                return self._send(400, {"ok": False, "reason": "bad_json"})
            if not isinstance(env, dict):
                return self._send(400, {"ok": False, "reason": "bad_json"})
            now = time.time()
            with lock:
                co.tick(now)
                self._send(200, co.handle(path, env, now))

        def log_message(self, *a):
            pass

    return H


def create_server(host="0.0.0.0", port=8080, mode="shadow", log_path="audit.jsonl",
                  cfg=None, hubs=None, operators=None, drones=None,
                  guidance_key=b"guidance-demo-key", pad_key=PAD_KEY):
    coord_cfg = cfg or CoordConfig(mode=mode)
    log = AuditLog(log_path)
    hub_map = hubs or HUBS
    op_map = operators or OPERATORS
    drone_map = drones or DRONES
    if log.entries:
        co = Coordinator.recover(log.entries, coord_cfg, hub_map, op_map, drone_map, guidance_key, pad_key=pad_key)
    else:
        co = Coordinator(coord_cfg, hub_map, op_map, drone_map, guidance_key, log, pad_key=pad_key)
    srv = ThreadingHTTPServer((host, port), make_handler(co, threading.Lock(), Path(__file__).parent / "static"))
    srv.coordinator = co
    return srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mode", choices=["live", "shadow"], default="shadow")
    ap.add_argument("--log", default="audit.jsonl")
    a = ap.parse_args()
    srv = create_server(a.host, a.port, mode=a.mode, log_path=a.log)
    print(f"EFC coordinator ({a.mode} mode) on {a.host}:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
