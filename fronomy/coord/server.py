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


def make_handler(co, lock, static):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            now = time.time()
            with lock:
                co.tick(now)
                if self.path == "/v1/status":   return self._send(200, co.status(now))
                if self.path == "/v1/guidance": return self._send(200, co.guidance_msgs[-1] if co.guidance_msgs else {})
                if self.path == "/v1/audit/verify":
                    ok, bad = AuditLog.verify(co.log.entries)
                    return self._send(200, {"ok": ok, "first_bad": bad, "entries": len(co.log.entries), "head": co.log.head})
                if self.path == "/v1/shadow/report": return self._send(200, co.shadow_report())
            if self.path in ("/", "/index.html"):
                return self._send(200, (static / "dashboard.html").read_bytes(), "text/html")
            self._send(404, {"error": "not_found"})

        def do_POST(self):
            try:
                env = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except Exception:
                return self._send(400, {"ok": False, "reason": "bad_json"})
            with lock:
                self._send(200, co.handle(self.path, env, time.time()))

        def log_message(self, *a): pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mode", choices=["live", "shadow"], default="shadow")
    ap.add_argument("--log", default="audit.jsonl")
    a = ap.parse_args()
    co = Coordinator(CoordConfig(mode=a.mode), HUBS, OPERATORS, DRONES, b"guidance-demo-key", AuditLog(a.log), pad_key=PAD_KEY)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(co, threading.Lock(), Path(__file__).parent / "static"))
    print(f"EFC coordinator ({a.mode} mode) on :{a.port}")
    srv.serve_forever()

if __name__ == "__main__":
    main()
