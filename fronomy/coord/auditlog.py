"""Append-only, hash-chained audit log (evidence of inconsistent history; not tamper-proof
against a host that can rewrite the whole chain: anchor heads with an independent witness)."""
import hashlib, json, os

def _h(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

class AuditLog:
    def __init__(self, path=None):
        self.path, self.entries = path, []
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.entries = [json.loads(l) for l in f if l.strip()]

    @property
    def head(self):
        return self.entries[-1]["hash"] if self.entries else "0" * 64

    def append(self, kind, data, now):
        e = {"i": len(self.entries), "t": now, "kind": kind, "data": data, "prev": self.head}
        e["hash"] = _h(e)
        self.entries.append(e)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, sort_keys=True) + "\n")
                f.flush()
        return e

    @staticmethod
    def verify(entries):
        """Returns (ok, index of first bad entry or None)."""
        prev = "0" * 64
        for k, e in enumerate(entries):
            if e["prev"] != prev or e["i"] != k or _h(e) != e["hash"]:
                return False, k
            prev = e["hash"]
        return True, None
