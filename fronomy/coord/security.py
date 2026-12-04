"""Message authentication, replay protection, rate limiting, signed guidance.

HMAC-SHA256 with pre-shared per-operator keys is used because the stdlib has no asymmetric
signatures. Production needs per-device asymmetric credentials, key rotation/revocation and
hardware-backed attestation (dossier s.11). Signatures prove origin of a message, not that
the sensed battery value is true.
"""
import hashlib, hmac, json, math


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))

def sign(secret: bytes, obj) -> str:
    return hmac.new(secret, canonical(obj).encode(), hashlib.sha256).hexdigest()

class AuthError(Exception):
    pass

class Authenticator:
    def __init__(self, keys, max_skew_s):
        self.keys, self.max_skew, self.last_seq = dict(keys), max_skew_s, {}
        self.revoked = set()

    def verify(self, operator, body, sig, now):
        if operator in self.revoked:
            raise AuthError("operator_revoked")
        key = self.keys.get(operator)
        if key is None:
            raise AuthError("unknown_operator")
        if not isinstance(body, dict):
            raise AuthError("bad_body")
        if not isinstance(sig, str) or not hmac.compare_digest(sign(key, body), sig):
            raise AuthError("bad_signature")
        ts = body.get("ts")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts) or abs(now - ts) > self.max_skew:
            raise AuthError("timestamp_skew")
        seq = body.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq <= self.last_seq.get(operator, -1):
            raise AuthError("replay_or_out_of_order")
        self.last_seq[operator] = seq

class TokenBucket:
    def __init__(self, capacity, refill_per_s):
        self.cap, self.rate, self.tokens, self.t = capacity, refill_per_s, capacity, None

    def allow(self, now, cost=1.0):
        if self.t is not None:
            self.tokens = min(self.cap, self.tokens + (now - self.t) * self.rate)
        self.t = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

def device_key(operator_key: bytes, drone: str) -> bytes:
    """Per-drone key derived from the operator key. Stands in for a secure-element key provisioned at manufacture."""
    return hmac.new(operator_key, b"device:" + drone.encode(), hashlib.sha256).digest()

def attest(dev_key: bytes, drone: str, t: float, batt: float) -> str:
    """BMS-style attestation over the battery reading (chat s.3 attack 1). Proves the reading came from a holder of
    the device key; it does NOT prove the reading is physically true (that is what the pad energy audit is for)."""
    return sign(dev_key, {"drone": drone, "t": float(t), "batt": round(float(batt), 6)})

def verify_guidance(msg, key: bytes):
    m = {k: v for k, v in msg.items() if k != "sig"}
    return hmac.compare_digest(sign(key, m), msg.get("sig", ""))

def detect_equivocation(msgs):
    """Same version, different content => coordinator equivocation evidence."""
    seen = {}
    bad = []
    for m in msgs:
        body = canonical({k: v for k, v in m.items() if k != "sig"})
        if m["version"] in seen and seen[m["version"]] != body:
            bad.append(m["version"])
        seen.setdefault(m["version"], body)
    return bad

class OperatorClient:
    """Signs requests and sends them to a handler (in-process or over HTTP)."""
    def __init__(self, operator, key: bytes, handler):
        self.operator, self.key, self.handler, self.seq = operator, key, handler, 0

    def call(self, path, body, now):
        self.seq += 1
        body = dict(body, ts=now, seq=self.seq)
        return self.handler(path, {"operator": self.operator, "body": body, "sig": sign(self.key, body)}, now)

    def telemetry(self, drone, now, pos, batt, state, claimed_batt=None, attested=True):
        """claimed_batt lets a compromised drone sign a false value with a stolen device key (full compromise)."""
        b = float(batt if claimed_batt is None else claimed_batt)
        body = {"drone": drone, "t": now, "pos": [float(pos[0]), float(pos[1])], "batt": b, "state": state}
        if attested:
            body["att"] = attest(device_key(self.key, drone), drone, now, b)
        return self.call("/v1/telemetry", body, now)
    def pad_report(self, hub, drone, energy_kwh, now):
        return self.call("/v1/pad_report", {"hub": hub, "drone": drone, "energy_kwh": float(energy_kwh)}, now)
    def equivocation_claim(self, msg_a, msg_b, now):
        return self.call("/v1/equivocation_claim", {"a": msg_a, "b": msg_b}, now)
    def reserve(self, drone, now):       return self.call("/v1/reserve", {"drone": drone}, now)
    def arrived(self, drone, now):       return self.call("/v1/arrived", {"drone": drone}, now)
    def charging_started(self, drone, now): return self.call("/v1/charging_started", {"drone": drone}, now)
    def charging_done(self, drone, now): return self.call("/v1/charging_done", {"drone": drone}, now)
