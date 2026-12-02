"""Forward-guidance price curve with a Woodford-style commitment rule (chat s.2.A and s.1 'forward_prices').

pi_h(k) is the toll (tokens per pad-minute) for hub h in absolute time slot k. The coordinator publishes a
curve over a horizon. Credibility rule: a previously promised slot price may move by at most `max_step` per
refresh (inertia), and not at all if a reservation has locked it, unless a structural shock (pad fault) is
declared. The commitment penalty is the squared revision of overlapping slots, as in the chat's loss term.
"""
from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class PriceConfig:
    p_base: float = 1.0          # tokens per pad-minute when the hub is idle
    gain: float = 5.0            # price slope above the target utilisation
    u_star: float = 0.6          # target utilisation (the 'x*' of the congestion gap)
    price_cap: float = 8.0
    max_step: float = 0.25       # inertia: max revision of an unlocked promised slot per refresh
    h2m_premium: float = 1.5     # multiplier on the spot toll for the hand-to-mouth (emergency) regime
    slash_multiple: float = 10.0 # chat: '10x toll fine' on a failed energy audit
    escrow_ratio: float = 0.5    # escrow = ratio x expected toll, for every reservation (Sybil cost)
    audit_tol: float = 0.10      # relative energy shortfall tolerated before a claim is judged false
    equivocation_rebate: float = 25.0


def congestion_price(util: float, pc: PriceConfig) -> float:
    return min(pc.price_cap, pc.p_base * (1.0 + pc.gain * max(0.0, util - pc.u_star)))


class ForwardCurve:
    """Keeps the promised price for every (hub, absolute slot) and applies the commitment rule."""

    def __init__(self, pc: PriceConfig):
        self.pc = pc
        self.promised = {}                 # (hub, slot_index) -> price
        self.locked = set()                # (hub, slot_index) with an active reservation
        self.penalty_total = 0.0           # sum of squared revisions (the commitment-penalty term)
        self.revision_abs_sum = 0.0
        self.revision_n = 0
        self.max_revision = 0.0

    def refresh(self, hub, first_slot, targets, shock=False):
        """targets[k] = congestion price for slot first_slot+k. Returns the committed curve."""
        out = []
        for k, tgt in enumerate(targets):
            key = (hub, first_slot + k)
            prev = self.promised.get(key)
            if prev is None or shock:
                new = tgt
            elif key in self.locked:
                new = prev                                           # binding promise
            else:
                step = max(-self.pc.max_step, min(self.pc.max_step, tgt - prev))
                new = prev + step                                    # inertia
            if prev is not None:
                d = new - prev
                self.penalty_total += d * d
                self.revision_abs_sum += abs(d)
                self.revision_n += 1
                self.max_revision = max(self.max_revision, abs(d))
            self.promised[key] = new
            out.append(new)
        horizon_start = first_slot - 2
        for key in [k for k in self.promised if k[1] < horizon_start]:   # forget the past
            del self.promised[key]
        self.locked = {k for k in self.locked if k[1] >= horizon_start}
        return out

    def price_at(self, hub, slot, fallback):
        return self.promised.get((hub, slot), fallback)

    def lock(self, hub, slot):
        self.locked.add((hub, slot))

    def mean_abs_revision(self):
        return self.revision_abs_sum / self.revision_n if self.revision_n else 0.0


def merkle_root(leaves):
    """Merkle root over byte-string leaves (chat s.3 attack 4: 'Merkle-signed guidance broadcasts')."""
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(x).digest() for x in leaves]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()
