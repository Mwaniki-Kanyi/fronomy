"""Seeded experiment suite. Run from the repo root:
    python3 scripts/run_experiments.py main 0 10        # seeds 0-9 (repeat with 10 20)
    python3 scripts/run_experiments.py shield|phi|commit|liars|overload|faults
Every experiment uses common random numbers (same start state and waypoints per seed across policies)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from fronomy.sim import Config, ChargingHubEnv, make_policy
from fronomy.coord.simadapter import CoordinatorPolicy, OPS, PAD_KEY
from fronomy.coord.coordinator import Coordinator
from fronomy.coord.pricing import PriceConfig
from fronomy.coord.security import OperatorClient, sign, attest, device_key

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
KEYS = ("missions_per_drone_hr", "energy_failures", "wait_mean_s", "wait_p95_s", "queue_peak",
        "conflict_pairs_per_hr", "min_separation_m", "commit_dev_p95_s")


def run(cfg, pol, seed, tag, **extra):
    env = ChargingHubEnv(cfg, pol, seed)
    m = env.run()
    row = {"experiment": tag, "seed": seed, **{k: m[k] for k in KEYS}, **extra}
    if hasattr(pol, "coord"):
        st = pol.coord.status(env.t)
        row.update({f"c_{k}": v for k, v in st["counters"].items()})
        row.update({f"l_{k}": v for k, v in st["ledger"].items()})
        row.update({"commit_penalty": st["curve"]["commitment_penalty"], "mean_abs_revision": st["curve"]["mean_abs_revision"],
                    "untrusted": len(st["untrusted"]), "audit_ok": pol.coord.log.verify(pol.coord.log.entries)[0]})
    return row, env, pol


def pols():
    return [("naive_local_rush", lambda: make_policy("naive_local_rush")), ("fifo_nearest", lambda: make_policy("fifo_nearest")),
            ("shortest_queue", lambda: make_policy("shortest_queue")), ("reservation_inproc", lambda: make_policy("reservation")),
            ("fronomy_api", lambda: CoordinatorPolicy())]


def exp_main(lo, hi):
    rows = []
    for s in range(lo, hi):
        for name, f in pols():
            rows.append(run(Config(horizon_s=3600), f(), s, "main", policy=name)[0])
        print("main", s, flush=True)
    return rows, f"main_{lo}_{hi}"


def exp_shield():
    rows = []
    for s in range(5):
        for name in ("naive_local_rush", "shortest_queue"):
            rows.append(run(Config(horizon_s=3600, shield=False), make_policy(name), s, "shield", policy=name, shield="off")[0])
        rows.append(run(Config(horizon_s=3600, shield=False), CoordinatorPolicy(), s, "shield", policy="fronomy_api", shield="off")[0])
        print("shield", s, flush=True)
    return rows, "shield"


def exp_phi():
    rows = []
    for s in range(5):
        for phi in (0.0, 0.05, 0.2, 1.0):
            rows.append(run(Config(horizon_s=3600), CoordinatorPolicy({"phi_smooth": phi}), s, "phi", policy="fronomy_api", phi=phi)[0])
        print("phi", s, flush=True)
    return rows, "phi"


def exp_commit():
    rows = []
    for s in range(5):
        for phi, step in ((0.0, 0.25), (0.0, 1e9), (0.2, 0.05), (0.2, 0.25), (0.2, 1e9)):
            over = {"phi_smooth": phi, "price": PriceConfig(max_step=step)}
            rows.append(run(Config(horizon_s=3600), CoordinatorPolicy(over), s, "commit", policy="fronomy_api", phi=phi,
                            max_step=("none" if step > 1e6 else step))[0])
        print("commit", s, flush=True)
    return rows, "commit"


def payoff(env, pol, ids, w_time=1.0):
    """tokens: -(tolls + fines - rebates) - w_time * minutes waited, per drone id."""
    led = pol.coord.ledger
    out = []
    for i in ids:
        d = pol.ids[i]
        out.append(-(led.paid_by_drone.get(d, 0.0) + led.penalty_by_drone.get(d, 0.0) - led.rebate_by_drone.get(d, 0.0))
                   - w_time * env.wait_by_drone[i] / 60.0)
    return np.array(out)


def exp_liars(lo=0, hi=5):
    """20 % of drones sign a falsely low battery with a valid device key (full BMS compromise).
    Gain = liar payoff with lying minus the SAME drones' payoff when everyone is honest (paired by seed).
    'stealth' liars stay inside the energy-model bound (slow ramp, small cap) to probe the residual exploit."""
    rows = []
    V = [("no_defences", False, False, False), ("audit_only", True, False, False), ("energy_check_only", False, True, False),
         ("both_defences", True, True, False), ("stealth_no_defences", False, False, True), ("stealth_both_defences", True, True, True)]
    for s in range(lo, hi):
        r0, e0, p0 = run(Config(horizon_s=3600), CoordinatorPolicy(), s, "liars", variant="honest_reference")
        rows.append(r0)
        for name, audit, check, stealth in V:
            cfg = Config(horizon_s=3600, liar_fraction=0.2, **({"lie_rate_factor": 1.4, "lie_max_bias": 0.06} if stealth else {}))
            r1, e1, p1 = run(cfg, CoordinatorPolicy({"audit": audit, "energy_check": check}), s, "liars", variant=name)
            L = np.where(e1.liar)[0]; H = np.where(~e1.liar)[0]
            r1["liar_gain_tokens"] = float((payoff(e1, p1, L) - payoff(e0, p0, L)).mean())
            r1["honest_change_tokens"] = float((payoff(e1, p1, H) - payoff(e0, p0, H)).mean())
            r1["liar_wait_change_s"] = float((e1.wait_by_drone[L] - e0.wait_by_drone[L]).mean())
            r1["n_liars"] = int(len(L))
            rows.append(r1)
        print("liars", s, flush=True)
    return rows, f"liars_{lo}_{hi}"


def exp_overload(lo=0, hi=10):
    rows = []
    for s in range(lo, hi):
        cfg = Config(horizon_s=3600, n_drones=140)
        for name, f in pols():
            rows.append(run(cfg, f(), s, "overload140", policy=name)[0])
        rows.append(run(cfg, CoordinatorPolicy({"max_projected_wait_s": 1e9}), s, "overload140", policy="fronomy_no_admission")[0])
        print("overload", s, flush=True)
    return rows, f"overload_{lo}_{hi}"


def pad_fault(base, hub, n_block, t0, t1, notify):
    class P(base.__class__):
        def decide(self, env, t):
            if t0 <= t < t1:
                blocked = int((env.pad_occ[hub] == -2).sum())
                for p in np.where(env.pad_occ[hub] == -1)[0][: max(0, n_block - blocked)]:
                    env.pad_occ[hub, p] = -2
                if notify and t == t0 and hasattr(self, "coord"):
                    self.coord.set_hub_capacity(f"H{hub}", env.cfg.pads_per_hub - n_block, t, "pad_fault")
            elif t == t1:
                env.pad_occ[env.pad_occ == -2] = -1
                if notify and hasattr(self, "coord"):
                    self.coord.set_hub_capacity(f"H{hub}", env.cfg.pads_per_hub, t, "pad_restored")
            super().decide(env, t)
    base.__class__ = P
    return base


def exp_faults(lo=0, hi=5):
    rows = []
    cfg = Config(horizon_s=3600)
    for s in range(lo, hi):
        rows.append(run(cfg, CoordinatorPolicy(), s, "faults", policy="nominal")[0])

        class Restart(CoordinatorPolicy):
            def decide(self, env, t):
                if t == 1800:
                    old = self.coord
                    self.coord = Coordinator.recover(old.log.entries, old.cfg, {h: v["pos"] for h, v in old.hubs.items()}, OPS,
                                                     old.drone_op, b"guidance-demo-key",
                                                     balances={o: old.cfg.initial_balance for o in OPS}, pad_key=PAD_KEY)
                    self.clients = {op: OperatorClient(op, k, self.coord.handle) for op, k in OPS.items()}
                    for op in OPS:
                        self.clients[op].seq = old.auth.last_seq[op]
                    self.pad = OperatorClient("PAD", PAD_KEY, self.coord.handle); self.pad.seq = old.auth.last_seq["PAD"]
                    self.cl = [self.clients[self.coord.drone_op[d]] for d in self.ids]
                super().decide(env, t)
        rows.append(run(cfg, Restart(), s, "faults", policy="restart_t1800")[0])

        class Attack(CoordinatorPolicy):
            def decide(self, env, t):
                super().decide(env, t)
                if t >= 900 and int(t) % 20 == 0:
                    atk = self.clients["OP-B"]
                    for d in self.ids[1:21:2]:                                          # 10 OP-B drones
                        atk.telemetry(d, t + 0.5, env.pos[int(d[1:])], 0.02, "mission")  # false 'almost empty', valid attestation
                    for d in self.ids[21:31:2]:
                        atk.telemetry(d, t + 0.6, env.pos[int(d[1:])], 0.5, "mission", attested=False)
                    self.coord.handle("/v1/telemetry", {"operator": "OP-A", "sig": "deadbeef", "body": {
                        "drone": "D000", "ts": t, "seq": 10 ** 9, "t": t, "pos": [0, 0], "batt": .01, "state": "mission"}}, t)
                    self.coord.handle("/v1/reserve", {"operator": "OP-A", "body": {"drone": "D000", "ts": t, "seq": 1},
                                                      "sig": sign(OPS["OP-A"], {"drone": "D000", "ts": t, "seq": 1})}, t)
        rows.append(run(cfg, Attack(), s, "faults", policy="under_attack")[0])
        rows.append(run(cfg, pad_fault(CoordinatorPolicy(), 0, 3, 1200, 2400, True), s, "faults", policy="padfault_notified")[0])
        rows.append(run(cfg, pad_fault(CoordinatorPolicy(), 0, 3, 1200, 2400, False), s, "faults", policy="padfault_unnotified")[0])
        rows.append(run(cfg, pad_fault(make_policy("shortest_queue"), 0, 3, 1200, 2400, False), s, "faults", policy="shortest_queue_padfault")[0])
        rows.append(run(cfg, pad_fault(make_policy("naive_local_rush"), 0, 3, 1200, 2400, False), s, "faults", policy="naive_padfault")[0])
        print("faults", s, flush=True)
    return rows, f"faults_{lo}_{hi}"


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "faults":
        rows, tag = exp_faults(int(sys.argv[2]), int(sys.argv[3]))
    elif which == "overload":
        rows, tag = exp_overload(int(sys.argv[2]), int(sys.argv[3]))
    elif which == "liars":
        rows, tag = exp_liars(int(sys.argv[2]), int(sys.argv[3]))
    elif which == "main":
        rows, tag = exp_main(int(sys.argv[2]), int(sys.argv[3]))
    else:
        rows, tag = {"shield": exp_shield, "phi": exp_phi, "commit": exp_commit, "liars": exp_liars,
                     "overload": exp_overload, "faults": exp_faults}[which]()
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{tag}.csv"), index=False)
    print("wrote", tag)
