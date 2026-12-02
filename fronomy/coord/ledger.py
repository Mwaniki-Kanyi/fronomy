"""Token ledger: operator accounts, reservation escrow, tolls, deferred (hand-to-mouth) debt, slashing, rebates.

Event-sourced: every mutation is a dict applied through `apply`, so the coordinator can log and replay it.
Tokens are an accounting unit for the simulation, not a currency; a real deployment would settle in fiat/mobile money.
"""


class InsufficientFunds(Exception):
    pass


class Ledger:
    def __init__(self, balances=None):
        self.bal = dict(balances or {})
        self.escrow = {}                  # rid -> (operator, amount)
        self.debt = {}                    # drone -> (operator, amount)
        self.totals = {"tolls": 0.0, "burned": 0.0, "slashed": 0.0, "rebates": 0.0, "premium": 0.0, "treasury_paid": 0.0}
        self.paid_by_drone, self.penalty_by_drone, self.rebate_by_drone = {}, {}, {}

    def conserved_total(self):
        """Invariant: balances + escrow + sinks (tolls, burned, slashed) - treasury payouts == initial deposits."""
        t = self.totals
        return (sum(self.bal.values()) + sum(a for _, a in self.escrow.values())
                + t["tolls"] + t["burned"] + t["slashed"] - t["treasury_paid"])

    def can_escrow(self, op, amount):
        return self.bal.get(op, 0.0) >= amount

    def apply(self, d):
        k = d["op"]
        if k == "escrow_hold":
            self.bal[d["operator"]] -= d["amount"]
            self.escrow[d["rid"]] = (d["operator"], d["amount"])
        elif k == "escrow_release":
            o, a = self.escrow.pop(d["rid"], (None, 0.0))
            if o is not None:
                self.bal[o] += a
        elif k == "escrow_burn":
            o, a = self.escrow.pop(d["rid"], (None, 0.0))
            self.totals["burned"] += a
        elif k == "toll":
            self.bal[d["operator"]] -= d["amount"]
            self.totals["tolls"] += d["amount"]
            self.totals["premium"] += d.get("premium", 0.0)
            self.paid_by_drone[d["drone"]] = self.paid_by_drone.get(d["drone"], 0.0) + d["amount"]
        elif k == "debt_open":
            self.debt[d["drone"]] = (d["operator"], d["amount"])
        elif k == "debt_settle":
            self.debt.pop(d["drone"], None)
        elif k == "slash":
            self.bal[d["operator"]] -= d["amount"]
            self.totals["slashed"] += d["amount"]
            self.penalty_by_drone[d["drone"]] = self.penalty_by_drone.get(d["drone"], 0.0) + d["amount"]
        elif k == "rebate":
            self.bal[d["operator"]] = self.bal.get(d["operator"], 0.0) + d["amount"]
            self.totals["rebates"] += d["amount"]
            self.totals["treasury_paid"] += d["amount"]
            if d.get("drone"):
                self.rebate_by_drone[d["drone"]] = self.rebate_by_drone.get(d["drone"], 0.0) + d["amount"]
        elif k == "transfer":
            self.bal[d["from"]] -= d["amount"]
            self.bal[d["to"]] = self.bal.get(d["to"], 0.0) + d["amount"]
            self.totals["rebates"] += d["amount"]
            self.rebate_by_drone[d["drone"]] = self.rebate_by_drone.get(d["drone"], 0.0) + d["amount"]
        elif k == "deposit":
            self.bal[d["operator"]] = self.bal.get(d["operator"], 0.0) + d["amount"]
        else:
            raise ValueError(k)
