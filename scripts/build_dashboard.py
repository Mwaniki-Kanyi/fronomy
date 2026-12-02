"""Build a self-contained replay dashboard (one simulated hour driven through the signed API)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from fronomy.sim import Config, ChargingHubEnv
from fronomy.coord.simadapter import CoordinatorPolicy

root = os.path.join(os.path.dirname(__file__), "..")
frames = []
ChargingHubEnv(Config(horizon_s=3600), CoordinatorPolicy(frames=frames, frame_every=60), 1).run()
m = pd.read_csv(os.path.join(root, "results", "main.csv"))
g = m.groupby("policy")[["missions_per_drone_hr", "wait_mean_s", "wait_p95_s", "energy_failures", "queue_peak"]].mean()
names = {"naive_local_rush": "naive rush", "fifo_nearest": "FIFO nearest", "shortest_queue": "shortest queue",
         "reservation_inproc": "reservation (in-process)", "fronomy_api": "Fronomy via signed API"}
rows = [{"policy": names[p], "m": f"{r.missions_per_drone_hr:.2f}", "w": f"{r.wait_mean_s:.0f} s", "p": f"{r.wait_p95_s:.0f} s",
         "e": f"{r.energy_failures:.2f}", "q": f"{r.queue_peak:.1f}"} for p, r in g.loc[list(names)].iterrows()]
summary = {"cols": {"m": "missions/drone-hr", "w": "mean wait", "p": "p95 wait", "e": "energy failures", "q": "peak queue"}, "rows": rows}
html = open(os.path.join(root, "fronomy", "coord", "static", "dashboard.html")).read()
out = html.replace("/*REPLAY_DATA*/null", json.dumps(frames, separators=(",", ":"))).replace("/*SUMMARY_DATA*/null", json.dumps(summary))
dst = os.path.join(root, "docs", "replay_dashboard.html")
open(dst, "w").write(out)
print(len(frames), "frames,", len(out) // 1024, "KB ->", dst)
