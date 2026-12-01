#!/usr/bin/env python3
"""Model Testing results (held-out 20 %) for every impulse, as Edge Impulse Studio reports them
(per-class good/bad with the default minimum confidence). Saves ~/washer/logs/ei_test_impulse<N>.json

  python test_report.py [--variant float32|int8]
"""
import argparse, json
from pathlib import Path
import edgeimpulse_api as ei
from eiclient import client, PROJECT_ID as PID

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="float32")
a = ap.parse_args()
api = client()
C = ei.ClassifyApi(api)

rows = {}
for imp in ei.ImpulseApi(api).get_all_impulses(PID).impulses:
    if not imp.learn_blocks:
        continue
    r = json.loads(C.get_classify_job_result(PID, impulse_id=imp.id, variant=a.variant,
                                              _preload_content=False).data)
    if not r.get("success"):
        print(f"impulse {imp.id}: {r.get('error')}")
        continue
    (Path.home() / f"washer/logs/ei_test_impulse{imp.id}.json").write_text(json.dumps(r))
    acc = r["accuracy"]
    t = acc["totalSummary"]
    rows[imp.id] = (imp.name, 100 * t["good"] / (t["good"] + t["bad"]),
                    {k: 100 * v["good"] / max(1, v["good"] + v["bad"]) for k, v in acc["summaryPerClass"].items()})

names = list(rows)
print(f"Model Testing ({a.variant}), held-out test set")
print(f"{'class':10s} " + " ".join(f"{('#'+str(i)):>9s}" for i in names))
print(f"{'OVERALL':10s} " + " ".join(f"{rows[i][1]:8.1f}%" for i in names))
for lab in sorted(rows[names[0]][2]):
    print(f"{lab:10s} " + " ".join(f"{rows[i][2].get(lab, 0):8.1f}%" for i in names))
for i in names:
    print(f"#{i} = {rows[i][0]}")
