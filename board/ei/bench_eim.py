#!/usr/bin/env python3
"""Run the deployed .eim on the UNO Q over Edge Impulse's held-out test clips and measure
on-device accuracy + inference latency (DSP and classification, as reported by the runner).

  python bench_eim.py [--eim ~/washer/models/kws.eim] [--per-class 40] [--threshold 0.6]
"""
import argparse, collections, json, random, statistics, time
from pathlib import Path
import numpy as np, soundfile as sf
from edge_impulse_linux.runner import ImpulseRunner

ap = argparse.ArgumentParser()
ap.add_argument("--eim", default=str(Path.home() / "washer/models/kws.eim"))
ap.add_argument("--test-json", default=str(Path.home() / "washer/logs/ei_test_impulse2.json"))
ap.add_argument("--clips", default=str(Path.home() / "washer/data/kws_final"))
ap.add_argument("--per-class", type=int, default=40)
ap.add_argument("--threshold", type=float, default=0.6)
ap.add_argument("--subset", choices=["all", "isolated", "ctx"], default="all",
                help="isolated = original word clips, ctx = clips cut from fluent sentences")
a = ap.parse_args()

# held-out test clips = the samples EI classified in Model Testing
names = [".".join(r["sample"]["filename"].split(".")[:2]) for r in json.load(open(a.test_json))["result"]]
by = collections.defaultdict(list)
for n in names:
    if a.subset != "all" and ((".ctx" in n) != (a.subset == "ctx")):
        continue
    by[n.split(".")[0]].append(n)
random.seed(0)
pick = [n for lab in sorted(by) for n in random.sample(by[lab], min(a.per_class, len(by[lab])))]

runner = ImpulseRunner(a.eim)
info = runner.init()
p = info["model_parameters"]
print(f"model: {info['project']['name']} | labels {len(p['labels'])} | window {p['input_features_count']} samples"
      f" @ {p['frequency']} Hz")

ok = 0; per = collections.defaultdict(lambda: [0, 0]); dsp, cls, wall = [], [], []
try:
    for n in pick:
        x, sr = sf.read(Path(a.clips) / f"{n}.wav", dtype="int16")
        t = time.perf_counter()
        res = runner.classify(x.astype(np.int16).tolist())
        wall.append((time.perf_counter() - t) * 1000)
        dsp.append(res["timing"]["dsp"]); cls.append(res["timing"]["classification"])
        c = res["result"]["classification"]
        lab = max(c, key=c.get)
        pred = lab if c[lab] >= a.threshold else "uncertain"
        exp = n.split(".")[0]
        per[exp][1] += 1
        if pred == exp:
            ok += 1; per[exp][0] += 1
finally:
    runner.stop()

print(f"on-device accuracy (threshold {a.threshold}): {100*ok/len(pick):.1f}% on {len(pick)} held-out clips ({a.subset})")
print("per class: " + ", ".join(f"{k} {100*v[0]/v[1]:.0f}%" for k, v in sorted(per.items())))
q = lambda v: f"mean {statistics.mean(v):.1f} | p50 {statistics.median(v):.1f} | p95 {sorted(v)[int(.95*len(v))-1]:.1f} ms"
print(f"DSP (MFE)       : {q(dsp)}")
print(f"classification  : {q(cls)}")
print(f"wall per window : {q(wall)}  (incl. IPC to the .eim process)")
