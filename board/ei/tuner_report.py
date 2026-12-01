#!/usr/bin/env python3
"""Summarize EON Tuner trials (from ~/washer/logs/ei_tuner_state.json, refreshed from the API)."""
import json
from pathlib import Path
import edgeimpulse_api as ei
from eiclient import client, PROJECT_ID as PID

st = json.loads(ei.OptimizationApi(client()).get_state(PID, _preload_content=False).data)
Path.home().joinpath("washer/logs/ei_tuner_state.json").write_text(json.dumps(st))


def find(d, *keys):
    for k in keys:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d if d != {} else None


print(f"EON Tuner: {len(st.get('trials', []))} trials | {st['status']['status']} | "
      f"total training time exceeded: {st.get('totalTrainingTimeExceeded')}")
rows = []
for t in st.get("trials", []):
    m = t.get("metrics") or {}
    blocks = (t.get("devicePerformance") or {}).get("blocks", {})
    dsp = (t["impulse"]["dspBlocks"] or [{}])[0]
    opts = (dsp.get("config") or {}).get("options", {})
    learn = (t["model"]["learnBlocks"] or [{}])[0]
    arch = learn.get("model") or "custom conv"
    lat = lambda v: sum((b.get(v) or {}).get("latency", 0) for b in blocks.values())
    ram = lambda v: sum(((b.get(v) or {}).get("eon") or {}).get("ramRequired", 0) for b in blocks.values())
    rows.append((t["name"], dsp.get("block", {}).get("type"),
                 {k: opts[k] for k in ("frame_length", "frame_stride", "num_filters") if k in opts}, arch,
                 (m.get("test", {}).get("int8") or {}).get("accuracy"), (m.get("test", {}).get("float32") or {}).get("accuracy"),
                 lat("int8"), lat("float32"), ram("int8")))
print(f"{'trial':24s} {'features':6s} {'model':36s} {'test int8':>9s} {'test f32':>9s} {'lat i8':>7s} {'lat f32':>7s} {'RAM i8':>8s}")
for r in sorted(rows, key=lambda r: -(r[4] or 0)):
    f = lambda v: f"{100*v:8.1f}%" if v else "      n/a"
    print(f"{r[0]:24s} {r[1]:6s} {r[3]:36s} {f(r[4])} {f(r[5])} {r[6]:5d}ms {r[7]:5d}ms {r[8]//1024:6d}KB   {r[2]}")
print("latency/RAM = EI's estimate for the UNO Q target (DSP + model)")
