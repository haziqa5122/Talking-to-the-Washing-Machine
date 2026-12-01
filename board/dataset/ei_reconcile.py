#!/usr/bin/env python3
"""Reconcile the local KWS clips with what is actually in the Edge Impulse project.

  python ei_reconcile.py plan     # write logs/ei_plan.json: duplicates to delete, files missing
  python ei_reconcile.py dedupe   # delete the duplicate copies listed in the plan (keeps the oldest)
  python ei_reconcile.py upload   # upload clips missing from EI, then rebuild uploaded.txt from EI
  python ei_reconcile.py drop LABEL...     # delete every EI sample with these labels
  python ei_reconcile.py rename NEW NAME   # rename the EI project
  WM_KWS_DIR=<dir> selects the local dataset folder (default ~/washer/data/kws).

Edge Impulse is the source of truth: uploaded.txt is regenerated from it, so a crash while
writing the local record can't cause double uploads again.
"""
import json, os, sys, time
from pathlib import Path
import requests

PID = int(os.environ.get("EI_PROJECT_ID", 1176171))  # set EI_PROJECT_ID to your own project
API = f"https://studio.edgeimpulse.com/v1/api/{PID}"
INGEST = "https://ingestion.edgeimpulse.com/api/{cat}/files"
KWS = Path(os.environ.get("WM_KWS_DIR", Path.home() / "washer/data/kws"))
PLAN = Path.home() / "washer/logs/ei_plan.json"

s = requests.Session()
s.headers["x-api-key"] = (Path.home() / "washer/.ei_api_key").read_text().strip()


def ei_samples():
    out = []
    for cat in ("training", "testing"):
        off = 0
        while True:
            xs = s.get(f"{API}/raw-data", params={"category": cat, "limit": 1000, "offset": off},
                       timeout=60).json().get("samples", [])
            for x in xs:
                out.append({"name": ".".join(x["filename"].split(".")[:2]), "id": x["id"], "cat": cat,
                            "label": x["label"], "created": x.get("created", "")})
            if len(xs) < 1000:
                break
            off += 1000
    return out


def plan():
    samples = ei_samples()
    by = {}
    for x in samples:
        by.setdefault(x["name"], []).append(x)
    delete = []
    for name, xs in by.items():
        xs.sort(key=lambda x: (x["created"], x["id"]))  # keep the oldest copy
        delete += xs[1:]
    local = {p.stem for p in KWS.glob("*.wav")}
    missing = sorted(local - set(by))
    p = {"ei_total": len(samples), "unique": len(by), "delete": delete, "missing": missing,
         "unknown_in_ei": sorted(set(by) - local)}
    PLAN.write_text(json.dumps(p, indent=1))
    from collections import Counter
    print(f"EI samples {len(samples)} | unique {len(by)} | duplicates to delete {len(delete)} "
          f"{dict(Counter(d['label'] for d in delete))} | missing {len(missing)} "
          f"{dict(Counter(m.split('.')[0] for m in missing))} | in EI but not local {len(p['unknown_in_ei'])}")
    return p


def dedupe():
    p = json.loads(PLAN.read_text())
    n = 0
    for d in p["delete"]:
        for attempt in range(5):
            r = s.delete(f"{API}/raw-data/{d['id']}", timeout=60)
            if r.ok:
                break
            time.sleep(3)
        r.raise_for_status()
        n += 1
        if n % 100 == 0:
            print(f"deleted {n}/{len(p['delete'])}")
    print(f"deleted {n} duplicate samples")


def upload():
    p = json.loads(PLAN.read_text())
    for name in p["missing"]:
        f = KWS / f"{name}.wav"
        with open(f, "rb") as fh:
            r = s.post(INGEST.format(cat="split"), files=[("data", (f.name, fh, "audio/wav"))],
                       headers={"x-label": name.split(".")[0], "x-add-date-id": "0"}, timeout=120)
        r.raise_for_status()
    print(f"uploaded {len(p['missing'])} missing clips")
    names = {x["name"] for x in ei_samples()}
    (KWS / "uploaded.txt").write_text("".join(f"{n}.wav\n" for n in sorted(names)))
    print(f"uploaded.txt rebuilt from EI: {len(names)} names")


def drop(labels):
    """Delete every EI sample whose label is in `labels` (e.g. classes removed from the vocabulary)."""
    labels = set(labels)
    doomed = [x for x in ei_samples() if x["label"] in labels]
    print(f"deleting {len(doomed)} samples with labels {sorted(labels)}")
    for n, d in enumerate(doomed, 1):
        for attempt in range(5):
            r = s.delete(f"{API}/raw-data/{d['id']}", timeout=60)
            if r.ok:
                break
            time.sleep(3)
        r.raise_for_status()
        if n % 500 == 0:
            print(f"deleted {n}/{len(doomed)}")
    print(f"deleted {len(doomed)}")


def rename(name):
    r = s.post(API, json={"name": name}, timeout=60)
    r.raise_for_status()
    print("project renamed:", s.get(API, timeout=60).json()["project"]["name"])


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "drop":
        drop(args)
    elif cmd == "rename":
        rename(" ".join(args))
    else:
        {"plan": plan, "dedupe": dedupe, "upload": upload}[cmd]()
