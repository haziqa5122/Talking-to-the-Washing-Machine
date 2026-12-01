#!/usr/bin/env python3
"""End-to-end cascade test on recorded/synthesized questions:
   WAV -> .eim KWS (1 s windows every 250 ms) -> word buffer -> SLM rebuild.
Scores the heard words against the keywords actually spoken, and the rebuilt question
against the spoken one. Writes logs/eval_cascade.jsonl.

  python eval_cascade.py [--dir ~/washer/data/sentences]
"""
import argparse, json, time
from pathlib import Path

from config import WM, keywords, KWS_THRESHOLD
from eval_rebuild import kws_words, cos
from kws import KeywordSpotter
import llm


def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(WM / "data/sentences"))
    ap.add_argument("--kws-only", action="store_true", help="skip the SLM rebuild (fast threshold sweeps)")
    a = ap.parse_args()
    vocab = set(keywords())
    items = json.load(open(Path(a.dir) / "manifest.json"))
    ks = KeywordSpotter()
    rows = []
    try:
        for it in items:
            expected = kws_words(it["spoken"], vocab)
            t = time.perf_counter()
            heard, info = [], {}
            for words, inf in ks.utterances(ks.file_windows(str(Path(a.dir) / it["file"]))):
                heard += words; info = inf
            kws_s = time.perf_counter() - t
            q, dt, tim = llm.rebuild_question(heard) if heard and not a.kws_only else ("", 0.0, {})
            sim = cos(*llm.embed([it["spoken"], q])) if q else 0.0
            common = lcs(expected, heard)
            r = {"spoken": it["spoken"], "expected": expected, "heard": heard, "rebuilt": q,
                 "exact_words": heard == expected,
                 "kw_recall": common / max(1, len(expected)),
                 "kw_precision": common / max(1, len(heard)),
                 "not_expected": "not" in expected, "not_heard": "not" in heard,
                 "similarity": round(sim, 3), "rebuild_s": round(dt, 2),
                 "kws_ms_avg": info.get("kws_ms_avg"), "kws_wall_s": round(kws_s, 2)}
            rows.append(r)
            mark = "OK " if r["exact_words"] else "   "
            if not a.kws_only:
                print(f"{mark}{' '.join(expected):26s} | heard: {' '.join(heard):30s} -> {q}")
    finally:
        ks.close()
    out = WM / "logs/eval_cascade.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    neg = [r for r in rows if r["not_expected"]]
    pos = [r for r in rows if not r["not_expected"]]
    print(f"\n{n} spoken questions | threshold {KWS_THRESHOLD}")
    print(f"exact keyword sequence: {sum(r['exact_words'] for r in rows)}/{n} | "
          f"keyword recall {100*sum(r['kw_recall'] for r in rows)/n:.0f}% | "
          f"precision {100*sum(r['kw_precision'] for r in rows)/n:.0f}%")
    print(f"'not' heard when spoken: {sum(r['not_heard'] for r in neg)}/{len(neg)} | "
          f"'not' falsely heard: {sum(r['not_heard'] for r in pos)}/{len(pos)}")
    print(f"mean similarity spoken vs rebuilt: {sum(r['similarity'] for r in rows)/n:.3f} | "
          f"mean rebuild {sum(r['rebuild_s'] for r in rows)/n:.1f}s")
    print("saved", out)


if __name__ == "__main__":
    main()
