#!/usr/bin/env python3
"""RAG + answer evaluation over the 30 test questions, for each stage of the cascade:

  spoken     the question as actually spoken (upper bound: perfect speech recognition)
  rebuilt    Qwen rebuild from the perfect keywords      (logs/eval_rebuild_v4.jsonl)
  isolated   rebuild from what the isolated-word KWS heard (logs/eval_cascade_t080.jsonl)
  context    rebuild from what the in-context KWS heard    (logs/eval_cascade_context.jsonl)
  tele       same, keyword-style recordings (pauses)       (logs/eval_cascade_tele_context.jsonl)

Retrieval is scored against hand-labelled manual sections (hit@1, hit@k). Answers are logged
to logs/eval_rag_<answer version>.jsonl.   python eval_rag.py [--stages spoken context] [--no-answer]
"""
import argparse, json, statistics, time
from pathlib import Path

from config import WM, TOP_K, keywords
import llm, rag
from eval_rebuild import SPOKEN, kws_words

# manual section numbers that answer each question ([] = the manual doesn't cover it)
GOLD = [[12, 11], [12, 11], [11], [7], [13], [15], [10], [4], [], [8], [2], [5, 13], [10], [12, 11, 9],
        [7], [6, 16], [4], [5], [10], [4, 6], [8], [5], [7], [5], [2, 5, 12], [15, 11], [4, 13], [13, 5],
        [11, 12], [14, 15]]
assert len(GOLD) == len(SPOKEN)
L = WM / "logs"


def load(name, qkey, wkey):
    p = L / name
    if not p.exists():
        return None
    rows = {r["spoken"]: r for r in map(json.loads, p.read_text().splitlines())}
    return [(rows[s][qkey], rows[s][wkey]) if s in rows else None for s in SPOKEN]


def sec(chunk):
    head = chunk["section"].split(".")[0]
    return int(head) if head.isdigit() else -1


ap = argparse.ArgumentParser()
ap.add_argument("--stages", nargs="*", default=["spoken", "rebuilt", "isolated", "context"])
ap.add_argument("--no-answer", action="store_true", help="retrieval only")
a = ap.parse_args()
vocab = keywords()
stages = {
    "spoken": [(s, kws_words(s, vocab)) for s in SPOKEN],
    "rebuilt": load("eval_rebuild_v4.jsonl", "rebuilt", "words"),
    "isolated": load("eval_cascade_t080.jsonl", "rebuilt", "heard"),
    "context": load("eval_cascade_context.jsonl", "rebuilt", "heard"),
    "tele": load("eval_cascade_tele_context.jsonl", "rebuilt", "heard"),
}
out = open(L / f"eval_rag_{'retrieval' if a.no_answer else llm.ANSWER_VERSION}.jsonl", "w")
summary = []
for st in a.stages:
    cases = stages.get(st)
    if not cases:
        print(f"[{st}] no input log, skipped"); continue
    h1 = hk = n = refused_ok = refused_bad = empty = 0
    rt, at, tps, wl = [], [], [], []
    for spoken, gold, case in zip(SPOKEN, GOLD, cases):
        if case is None:
            continue
        q, words = case
        if not q.strip():  # KWS heard nothing usable -> the app says "sorry, I didn't catch that"
            empty += 1; n += bool(gold)
            print(f"[{st}] (no question) <- {words}"); continue
        chunks, r_s = rag.search(q, words)
        ans, a_s, tim = ("", 0.0, {}) if a.no_answer else llm.answer(q, chunks)
        secs = [sec(c) for c in chunks]
        refused = llm.is_refusal(ans)
        rec = {"stage": st, "spoken": spoken, "question": q, "words": words, "gold": gold, "sections": secs,
               "answer": ans, "retrieval_s": round(r_s, 3), "answer_s": round(a_s, 2),
               "answer_tok_s": tim.get("predicted_per_second"), "prompt_tokens": tim.get("prompt_n")}
        out.write(json.dumps(rec) + "\n"); out.flush()
        rt.append(r_s); at.append(a_s); wl.append(len(ans.split()))
        if tim.get("predicted_per_second"):
            tps.append(tim["predicted_per_second"])
        if gold:
            n += 1
            h1 += secs[0] in gold
            hk += any(s in gold for s in secs)
            refused_bad += refused
        else:
            refused_ok += refused
        print(f"[{st}] {q!r} -> {secs} {'OK' if not gold or any(s in gold for s in secs) else 'MISS'} | {ans}")
    summary.append(f"[{st}] retrieval hit@1 {h1}/{n}, hit@{TOP_K} {hk}/{n} | refused answerable {refused_bad}/{n}, "
                   f"refused unanswerable {refused_ok}/{len(GOLD) - n} | no question {empty} | retrieval "
                   f"{1000 * statistics.mean(rt):.0f} ms, answer {statistics.mean(at):.1f} s, "
                   f"{statistics.mean(wl):.0f} words ({statistics.mean(tps) if tps else 0:.1f} tok/s)")
print("\n" + "\n".join(summary))
