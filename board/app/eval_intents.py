#!/usr/bin/env python3
"""Question bank (intents.py) vs free SLM rebuild (llm.py, prompt v5) on the 30 test questions.

For each input stage, both methods turn the heard keywords into a question, then we measure
  - similarity of the question to what was actually spoken (bge cosine, as in eval_rebuild.py),
  - manual retrieval hit@2 against the hand-labelled sections (as in eval_rag.py),
  - for the bank: right intent (the bank question equivalent to the spoken one, where one exists),
    how often it was confident enough to skip the SLM, and the time saved.
Stages: perfect keywords, fluent and keyword-style recordings through the in-context KWS model.

  python eval_intents.py        -> logs/eval_intents.jsonl + summary
"""
import json, statistics, time

from config import WM, keywords
import intents, llm, rag
from eval_rebuild import SPOKEN, kws_words, cos

# manual sections that answer each question (same labels as eval_rag.py)
GOLD = [[12, 11], [12, 11], [11], [7], [13], [15], [10], [4], [], [8], [2], [5, 13], [10], [12, 11, 9],
        [7], [6, 16], [4], [5], [10], [4, 6], [8], [5], [7], [5], [2, 5, 12], [15, 11], [4, 13], [13, 5],
        [11, 12], [14, 15]]
# the bank question that means the same as each spoken question (None = not in the bank)
SAME = ["Why is the water not draining?", "Why does the machine not drain?", "How do I clean the filter?",
        "How do I set the timer?", "What does the rinse cycle do?", "Why does my laundry smell?",
        "Why does the drum not spin?", "How much detergent should I use?", "How much water does a wash use?",
        "Why does the door not open?", "How do I stop the wash?", "How do I start a rinse and spin?", None,
        "Why is there water in the drum after the cycle?", None, "Why does the machine not start?",
        "How do I clean the detergent drawer?", "What cycle should I use for towels?", "Why did the spin stop?",
        None, "Why is the door locked?", "How long does the wash take?", None,
        "What temperature should I wash at?", None, None, None, None, "Why is the water not draining?", None]
L = WM / "logs"


def load(name):
    rows = {r["spoken"]: r for r in map(json.loads, (L / name).read_text().splitlines())}
    return [rows[s]["heard"] if s in rows else None for s in SPOKEN]


def sec(c):
    h = c["section"].split(".")[0]
    return int(h) if h.isdigit() else -1


def main():
    vocab = keywords()
    stages = {"perfect keywords": [kws_words(s, vocab) for s in SPOKEN],
              "keyword-style speech": load("eval_cascade_tele_context.jsonl"),
              "fluent speech": load("eval_cascade_context.jsonl")}
    emb = {}
    def e(t):
        if t not in emb:
            emb[t] = llm.embed([t])[0]
        return emb[t]
    m = intents.matcher()
    out = open(L / "eval_intents.jsonl", "w")
    summary = []
    for st, cases in stages.items():
        agg = {k: [] for k in ("sim_slm", "sim_mix", "hit_slm", "hit_mix", "t_slm", "t_mix")}
        confident = right = covered = 0
        for spoken, gold, same, words in zip(SPOKEN, GOLD, SAME, cases):
            if words is None:
                continue
            t0 = time.perf_counter()
            bank_q, top, group = m.best(words)
            t_bank = time.perf_counter() - t0
            slm_q, t_slm, _ = llm.rebuild_question(words)
            mix_q = bank_q or slm_q
            t_mix = t_bank + (0 if bank_q else t_slm)
            rec = {"stage": st, "spoken": spoken, "words": words, "bank": bank_q, "group_p": group,
                   "top": [c["question"] for c in top], "slm": slm_q, "same": same}
            for name, q in (("slm", slm_q), ("mix", mix_q)):
                if q:
                    rec[f"sim_{name}"] = round(cos(e(spoken), e(q)), 3)
                    if gold:
                        chunks, _ = rag.search(q, words)
                        rec[f"hit_{name}"] = any(sec(c) in gold for c in chunks)
                else:
                    rec[f"sim_{name}"] = 0.0
                    rec[f"hit_{name}"] = False if gold else None
                agg[f"sim_{name}"].append(rec[f"sim_{name}"])
                if gold:
                    agg[f"hit_{name}"].append(rec[f"hit_{name}"])
            agg["t_slm"].append(t_slm); agg["t_mix"].append(t_mix)
            confident += bool(bank_q)
            if same:
                covered += 1
                right += bank_q == same or (not bank_q and top and top[0]["question"] == same and False)
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"[{st}] {' '.join(words):28s} bank={bank_q or '-'} (p={group:.2f}) | slm={slm_q}")
        n = len(agg["sim_slm"])
        summary.append(
            f"[{st}] n={n} | SLM only: similarity {statistics.mean(agg['sim_slm']):.3f}, retrieval hit@2 "
            f"{sum(agg['hit_slm'])}/{len(agg['hit_slm'])}, {statistics.mean(agg['t_slm']):.1f} s | "
            f"bank + SLM fallback: similarity {statistics.mean(agg['sim_mix']):.3f}, hit@2 "
            f"{sum(agg['hit_mix'])}/{len(agg['hit_mix'])}, {statistics.mean(agg['t_mix']):.1f} s | "
            f"bank confident {confident}/{n}, right intent {right}/{covered} covered questions")
    print("\n" + "\n".join(summary))


if __name__ == "__main__":
    main()
