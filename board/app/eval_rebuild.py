#!/usr/bin/env python3
"""Evaluate the SLM question rebuild for the Results section.

For each spoken question we simulate a perfect KWS (keep only our 18 keywords, in order),
rebuild with Qwen3.5-2B, and check: negation preserved, every keyword kept, keyword order
kept, and embedding similarity to the original question. Pass --kws-log to evaluate real
KWS output from logs/turns.jsonl instead.

  python eval_rebuild.py                 # -> logs/eval_rebuild.jsonl + summary
"""
import argparse, json, math, re, time

from config import WM, keywords
import llm

SPOKEN = [
    "Why is the water not draining?",
    "Why did the machine not drain?",
    "How do I clean the filter?",
    "How do I set the timer?",
    "What does the rinse cycle do?",
    "Why does my laundry smell?",
    "Why does the drum not spin?",
    "How much detergent should I use?",
    "How much water does a wash use?",
    "Why does the door not open after the cycle?",
    "How do I stop the wash?",
    "How do I start a rinse?",
    "What is the spin cycle for?",
    "Why is there water in the drum after the cycle?",
    "Can I use the timer with a delicate wash?",
    "Why does the machine not start?",
    "How do I clean the detergent drawer?",
    "What cycle should I use for towels?",
    "Why did the spin stop?",
    "Should I add detergent before water?",
    "Why is the door locked?",
    "How long does the wash take?",
    "Why not use the timer with wool?",
    "What water temperature should I choose?",
    "How do I stop the drain?",
    "Why is there a smell from the filter?",
    "What if the detergent does not dissolve in the water?",
    "How do I rinse without detergent?",
    "Why does the water not drain from the filter?",
    "When should I clean the door seal?",
]
NEG = re.compile(r"\b(not|n't|never|no)\b|n't", re.I)


def kws_words(sentence, vocab):
    toks = re.findall(r"[a-z]+", sentence.lower())
    stem = {"draining": "drain", "drained": "drain", "drains": "drain", "spinning": "spin",
            "spins": "spin", "spun": "spin", "rinsing": "rinse", "rinses": "rinse",
            "washing": "wash", "washes": "wash", "washed": "wash", "cycles": "cycle",
            "filters": "filter", "smells": "smell", "smelly": "smell", "starts": "start",
            "stopped": "stop", "cleaning": "clean", "doors": "door", "timers": "timer"}
    out = [stem.get(t, t) for t in toks]
    return [t for t in out if t in vocab]


def kw_in(rebuilt, w):
    if w == "not":
        return NEG.search(rebuilt) is not None  # "won't", "doesn't" count as keeping "not"
    forms = {"drain": r"drain\w*", "spin": r"spin\w*|spun", "rinse": r"rins\w*", "wash": r"wash\w*",
             "cycle": r"cycl\w*", "smell": r"smell\w*", "filter": r"filter\w*", "door": r"doors?",
             "start": r"start\w*", "stop": r"stop\w*", "clean": r"clean\w*"}
    return re.search(rf"\b({forms.get(w, re.escape(w))})", rebuilt, re.I) is not None


def order_kept(rebuilt, words):
    pos, last = [], -1
    low = rebuilt.lower()
    for w in words:
        m = re.search({"not": r"not|n't"}.get(w, re.escape(w[:4])), low)
        pos.append(m.start() if m else None)
    found = [p for p in pos if p is not None]
    return found == sorted(found)


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kws-log", help="evaluate real KWS turns from a turns.jsonl")
    a = ap.parse_args()
    vocab = set(keywords())
    cases = []
    if a.kws_log:
        for line in open(a.kws_log):
            r = json.loads(line)
            if r.get("spoken"):
                cases.append((r["spoken"], r["words"]))
    else:
        cases = [(s, kws_words(s, vocab)) for s in SPOKEN]

    out = WM / "logs" / f"eval_rebuild_{llm.PROMPT_VERSION}.jsonl"
    rows = []
    for spoken, words in cases:
        if not words:
            continue
        q, dt, tim = llm.rebuild_question(words)
        e = llm.embed([spoken, q])
        neg_needed = "not" in words
        r = {
            "spoken": spoken, "words": words, "rebuilt": q, "seconds": round(dt, 2),
            "negation_ok": (bool(NEG.search(q)) == neg_needed) if neg_needed else not NEG.search(q),
            "keywords_kept": sum(kw_in(q, w) for w in words) / len(words),
            "order_ok": order_kept(q, words),
            "similarity": round(cos(*e), 3),
            "retried": bool(tim.get("retried")),
        }
        rows.append(r)
        flag = "" if r["negation_ok"] and r["order_ok"] and r["keywords_kept"] == 1 else "  <-- check"
        print(f"{' '.join(words):28s} | {spoken:45s} -> {q}  [{dt:.1f}s]{flag}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    negs = [r for r in rows if "not" in r["words"]]
    pos = [r for r in rows if "not" not in r["words"]]
    print(f"\nprompt {llm.PROMPT_VERSION}: {n} questions | negation kept {sum(r['negation_ok'] for r in negs)}/{len(negs)} | "
          f"negation invented {sum(not r['negation_ok'] for r in pos)}/{len(pos)} | "
          f"all keywords kept {sum(r['keywords_kept'] == 1 for r in rows)}/{n} | "
          f"order kept {sum(r['order_ok'] for r in rows)}/{n} | "
          f"mean similarity {sum(r['similarity'] for r in rows) / n:.3f} | "
          f"mean rebuild {sum(r['seconds'] for r in rows) / n:.1f}s | "
          f"retried {sum(r['retried'] for r in rows)}/{n}")
    print("saved", out)


if __name__ == "__main__":
    main()
