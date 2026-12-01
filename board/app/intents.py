"""Question bank + probabilistic matching: which known question did the user most likely ask?

Instead of letting the SLM write a question from scratch, score every question in a bank of common
washing-machine questions against the keywords the KWS model heard, using the model's own measured
error rates (naive Bayes over the 18 keywords):

  P(heard | question) = prod over keywords k of
      recall(k)            if k is in the question and was heard
      1 - recall(k)        if k is in the question and was NOT heard (missed)
      false_alarm(k)       if k is NOT in the question but was heard
      1 - false_alarm(k)   if k is neither in the question nor heard

plus a small bonus when the heard words come in the same order as in the question. A softmax over
the bank turns the scores into probabilities. If the best question is likely enough, the cascade
uses it directly (no SLM rebuild needed); otherwise it falls back to the SLM rebuild and offers the
top candidates as "Did you mean ...?".

  python intents.py why door not          # show the top candidates
"""
import json, math, os, re, sys
from pathlib import Path

from config import keywords

# Common questions, written from the sample manual's topics (start/stop, cycles, timer, door, water,
# drain, filter, spin, rinse, detergent, smell, wash quality). A manufacturer would use its own
# FAQ / support-call data here. (question, weight) marks the more common question in a group of
# questions that share the same keywords (prior weight 2 vs 1).
BANK = [
    # starting, stopping, cycles
    ("How do I start a wash?", 2),
    "How do I stop the wash?",
    "How do I stop the cycle?",
    "Why does the machine not start?",
    "Why did the wash stop?",
    "Why did the cycle stop?",
    ("What cycle should I use?", 2),
    "What cycle should I use for towels?",
    "What does the Eco cycle do?",
    "How long does the wash take?",
    "What is the Quick wash cycle?",
    "How do I start the drum clean cycle?",
    "Why does the wash take so long?",
    # timer
    ("How do I set the timer?", 2),
    "How do I cancel the timer?",
    "Why does the timer not start?",
    "What is the delay timer for?",
    "Can I use the timer with liquid detergent?",
    # door
    ("Why does the door not open?", 2),
    "Why is the door locked?",
    "How do I open the door after a power failure?",
    "How do I clean the door seal?",
    # water and draining
    ("Why is the water not draining?", 2),
    "Why does the machine not drain?",
    "Why is there water in the drum after the cycle?",
    "Why does water not come into the machine?",
    "Why is water leaking under the machine?",
    "How do I drain the water?",
    "What water pressure does the machine need?",
    "How much water does a wash use?",
    # filter
    ("How do I clean the filter?", 2),
    "How do I clean the drain filter?",
    "How often should I clean the filter?",
    "How do I clean the water inlet filter?",
    # spin
    ("Why does the drum not spin?", 2),
    "Why did the spin stop?",
    "How do I change the spin speed?",
    "Why is the spin so loud?",
    "How do I drain without a spin?",
    # rinse
    "How do I add an extra rinse?",
    "What does the rinse cycle do?",
    "How do I start a rinse and spin?",
    "Why is there detergent on my clothes after the rinse?",
    # detergent
    ("How much detergent should I use?", 2),
    "Where do I put the detergent?",
    "What detergent should I use?",
    "How do I clean the detergent drawer?",
    "Why is there too much detergent foam?",
    # smell and cleaning the machine
    ("Why does my laundry smell?", 2),
    "Why does the machine smell?",
    "How do I get rid of the smell?",
    "How do I clean the machine?",
    "How do I clean the drum?",
    # wash results
    "Why is my laundry not clean?",
    "What temperature should I wash at?",
    "How do I wash wool?",
    "How do I wash delicate clothes?",
]

# Clip-level rates measured in Edge Impulse Model Testing (kws_rates.json), adjusted for live use:
RECALL_SCALE = 0.8         # words inside sentences are missed more often (fluent recall 69% vs ~85%)
WINDOWS_PER_QUESTION = 8   # a question spans ~8 windows, each a chance for a false alarm
FALSE_ALARM_FLOOR = 0.02
OVERRIDES = {              # from the first live-microphone test
    "door": {"false_alarm": 0.15},   # "do" ("How do I ...") is often heard as "door"
    "not": {"recall_max": 0.5},      # unstressed "not" is often missed in fluent speech
}
ORDER_WEIGHT = 1.0         # log-bonus for heard words in the question's order (0..1 fraction of pairs)
TEMPERATURE = 1.0
MIN_PROBABILITY = 0.5      # below this, fall back to the SLM rebuild
_STEM = {"draining": "drain", "drained": "drain", "drains": "drain", "spinning": "spin", "spins": "spin",
         "spun": "spin", "rinsing": "rinse", "rinses": "rinse", "washing": "wash", "washes": "wash",
         "washed": "wash", "cycles": "cycle", "filters": "filter", "smells": "smell", "smelly": "smell",
         "starts": "start", "starting": "start", "stopped": "stop", "stops": "stop", "cleaning": "clean",
         "doors": "door", "timers": "timer", "never": "not"}


def tag(question, vocab):
    """Keywords a KWS model could hear in this question, in order (n't counts as "not")."""
    q = re.sub(r"n't\b", " not", question.lower())
    return [w for w in (_STEM.get(t, t) for t in re.findall(r"[a-z]+", q)) if w in vocab]


def _rates(vocab):
    raw = json.loads(Path(__file__).with_name("kws_rates.json").read_text())["rates"]
    out = {}
    for k in vocab:
        r = raw.get(k, {"recall": 0.8, "false_alarm": 0.005})
        recall = r["recall"] * RECALL_SCALE
        fa = max(FALSE_ALARM_FLOOR, 1 - (1 - r["false_alarm"]) ** WINDOWS_PER_QUESTION)
        o = OVERRIDES.get(k, {})
        recall = min(recall, o.get("recall_max", 1.0))
        fa = o.get("false_alarm", fa)
        out[k] = (recall, fa)
    return out


def _order(heard, qwords):
    """Fraction of heard-word pairs that appear in the same order in the question."""
    pos = {w: i for i, w in reversed(list(enumerate(qwords)))}
    both = [w for w in heard if w in pos]
    pairs = [(a, b) for i, a in enumerate(both) for b in both[i + 1:]]
    return sum(pos[a] < pos[b] for a, b in pairs) / len(pairs) if pairs else 0.0


class Matcher:
    def __init__(self, bank=BANK):
        self.vocab = keywords()
        self.rates = _rates(self.vocab)
        entries = [b if isinstance(b, tuple) else (b, 1) for b in bank]
        self.bank = [(q, tag(q, self.vocab), w) for q, w in entries]

    def score(self, heard):
        heard = list(dict.fromkeys(w for w in heard if w in self.vocab))
        hs = set(heard)
        logs = []
        for q, qw, w in self.bank:
            qs = set(qw)
            lp = math.log(w)  # prior
            for k in self.vocab:
                r, fa = self.rates[k]
                if k in qs:
                    lp += math.log(r if k in hs else 1 - r)
                else:
                    lp += math.log(fa if k in hs else 1 - fa)
            lp += ORDER_WEIGHT * _order(heard, qw)
            logs.append(lp / TEMPERATURE)
        m = max(logs)
        z = sum(math.exp(l - m) for l in logs)
        ranked = sorted(((math.exp(l - m) / z, q, qw) for l, (q, qw, _) in zip(logs, self.bank)), reverse=True)
        return [{"question": q, "p": round(p, 4), "keywords": qw} for p, q, qw in ranked]

    def best(self, heard, k=3):
        """-> (question or None if not confident, top-k candidates)."""
        ranked = self.score(heard)
        top = ranked[:k]
        content = [w for w in heard if w not in ("how", "what", "why", "not")]
        # confidence of the intent = total probability of the questions that share the top keyword set
        group = sum(c["p"] for c in ranked if set(c["keywords"]) == set(top[0]["keywords"])) if top else 0
        q = top[0]["question"] if top and content and group >= MIN_PROBABILITY else None
        return q, top, round(group, 4)


_matcher = None
USE_BANK = os.environ.get("WM_INTENTS", "1") != "0"


def resolve(words):
    """Heard keywords -> (question, seconds, info). Bank match when confident, else the SLM rebuild.
    info: method ("bank" or "slm"), group_p, candidates (top 3), retried."""
    import time
    t = time.perf_counter()
    q, top, group = matcher().best(words) if USE_BANK else (None, [], 0.0)
    if q:
        return q, time.perf_counter() - t, {"method": "bank", "group_p": group, "candidates": top}
    import llm
    q, dt, tim = llm.rebuild_question(words)
    return q, time.perf_counter() - t, {"method": "slm", "group_p": group, "candidates": top,
                                        "retried": tim.get("retried", False)}


def matcher():
    global _matcher
    if _matcher is None:
        _matcher = Matcher()
    return _matcher


if __name__ == "__main__":
    m = matcher()
    q, top, group = m.best(sys.argv[1:])
    for c in top:
        print(f"{c['p']:.3f}  {c['question']}   [{' '.join(c['keywords'])}]")
    print(f"-> {q or '(not confident: fall back to the SLM rebuild)'}   (intent group p={group:.2f})")
