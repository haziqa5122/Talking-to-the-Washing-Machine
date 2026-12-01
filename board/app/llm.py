"""Thin clients for the two llama-server instances (OpenAI-compatible API)."""
import json
import time
import requests

from config import LLM_URL, EMBED_URL, APPLIANCE

import os
PROMPT_VERSION = os.environ.get("WM_PROMPT", "v5")

REBUILD_SYSTEM = f"""You are the voice interface of a {APPLIANCE}. A keyword spotter heard the user and \
returns only the keywords it recognised, in the order they were spoken. Filler words are missing.
Rebuild the ONE question the user most likely asked.
Rules:
- Output only the question, nothing else, on one line, ending with "?".
- Use every keyword. Keep their order unless English grammar needs a small change.
- If "not" is present, the question MUST stay negative ("not", "doesn't", "won't"). Never drop or flip it.
- Do not add new topics, parts or problems that are not implied by the keywords.
- Never add a washing-machine part or action that is not one of the keywords. If the keywords are not enough for a specific question, ask the simplest question that uses only them.
- Do not answer the question."""

# v1: the naive baseline for the Results section. All examples are problem-shaped and several
# share word sequences with the eval set, so the model copies them and invents "not".
REBUILD_SHOTS_V1 = [
    ("why water not drain", "Why is the water not draining?"),
    ("how clean filter", "How do I clean the filter?"),
    ("what cycle", "What does the cycle do?"),
    ("why spin not", "Why is the spin not working?"),
    ("how detergent water", "How much detergent and water should I add?"),
    ("wash not start", "Why does the wash not start?"),
]

# v3: examples disjoint from the eval set + a hard negation guard in code: if KWS did not hear
# "not", the negation tokens are banned with logit_bias, so the SLM cannot flip the meaning.
# (v2, a stricter prompt alone, only cut invented negation from 4/21 to 3/21 in an early
# pilot, so it was dropped.)
REBUILD_SHOTS_V3 = [
    ("why rinse stop", "Why did the rinse stop?"),
    ("why door not", "Why is the door not opening?"),
    ("how detergent", "How much detergent do I need?"),
    ("how timer start", "How do I start the timer?"),
    ("what filter", "What is the filter for?"),
]
# v4 = v3 + a "check and retry" step: every heard keyword (including "not") must appear in the
# question; if one is missing, the SLM gets one more turn naming the missing words. The v3 shot
# "how detergent" was replaced because the model kept copying it for unrelated inputs.
REBUILD_SHOTS_V4 = [
    ("why rinse stop", "Why did the rinse stop?"),
    ("why door not", "Why is the door not opening?"),
    ("how timer start", "How do I start the timer?"),
    ("what filter", "What is the filter for?"),
    ("why rinse not water", "Why does the rinse not use water?"),
]
# v5 (after the first live-microphone test): the "how timer start" shot made the model add "timer"
# to unrelated questions ("how stop start" -> "How do I stop the timer?"), so
#  - keywords that were NOT heard are banned with logit_bias, like the negation guard,
#  - repeated words are merged ("door door door" -> "door"),
#  - with no content keyword at all (only how/what/why/not) we ask the user to repeat instead of
#    guessing ("why" -> "Why is the machine making a noise?"),
#  - shots use a different "how X Y" pattern than the eval set.
REBUILD_SHOTS_V5 = [
    ("why rinse stop", "Why did the rinse stop?"),
    ("why door not", "Why is the door not opening?"),
    ("how start wash", "How do I start a wash?"),
    ("how drain water", "How do I drain the water?"),
    ("how clean door", "How do I clean the door?"),
    ("what filter", "What is the filter for?"),
    ("why rinse not water", "Why does the rinse not use water?"),
]
NEGATION_TOKENS = [" not", "not", " Not", "'t", "’t", " never", " no", " No", " cannot"]
QUESTION_ONLY = {"how", "what", "why", "not"}

REBUILD_SHOTS = {"v1": REBUILD_SHOTS_V1, "v3": REBUILD_SHOTS_V3, "v4": REBUILD_SHOTS_V4}.get(PROMPT_VERSION, REBUILD_SHOTS_V5)
NEGATION_GUARD = PROMPT_VERSION != "v1"
CHECK_AND_RETRY = PROMPT_VERSION not in ("v1", "v3")
KEYWORD_GUARD = PROMPT_VERSION not in ("v1", "v3", "v4")


def _keyword_ban(words):
    """Token strings for content keywords that were not heard (the model may not invent them)."""
    from config import keywords
    ban = []
    for k in keywords():
        if k not in QUESTION_ONLY and k not in words:
            ban += [" " + k, " " + k.capitalize()]
    return ban

import re
_KW_FORMS = {"drain": r"drain\w*", "spin": r"spin\w*|spun", "rinse": r"rins\w*", "wash": r"wash\w*",
             "cycle": r"cycl\w*", "smell": r"smell\w*", "filter": r"filter\w*", "door": r"doors?",
             "start": r"start\w*", "stop": r"stop\w*", "clean": r"clean\w*", "timer": r"timers?"}
_NEG = re.compile(r"\b(not|never|no)\b|n't", re.I)


def keyword_present(question, word):
    """True if the heard keyword (or an inflected form; any negation for 'not') is in the question."""
    if word == "not":
        return _NEG.search(question) is not None
    return re.search(rf"\b({_KW_FORMS.get(word, re.escape(word))})", question, re.I) is not None

ANSWER_SYSTEMS = {
    # v1: first version (long answers, over-refuses when the excerpt answers it indirectly)
    "v1": f"""You answer questions about a {APPLIANCE} using ONLY the manual excerpts provided.
If the excerpts do not contain the answer, reply exactly: "The manual doesn't cover that."
Answer in at most two short sentences, as plain text suitable for reading aloud.""",
    # v2: one short spoken sentence (generation dominates latency at ~3.4 tok/s on the UNO Q),
    #     and use related advice from the excerpts instead of refusing
    "v2": f"""You are the voice of a {APPLIANCE}. Answer the user's question in ONE short sentence of at most
25 words, using only the manual excerpts provided. If the excerpts contain related advice, give it.
Only if nothing in the excerpts is relevant, reply exactly: "The manual doesn't cover that."
Plain text for reading aloud: no lists, no section numbers, do not start with "The manual".""",
}
ANSWER_VERSION = os.environ.get("WM_ANSWER", "v2")
ANSWER_SYSTEM = ANSWER_SYSTEMS[ANSWER_VERSION]
ANSWER_MAX_TOKENS = {"v1": 120, "v2": 50}[ANSWER_VERSION]
_REFUSAL = re.compile(r"(does ?n.?t|does not|do not|don.?t) (cover|contain|mention|provide)", re.I)


def is_refusal(text):
    return _REFUSAL.search(text or "") is not None


# llama-server runs with -np 2: slot 0 keeps the rebuild few-shot prompt cached, slot 1 the answers.
# With one slot, every answer evicted the ~300-token rebuild prefix (rebuild 3.4 s -> 24 s).
SLOT_REBUILD, SLOT_ANSWER = 0, 1


def _chat(messages, max_tokens, temperature=0.0, ban=None, slot=None):
    t = time.perf_counter()
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if slot is not None:
        body["id_slot"] = slot  # keep each prompt's prefix cached in its own server slot
    if ban:
        body["logit_bias"] = [[s, False] for s in ban]  # llama-server: false = never sample
    r = requests.post(f"{LLM_URL}/v1/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    j = r.json()
    text = j["choices"][0]["message"]["content"].strip()
    timings = j.get("timings", {})
    return text, time.perf_counter() - t, timings


def rebuild_question(words):
    """-> (question, seconds, timings). The question is "" when there is nothing to rebuild from."""
    if KEYWORD_GUARD:
        words = list(dict.fromkeys(words))  # overlapping windows / echoes: keep the first occurrence
        if not [w for w in words if w not in QUESTION_ONLY]:
            return "", 0.0, {"retried": False, "skipped": "no content keyword"}
    msgs = [{"role": "system", "content": REBUILD_SYSTEM}]
    for kw, q in REBUILD_SHOTS:
        msgs += [{"role": "user", "content": kw}, {"role": "assistant", "content": q}]
    msgs.append({"role": "user", "content": " ".join(words)})
    ban = (NEGATION_TOKENS if NEGATION_GUARD and "not" not in words else []) +           (_keyword_ban(words) if KEYWORD_GUARD else [])
    ban = ban or None

    def clean(t):
        t = t.splitlines()[0].strip().strip('"') if t else ""
        return t.rstrip(".!") + "?" if t and not t.endswith("?") else t

    text, dt, timings = _chat(msgs, max_tokens=40, ban=ban, slot=SLOT_REBUILD)
    text = clean(text)
    timings = dict(timings, retried=False)
    missing = [w for w in dict.fromkeys(words) if not keyword_present(text, w)]
    if CHECK_AND_RETRY and missing:
        fix = msgs + [{"role": "assistant", "content": text},
                      {"role": "user", "content": "That question leaves out: " + ", ".join(missing)
                       + ". Rewrite it so it uses every keyword: " + " ".join(words) + "."}]
        text2, dt2, _ = _chat(fix, max_tokens=40, ban=ban, slot=SLOT_REBUILD)
        text2 = clean(text2)
        dt += dt2
        if len([w for w in words if not keyword_present(text2, w)]) < len(missing):
            text = text2
        timings["retried"] = True
    return text, dt, timings


def answer_messages(question, chunks):
    ctx = "\n\n".join(f"[{c['section']}]\n{c['text']}" for c in chunks)
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Manual excerpts:\n{ctx}\n\nQuestion: {question}"},
    ]


def answer(question, chunks):
    return _chat(answer_messages(question, chunks), max_tokens=ANSWER_MAX_TOKENS, slot=SLOT_ANSWER)


def answer_stream(question, chunks):
    """Like answer(), but yields text pieces as llama-server generates them; the last item is
    a dict {"text", "seconds", "first_token_s", "timings"}."""
    body = {
        "messages": answer_messages(question, chunks),
        "max_tokens": ANSWER_MAX_TOKENS, "temperature": 0.0, "top_p": 1.0, "stream": True, "id_slot": SLOT_ANSWER,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    t = time.perf_counter(); first = None; parts = []; timings = {}
    with requests.post(f"{LLM_URL}/v1/chat/completions", json=body, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: ") or line == "data: [DONE]":
                continue
            j = json.loads(line[6:])
            timings = j.get("timings", timings)
            for ch in j.get("choices", []):
                piece = (ch.get("delta") or {}).get("content")
                if piece:
                    if first is None:
                        first = time.perf_counter() - t
                    parts.append(piece)
                    yield piece
    yield {"text": "".join(parts).strip(), "seconds": time.perf_counter() - t,
           "first_token_s": first, "timings": timings}


def embed(texts):
    r = requests.post(f"{EMBED_URL}/v1/embeddings", json={"input": texts}, timeout=300)
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]


def health():
    out = {}
    for name, url in (("llm", LLM_URL), ("embed", EMBED_URL)):
        try:
            out[name] = requests.get(f"{url}/health", timeout=5).json().get("status", "?")
        except Exception as e:
            out[name] = f"down ({e.__class__.__name__})"
    return out
