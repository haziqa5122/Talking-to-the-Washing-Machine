#!/usr/bin/env python3
"""Talk to Your Washing Machine: KWS (.eim) -> word buffer -> Qwen3.5-2B rebuild -> RAG answer.

  python main.py                       # live mic
  python main.py --wav sample.wav      # run a recorded utterance through the full cascade
  python main.py --words why water not drain   # skip KWS (test SLM + RAG only)
  python main.py --devices             # list microphones

Every turn is logged as one JSON line in ~/washer/logs/turns.jsonl with per-stage
latency and RAM, which feeds the Results section.
"""
import argparse, json, time
from pathlib import Path

from config import WM, RAG_DB
import llm, rag, intents

LOG = WM / "logs" / "turns.jsonl"


def mem_mb():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0]) // 1024
    return {"used_mb": m["MemTotal"] - m["MemAvailable"], "available_mb": m["MemAvailable"]}


def rss_mb(name):
    total = 0
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if name in (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore"):
                for line in open(p / "status"):
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) // 1024
        except OSError:
            pass
    return total


def turn(words, kws_info=None):
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "words": words, "kws": kws_info or {}}
    q, rec["rebuild_s"], tim = intents.resolve(words)
    rec["method"], rec["group_p"] = tim["method"], tim["group_p"]
    rec["question"] = q
    rec["rebuild_tok_s"] = tim.get("predicted_per_second")
    if not q.strip():
        a = f"I only heard “{' '.join(words)}”. Could you ask the whole question again?"
    elif RAG_DB.exists():
        chunks, rec["retrieval_s"] = rag.search(q, words)
        rec["chunks"] = [{"id": c["id"], "section": c["section"], "score": c["score"]} for c in chunks]
        a, rec["answer_s"], tim = llm.answer(q, chunks)
        rec["answer_tok_s"] = tim.get("predicted_per_second")
        rec["prompt_tokens"] = tim.get("prompt_n")
    else:
        a = "(no manual indexed yet: run `python rag.py build manual.pdf`)"
    rec["answer"] = a
    rec["mem"] = mem_mb()
    rec["rss_mb"] = {"llm": rss_mb("Qwen3.5"), "embed": rss_mb("bge-small"), "app": rss_mb("main.py")}
    rec["total_s"] = round(sum(rec.get(k, 0) or 0 for k in ("rebuild_s", "retrieval_s", "answer_s")), 3)
    for k in ("rebuild_s", "retrieval_s", "answer_s"):
        if k in rec:
            rec[k] = round(rec[k], 3)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"\n  heard   : {' '.join(words)}")
    print(f"  question: {q}   ({rec['rebuild_s']}s)")
    print(f"  answer  : {a}")
    print(f"  timing  : kws {rec['kws'].get('kws_ms_avg', '-')} ms/window, rebuild {rec['rebuild_s']}s, "
          f"retrieval {rec.get('retrieval_s', '-')}s, answer {rec.get('answer_s', '-')}s | "
          f"RAM used {rec['mem']['used_mb']} MB")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", nargs="+")
    ap.add_argument("--wav")
    ap.add_argument("--devices", action="store_true")
    a = ap.parse_args()
    print("servers:", llm.health())
    if a.words:
        turn(a.words); return
    from kws import KeywordSpotter, list_devices
    if a.devices:
        list_devices(); return
    ks = KeywordSpotter()
    print(f"KWS model: {ks.project.get('name', '?')} | labels: {', '.join(ks.labels)}")
    try:
        src = ks.file_windows(a.wav) if a.wav else ks.mic_windows()
        if not a.wav:
            print("Listening... ask a question (Ctrl+C to quit)")
        for words, info in ks.utterances(src):
            turn(words, info)
    except KeyboardInterrupt:
        pass
    finally:
        ks.close()


if __name__ == "__main__":
    main()
