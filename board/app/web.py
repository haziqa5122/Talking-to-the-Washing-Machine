#!/usr/bin/env python3
"""Text web UI for the washing machine cascade (standard library only).

  python web.py [--port 8000] [--no-mic]

Open http://<board-ip>:8000 (or over USB: ssh -L 8000:127.0.0.1:8000 unoq-usb, then http://localhost:8000).

One audio thread runs Edge Impulse KWS continuously on the USB mic (if one is found) or on a test
recording picked in the page (played back in real time, so the page shows it as if it were heard).
Each closed utterance goes to a worker thread: Qwen rebuilds the question, RAG finds the manual
excerpts, and the answer streams to the page token by token. All stages are pushed to the browser
with Server-Sent Events (/events). Turns are also logged to logs/turns.jsonl like main.py.
"""
import argparse, json, queue, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, unquote

import numpy as np

from config import WM, RAG_DB, KWS_HOP_MS, KWS_THRESHOLD, APPLIANCE, LIVE_RECORD_FLAG, keywords
import llm, rag, intents
from main import mem_mb, rss_mb, LOG

STATIC = Path(__file__).with_name("static")
SETS = {"fluent": WM / "data" / "sentences"}  # the 30 test questions, spoken as normal sentences


# ---------------- event bus (one queue per open page) ----------------
class Bus:
    def __init__(self):
        self.subs, self.lock = set(), threading.Lock()

    def sub(self):
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.subs.add(q)
        return q

    def unsub(self, q):
        with self.lock:
            self.subs.discard(q)

    def pub(self, kind, **data):
        msg = json.dumps({"type": kind, "t": time.time(), **data})
        with self.lock:
            for q in list(self.subs):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass


bus = Bus()
state = {"busy": False, "mic": False, "kws": None, "source": "idle", "error": None}
wav_jobs, turn_jobs = queue.Queue(), queue.Queue()


# ---------------- pipeline: one turn ----------------
def run_turn(words=None, question=None, kws_info=None, spoken=None):
    state["busy"] = True
    bus.pub("busy", busy=True)
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "words": words or [], "kws": kws_info or {},
           "source": "web", "spoken": spoken}
    try:
        info = {}
        if question is None:
            bus.pub("stage", stage="rebuild")
            question, rec["rebuild_s"], info = intents.resolve(words)
            rec.update(method=info["method"], group_p=info["group_p"], retried=info.get("retried", False),
                       candidates=[{"question": c["question"], "p": c["p"]} for c in info["candidates"]])
        else:
            rec["rebuild_s"] = 0.0
            rec["method"] = "typed"
        rec["question"] = question
        bus.pub("question", question=question, seconds=round(rec["rebuild_s"], 2),
                retried=rec.get("retried", False), typed=not words, method=rec["method"],
                group_p=info.get("group_p"), candidates=rec.get("candidates", []))
        if not question.strip():
            answer = (f"I only heard “{' '.join(words)}”. Could you ask the whole question again?"
                      if words else "Sorry, I didn't catch that. Could you ask again?")
            bus.pub("token", text=answer)
        elif not RAG_DB.exists():
            answer = "No manual is indexed yet: run python rag.py build manual.pdf on the board."
            bus.pub("token", text=answer)
        else:
            bus.pub("stage", stage="retrieval")
            chunks, rec["retrieval_s"] = rag.search(question, words)
            rec["chunks"] = [{"id": c["id"], "section": c["section"], "score": c["score"]} for c in chunks]
            bus.pub("sources", chunks=[{"section": c["section"], "text": c["text"]} for c in chunks],
                    ms=round(rec["retrieval_s"] * 1000))
            bus.pub("stage", stage="answer")
            for piece in llm.answer_stream(question, chunks):
                if isinstance(piece, dict):
                    answer = piece["text"]
                    tim = piece["timings"]
                    rec.update(answer_s=round(piece["seconds"], 2),
                               first_token_s=round(piece["first_token_s"] or 0, 2),
                               prompt_tokens=tim.get("prompt_n"), prompt_ms=tim.get("prompt_ms"),
                               answer_tokens=tim.get("predicted_n"),
                               answer_tok_s=tim.get("predicted_per_second"))
                else:
                    bus.pub("token", text=piece)
        rec["answer"] = answer
        rec["refused"] = llm.is_refusal(answer)
        rec["mem"] = mem_mb()
        rec["rss_mb"] = {"llm": rss_mb("Qwen3.5"), "embed": rss_mb("bge-small")}
        rec["total_s"] = round(sum(rec.get(k) or 0 for k in ("rebuild_s", "retrieval_s", "answer_s")), 2)
        if "retrieval_s" in rec:
            rec["retrieval_s"] = round(rec["retrieval_s"], 3)
        rec["rebuild_s"] = round(rec["rebuild_s"], 2)
        bus.pub("done", rec=rec)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:
        traceback.print_exc()
        bus.pub("error", message=f"{e.__class__.__name__}: {e}")
    finally:
        state["busy"] = False
        bus.pub("busy", busy=False)


def turn_worker():
    # warm-up: cache the rebuild few-shot prompt in its server slot so the first real question
    # doesn't pay ~20 s of prompt processing
    try:
        state["busy"] = True
        llm.rebuild_question(["how", "start", "wash"])
    except Exception as e:
        print("warm-up failed:", e)
    finally:
        state["busy"] = False
        bus.pub("busy", busy=False)
    while True:
        job = turn_jobs.get()
        run_turn(**job)


# ---------------- audio: KWS on the mic or on a test recording ----------------
def open_mic(ks):
    try:
        import pyaudio
        from kws import _find_device, MicStream
        from config import MIC_DEVICE
        pa = pyaudio.PyAudio()
        dev = _find_device(pa, MIC_DEVICE)
        if dev is None:  # auto: first USB capture device (the board's own codec has no mic fitted)
            usb = [i for i in range(pa.get_device_count())
                   if pa.get_device_info_by_index(i)["maxInputChannels"] > 0
                   and "usb" in pa.get_device_info_by_index(i)["name"].lower()]
            if not usb:
                raise RuntimeError("no USB microphone (set WM_MIC to use another input)")
            dev = usb[0]
        name = pa.get_device_info_by_index(dev)["name"]
        mic = MicStream(pa, dev, ks.sr, int(ks.sr * KWS_HOP_MS / 1000))
        if mic.rate != ks.sr:
            name += f" ({mic.rate // 1000 if mic.rate % 1000 == 0 else mic.rate / 1000} kHz, resampled)"
        print("microphone:", name)
        return mic, name
    except Exception as e:
        print("no microphone:", e)
        return None, None


class LiveRecorder:
    """While logs/live/RECORD exists, append mic audio (16 kHz, after resampling and the high-pass
    filter, i.e. exactly what the model hears) to logs/live/<session>.wav and each window's top-3
    scores to <session>.jsonl. Used to diagnose real-microphone performance."""

    def __init__(self, sr):
        self.sr, self.wav, self.log, self.t0 = sr, None, None, None

    def _on(self):
        if LIVE_RECORD_FLAG.exists():
            if self.wav is None:
                import soundfile as sf
                name = time.strftime("%Y%m%d-%H%M%S")
                self.wav = sf.SoundFile(LIVE_RECORD_FLAG.parent / f"{name}.wav", "w", self.sr, 1, "PCM_16")
                self.log = open(LIVE_RECORD_FLAG.parent / f"{name}.jsonl", "a")
                self.samples = 0
                print("live recording ->", name)
            return True
        if self.wav is not None:
            self.wav.close(); self.log.close(); self.wav = self.log = None
        return False

    def write(self, chunk):
        if self._on():
            self.wav.write(chunk)
            self.samples += len(chunk)

    def window(self, t, scores, accepted, label):
        if self.wav is not None and scores:
            top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
            self.log.write(json.dumps({"end_s": round(self.samples / self.sr, 3), "top": [[k, round(v, 3)] for k, v in top],
                                       "accepted": label if accepted else None}) + "\n")
            self.log.flush()


recorder = LiveRecorder(16000)


def audio_thread(use_mic):
    from kws import KeywordSpotter
    ks = KeywordSpotter()
    state["kws"] = {"project": ks.project.get("name"), "labels": ks.labels, "sr": ks.sr,
                    "threshold": KWS_THRESHOLD, "hop_ms": KWS_HOP_MS}
    stream, mic_name = open_mic(ks) if use_mic else (None, None)
    state["mic"] = mic_name or False
    bus.pub("state", **public_state())
    hop = int(ks.sr * KWS_HOP_MS / 1000)
    clock = {"t": 0.0, "spoken": None}

    def windows():
        ring = np.zeros(ks.window, np.int16)
        while True:
            try:
                job = wav_jobs.get(timeout=0 if stream else 0.5)
            except queue.Empty:
                job = None
            if job:
                clock["spoken"] = job.get("spoken")
                state["source"] = "recording"
                bus.pub("source", source="recording", name=job["name"], spoken=job.get("spoken"))
                start = time.perf_counter()
                for i, (_, w) in enumerate(ks.file_windows(job["path"])):
                    # real-time pacing so the page matches the audio the browser is playing
                    delay = start + i * KWS_HOP_MS / 1000 - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    clock["t"] += KWS_HOP_MS / 1000
                    yield clock["t"], w
                state["source"] = "mic" if stream else "idle"
                bus.pub("source", source=state["source"])
                if stream:  # drop audio buffered while the recording played
                    stream.drain()
                    ring[:] = 0
                continue
            if stream:
                state["source"] = "mic"
                chunk = stream.read()
                recorder.write(chunk)
                ring = np.concatenate([ring[hop:], chunk])
                clock["t"] += KWS_HOP_MS / 1000
                yield clock["t"], ring

    last_pub = [0.0]

    def on_window(t, label, score, ms, accepted):
        if state["source"] == "mic":
            recorder.window(t, ks.last_scores, accepted, label)
        now = time.perf_counter()
        if accepted or now - last_pub[0] > 0.2:  # at most ~5 meter updates/s per page
            last_pub[0] = now
            bus.pub("window", label=label, score=round(score, 3), ms=round(ms, 1), accepted=accepted)

    for words, info in ks.utterances(windows(), on_window=on_window):
        spoken, clock["spoken"] = clock["spoken"], None
        if state["busy"]:
            bus.pub("ignored", words=words, reason="still answering the previous question")
            continue
        bus.pub("utterance", words=words, info=info, spoken=spoken)
        state["busy"] = True  # claim now so a second utterance can't slip in before the worker starts
        turn_jobs.put({"words": words, "kws_info": info, "spoken": spoken})


# ---------------- HTTP ----------------
def samples():
    out = {}
    for name, d in SETS.items():
        m = d / "manifest.json"
        if m.exists():
            out[name] = [{"file": r["file"], "spoken": r["spoken"], "seconds": r.get("seconds")}
                         for r in json.loads(m.read_text())]
    return out


def public_state():
    return {"busy": state["busy"], "mic": state["mic"], "kws": state["kws"], "source": state["source"],
            "appliance": APPLIANCE, "keywords": keywords(), "rag": RAG_DB.exists(),
            "servers": llm.health(), "mem": mem_mb(), "answer_prompt": llm.ANSWER_VERSION}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self.send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self.send(200, public_state())
        if path == "/api/samples":
            return self.send(200, samples())
        if path == "/api/history":
            rows = LOG.read_text().splitlines()[-20:] if LOG.exists() else []
            return self.send(200, [json.loads(r) for r in rows if '"source": "web"' in r])
        if path.startswith("/audio/"):
            _, _, set_name, fname = path.split("/", 3)
            d = SETS.get(set_name)
            f = d / fname if d else None
            if not f or f.parent != d or f.suffix != ".wav" or not f.exists():
                return self.send(404, {"error": "not found"})
            return self.send(200, f.read_bytes(), "audio/wav")
        if path == "/events":
            return self.events()
        self.send(404, {"error": "not found"})

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = bus.sub()
        try:
            self.wfile.write(f"data: {json.dumps({'type': 'state', **public_state()})}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15)
                    self.wfile.write(f"data: {msg}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            bus.unsub(q)

    def do_POST(self):
        path = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad json"})
        if path != "/api/ask":
            return self.send(404, {"error": "not found"})
        if state["busy"] or state["source"] == "recording":
            return self.send(409, {"error": "busy: wait for the current answer"})
        mode = body.get("mode")
        if mode == "recording":
            d = SETS.get(body.get("set"))
            f = d / body.get("file", "") if d else None
            if not f or f.parent != d or not f.exists():
                return self.send(404, {"error": "unknown recording"})
            spoken = next((s["spoken"] for s in samples().get(body["set"], []) if s["file"] == f.name), None)
            wav_jobs.put({"path": str(f), "name": f"{body['set']}/{f.name}", "spoken": spoken})
            state["source"] = "recording"
            return self.send(202, {"queued": f.name})
        if mode == "words":
            vocab = set(keywords())
            words = [w for w in str(body.get("words", "")).lower().split() if w in vocab]
            if not words:
                return self.send(400, {"error": "none of those are keywords"})
            bus.pub("utterance", words=words, info={}, typed=True)
            state["busy"] = True
            turn_jobs.put({"words": words})
            return self.send(202, {"words": words})
        if mode == "question":
            q = str(body.get("question", "")).strip()[:300]
            if not q:
                return self.send(400, {"error": "empty question"})
            state["busy"] = True
            turn_jobs.put({"question": q})
            return self.send(202, {"question": q})
        self.send(400, {"error": "mode must be recording, words or question"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-mic", action="store_true")
    a = ap.parse_args()
    threading.Thread(target=turn_worker, daemon=True).start()
    threading.Thread(target=audio_thread, args=(not a.no_mic,), daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"web UI on http://{a.host}:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
