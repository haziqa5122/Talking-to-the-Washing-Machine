#!/usr/bin/env python3
"""In-context keyword clips: synthesize fluent washing-machine questions with Piper, locate every
word with faster-whisper word timestamps, and cut 1 s windows:
  - centred on a keyword (any inflection: draining -> drain)  -> labelled with that keyword
  - centred on a non-keyword word with no keyword nearby       -> 'unknown'
so the KWS model learns keywords the way they sound inside real sentences.

Held out: the voices/speakers used by tools/gen_sentences.py (the 30-question cascade test) and
those 30 exact sentences are never used here.

  tools/.venv/Scripts/python.exe -X utf8 tools/gen_context.py --seed 1 --prefix a --per-kw 70 --unknown 400
"""
import argparse, io, json, random, re, sys, wave
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "board/app"))
sys.path.insert(0, str(ROOT / "board/dataset"))
from eval_rebuild import SPOKEN  # noqa: E402  (held-out test sentences)
import gen_dataset as gd  # noqa: E402  (noise mixing helpers + EI noise clips)

SR, N = 16000, 16000
CACHE = ROOT / "data/cache"
OUT = ROOT / "data/kws_ctx"
KEYWORDS = [l.strip() for l in open(ROOT / "board/keywords.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
FORMS = {"draining": "drain", "drained": "drain", "drains": "drain", "spinning": "spin", "spins": "spin",
         "spun": "spin", "rinsing": "rinse", "rinses": "rinse", "rinsed": "rinse", "washes": "wash",
         "washed": "wash", "cycles": "cycle", "filters": "filter", "smells": "smell", "smelly": "smell",
         "smelling": "smell", "starts": "start", "started": "start", "starting": "start", "stops": "stop",
         "stopped": "stop", "stopping": "stop", "cleaning": "clean", "cleaned": "clean", "cleans": "clean",
         "doors": "door", "timers": "timer"}
FORMS.update({k: k for k in KEYWORDS})

# training voices only: the cascade-test voices (ryan, northern_english_male) and test speakers are excluded
VOICES = [("en_US-libritts_r-medium", 6, {7, 120, 451, 803}), ("en_GB-vctk-medium", 3, {3, 58}),
          ("en_US-l2arctic-medium", 2, set()), ("en_US-arctic-medium", 1, set()),
          ("en_US-lessac-medium", 1, set()), ("en_US-amy-medium", 1, set()), ("en_US-joe-medium", 1, set()),
          ("en_US-kristin-medium", 1, set()), ("en_US-hfc_female-medium", 1, set()),
          ("en_US-hfc_male-medium", 1, set()), ("en_GB-alan-medium", 1, set()),
          ("en_GB-jenny_dioco-medium", 1, set())]

PART = ["door", "filter", "drum", "drawer", "door seal", "pump", "hose", "lid", "display", "button"]
STAGE = ["wash", "rinse", "spin", "drain", "cycle", "wash cycle", "rinse cycle", "spin cycle"]
CONS = ["detergent", "water", "softener", "powder", "liquid detergent", "bleach"]
FABRIC = ["wool", "cotton", "delicate", "towels", "jeans", "bedding"]
TEMPLATES = [
    "How do I clean the {part}?", "How often should I clean the {part}?", "How do I clean the {part} after the {stage}?",
    "Why does the {stage} not start?", "Why is the water not draining?", "Why does the machine not drain?",
    "Why is the {stage} not working?", "Why does it not spin?", "Why is the door not opening?",
    "Why won't the door open after the {stage}?", "What does the {stage} do?", "What is the {stage} for?",
    "How much {cons} should I use?", "How much {cons} do I need for {fabric}?", "Where do I put the {cons}?",
    "Why does my laundry smell?", "Why is there a smell from the {part}?", "Why does it smell after the {stage}?",
    "How do I set the timer?", "How do I set the timer for the {stage}?", "Can I use the timer with {fabric}?",
    "How do I stop the {stage}?", "How do I start the {stage}?", "How do I start a {stage} only?",
    "Why did the spin stop?", "Why does the machine stop during the {stage}?", "What happens if I stop the {stage}?",
    "What water temperature should I use for {fabric}?", "Why is there water in the drum after the {stage}?",
    "What if the detergent does not dissolve?", "Why is the detergent not rinsing out?",
    "How do I clean the detergent drawer?", "Why are my clothes not clean after the wash?",
    "How do I drain the water from the filter?", "Can I start the wash with the timer?",
    "Why does the timer not stop?", "How long does the {stage} take?", "How long is the rinse and spin?",
    "Why is the water not hot?", "What cycle should I use for {fabric}?", "Why does the {part} smell?",
    "Should I add {cons} before the water?", "Why does the spin not stop?", "How do I start the drain and spin?",
    "Why is the filter not clean?", "What does the timer do during the {stage}?", "Why did the {stage} stop early?",
    "Is it safe to open the door during the {stage}?", "Why does the water not drain from the filter?",
    "How do I rinse without detergent?", "Why does the drum not spin with {fabric}?",
    "What is the quick wash cycle?", "Why does the cycle not finish?", "How do I clean the filter and the door seal?",
    # extra coverage for the rarer keywords (smell, start, detergent, filter, door, what)
    "Why does the detergent drawer smell?", "What causes the smell in the drum?", "How do I get rid of the smell?",
    "Why won't it start?", "What do I do if it does not start?", "How do I start it again after a stop?",
    "Which detergent is best for {fabric}?", "Why is there detergent left on my clothes?", "What detergent should I use?",
    "Where is the filter?", "What happens if I don't clean the filter?", "Why is the filter full of water?",
    "Why does the door not lock?", "What does the door light mean?", "How do I open the door after a stop?",
    "What does this error mean?", "What is the eco mode?", "What timer setting do I need?",
]
PREFIX = ["", "", "", "", "Hey, ", "Um, ", "Excuse me, ", "Okay, ", "So, "]
SUFFIX = ["", "", "", "", " Please tell me.", " Thanks.", " I need help."]


def sentence(rng):
    t = rng.choice(TEMPLATES).format(part=rng.choice(PART), stage=rng.choice(STAGE),
                                     cons=rng.choice(CONS), fabric=rng.choice(FABRIC))
    return rng.choice(PREFIX) + (t[0].lower() + t[1:] if rng.random() < 0.3 else t) + rng.choice(SUFFIX)


def synth(voice, text, spk, rng):
    from piper import SynthesisConfig
    cfg = SynthesisConfig(speaker_id=spk, length_scale=rng.uniform(0.8, 1.25),
                          noise_scale=rng.uniform(0.4, 0.9), noise_w_scale=rng.uniform(0.5, 1.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=cfg)
    buf.seek(0)
    a, sr = sf.read(buf, dtype="float32")
    g = np.gcd(SR, sr)
    return resample_poly(a, SR // g, sr // g).astype(np.float32)


def window(audio, center_s, rng, jitter=0.12):
    pad = np.zeros(N, np.float32)
    a = np.concatenate([pad, audio, pad])
    c = int((center_s + rng.uniform(-jitter, jitter)) * SR) + N
    return a[c - N // 2: c + N // 2].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prefix", default="a")
    ap.add_argument("--per-kw", type=int, default=70)
    ap.add_argument("--unknown", type=int, default=400)
    ap.add_argument("--max-sentences", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()

    from piper import PiperVoice
    from faster_whisper import WhisperModel
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    held_out = {s.lower() for s in SPOKEN}
    voices = []
    for name, w, excl in VOICES:
        cfg = json.loads((CACHE / "piper" / f"{name}.onnx.json").read_text(encoding="utf-8"))
        spk = [s for s in range(int(cfg.get("num_speakers", 1))) if s not in excl]
        voices.append((PiperVoice.load(str(CACHE / "piper" / f"{name}.onnx")), spk, w))
    weights = np.array([w for *_, w in voices], float); weights /= weights.sum()
    noise = gd.load_ei_clips(CACHE)["noise"]
    model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=a.threads)

    # resume: start from the clips this worker (prefix) already wrote
    counts = {k: len(list(OUT.glob(f"{k}.ctx{a.prefix}*.wav"))) for k in KEYWORDS + ["unknown"]}
    meta, n_sent, misaligned = [], 0, 0

    def done():
        return all(counts[k] >= a.per_kw for k in KEYWORDS) and counts["unknown"] >= a.unknown

    def pick_sentence():
        """Draw 25 candidates and prefer the one covering the keywords furthest behind target."""
        best, best_score = None, -1.0
        for _ in range(25):
            s = sentence(rng)
            if s.lower() in held_out:
                continue
            ks = {FORMS[w] for w in re.findall(r"[a-z]+", s.lower()) if w in FORMS}
            score = sum(max(0, a.per_kw - counts[k]) / a.per_kw for k in ks) + rng.random() * 0.2
            if score > best_score:
                best, best_score = s, score
        return best

    while not done() and n_sent < a.max_sentences:
        text = pick_sentence()
        if text is None:
            continue
        n_sent += 1
        v, spks, _ = voices[nrng.choice(len(voices), p=weights)]
        spk = rng.choice(spks) if len(spks) > 1 else None
        audio = synth(v, text, spk, rng)
        segs, _ = model.transcribe(audio, language="en", word_timestamps=True, beam_size=1,
                                   condition_on_previous_text=False, initial_prompt=text)
        words = [(re.sub(r"[^a-z']", "", w.word.lower()), w.start, w.end) for s in segs for w in (s.words or [])]
        said = set(re.findall(r"[a-z']+", text.lower()))
        if not words or sum(w in said for w, _, _ in words) < 0.8 * len(words):
            misaligned += 1  # Whisper heard something else: timestamps can't be trusted
            continue
        kw_centers = [((s + e) / 2, FORMS[w]) for w, s, e in words if w in FORMS]
        for w, s, e in words:
            c = (s + e) / 2
            if w in FORMS:
                lab = FORMS[w]
                if counts[lab] >= a.per_kw or e - s > 0.95:
                    continue
            else:
                lab = "unknown"
                if counts[lab] >= a.unknown or any(abs(c - kc) < 0.35 for kc, _ in kw_centers) or len(w) < 2:
                    continue
            x = window(audio, c, rng)
            if rng.random() < 0.6:
                x = gd.mix(x, noise[rng.randrange(len(noise))], rng.uniform(5, 30))
            x = gd.norm(x, nrng)
            name = f"{lab}.ctx{a.prefix}{counts[lab]:05d}"
            sf.write(OUT / f"{name}.wav", np.clip(x, -1, 1), SR, subtype="PCM_16")
            meta.append({"file": f"{name}.wav", "label": lab, "word": w, "sentence": text})
            counts[lab] += 1
        if n_sent % 100 == 0:
            low = sorted(KEYWORDS, key=counts.get)[:4]
            print(f"{n_sent} sentences | misaligned {misaligned} | lowest {[(k, counts[k]) for k in low]} "
                  f"| unknown {counts['unknown']}", flush=True)

    (OUT / f"manifest_{a.prefix}.json").write_text(json.dumps(meta))
    print(f"done: {n_sent} sentences, {misaligned} misaligned, clips {counts}", flush=True)


if __name__ == "__main__":
    main()
