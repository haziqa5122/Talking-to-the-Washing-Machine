#!/usr/bin/env python3
"""Synthesize full spoken questions (not single keywords) for the end-to-end cascade test.
Uses held-out Piper speakers/settings and writes 16 kHz mono WAVs + manifest.json.

  tools/.venv/Scripts/python.exe -X utf8 tools/gen_sentences.py
"""
import io, json, random, sys, wave
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "board/app"))
from eval_rebuild import SPOKEN  # the same 30 questions as the text-only rebuild eval

CACHE = ROOT / "data/cache/piper"
OUT = ROOT / "data/sentences"
VOICES = [("en_US-libritts_r-medium", [7, 120, 451, 803]), ("en_GB-vctk-medium", [3, 58]),
          ("en_US-ryan-medium", [None]), ("en_GB-northern_english_male-medium", [None])]


def synth(voice, text, cfg):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=cfg)
    buf.seek(0)
    a, sr = sf.read(buf, dtype="float32")
    g = np.gcd(16000, sr)
    return resample_poly(a, 16000 // g, sr // g)


def main():
    """--telegraphic: speak only the keywords, one at a time with ~0.35 s pauses
    ("why ... water ... not ... drain"), to compare against fluent questions."""
    from piper import PiperVoice, SynthesisConfig
    from eval_rebuild import kws_words
    from config import keywords
    tele = "--telegraphic" in sys.argv
    out = OUT.with_name("sentences_tele") if tele else OUT
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    voices = {n: PiperVoice.load(str(CACHE / f"{n}.onnx")) for n, _ in VOICES}
    vocab = set(keywords(Path(ROOT / "board/keywords.txt")))
    manifest = []
    for i, text in enumerate(SPOKEN):
        name, spks = VOICES[i % len(VOICES)]
        spk = spks[i % len(spks)]
        cfg = SynthesisConfig(speaker_id=spk, length_scale=rng.uniform(0.95, 1.2))
        if tele:
            parts = []
            for w in kws_words(text, vocab):
                parts += [synth(voices[name], w, cfg), np.zeros(int(16000 * rng.uniform(0.3, 0.45)))]
            a = np.concatenate(parts)
        else:
            a = synth(voices[name], text, cfg)
        a = a / (np.abs(a).max() + 1e-9) * 0.5
        a = np.concatenate([np.zeros(8000), a, np.zeros(8000)])  # 0.5 s silence each side
        f = out / f"q{i:02d}.wav"
        sf.write(f, a, 16000, subtype="PCM_16")
        manifest.append({"file": f.name, "spoken": text, "voice": name, "speaker": spk,
                         "seconds": round(len(a) / 16000, 2), "telegraphic": tele})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} clips to {out}")


if __name__ == "__main__":
    main()
