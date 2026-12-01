#!/usr/bin/env python3
"""Generate a synthetic keyword-spotting dataset for Edge Impulse with Piper TTS.

Output: 1 s, 16 kHz, mono, 16-bit WAVs named  <label>.<id>.wav  in --out,
which is the naming the Edge Impulse uploader uses to infer labels.

Classes: the 18 keywords from keywords.txt, plus
  unknown  (TTS of non-keyword words + Edge Impulse's public 'unknown' clips)
  noise    (Edge Impulse's public 'noise' clips + synthetic hum/motor noise)

Augmentation: many speakers, speaking rate, Piper noise params, random placement
in the 1 s window, gain, and background noise mixed at a random SNR.
"""
import argparse, io, json, random, sys, time, urllib.error, urllib.request, wave, zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
N = SR  # 1 s window
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
VOICES = [  # (path under HF, weight). Multi-speaker voices get more weight.
    ("en/en_US/libritts_r/medium/en_US-libritts_r-medium", 6),
    ("en/en_GB/vctk/medium/en_GB-vctk-medium", 3),
    ("en/en_US/l2arctic/medium/en_US-l2arctic-medium", 2),
    ("en/en_US/arctic/medium/en_US-arctic-medium", 1),
    ("en/en_US/lessac/medium/en_US-lessac-medium", 1),
    ("en/en_US/amy/medium/en_US-amy-medium", 1),
    ("en/en_US/ryan/medium/en_US-ryan-medium", 1),
    ("en/en_US/joe/medium/en_US-joe-medium", 1),
    ("en/en_US/kristin/medium/en_US-kristin-medium", 1),
    ("en/en_US/hfc_female/medium/en_US-hfc_female-medium", 1),
    ("en/en_US/hfc_male/medium/en_US-hfc_male-medium", 1),
    ("en/en_GB/alan/medium/en_GB-alan-medium", 1),
    ("en/en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium", 1),
    ("en/en_GB/northern_english_male/medium/en_GB-northern_english_male-medium", 1),
]
EI_KEYWORDS_ZIP = "https://cdn.edgeimpulse.com/datasets/keywords2.zip"

# Non-keyword words for 'unknown'. Near-misses are deliberate (they teach the model what NOT
# to fire on); exact homophones of keywords (knot, rinse/rins, sent...) and words that
# contain a keyword (recycle, bicycle, washer...) are excluded.
UNKNOWN_WORDS = """now know nod cow wow star part top shop lean cream green time tiger waiter
quarter more floor four poor train rain brain plane since prince wince pin skin spoon watch
wish was squash circle sickle fill fold fitter smile small spell shell detour determine
dryer laundry clothes towel sock shirt load soap powder softener temperature hot cold dry
bubble foam leak button display program error power plug minute hour machine lid open close
heavy light quick eco delicate wool cotton hello okay yes please thanks bake dough bread
the is my a and it does when where which should can do too much many set add put turn
keep use again still after before wait done ready
""".split()


def log(*a):
    print(*a, flush=True)


def fetch(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    import requests  # honours HTTPS_PROXY / ALL_PROXY (incl. socks5h via PySocks)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 31):  # network can drop: retry and resume
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            hdr = {"User-Agent": "washer-dataset/1.0", **({"Range": f"bytes={have}-"} if have else {})}
            with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.rename(dest)
            return dest
        except FileNotFoundError:
            raise
        except Exception as e:
            log(f"download {dest.name} failed ({e}); retry {attempt}")
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {url}")


def load_voices(cache: Path):
    from piper import PiperVoice
    voices = []
    for rel, w in VOICES:
        name = rel.rsplit("/", 1)[1]
        try:
            onnx = fetch(HF + rel + ".onnx", cache / f"{name}.onnx")
            fetch(HF + rel + ".onnx.json", cache / f"{name}.onnx.json")
            v = PiperVoice.load(str(onnx))
            n_spk = int(json.loads((cache / f"{name}.onnx.json").read_text(encoding="utf-8")).get("num_speakers", 1))
            voices.append((name, v, n_spk, w))
            log(f"voice {name}: {n_spk} speaker(s)")
        except Exception as e:  # a missing voice just reduces variety
            log(f"voice {name}: skipped ({e})")
    if not voices:
        sys.exit("no Piper voices available")
    return voices


def synth(voice, text, speaker, length, noise, noise_w):
    """Return float32 mono audio at 16 kHz."""
    from piper import SynthesisConfig
    cfg = SynthesisConfig(speaker_id=speaker if speaker is not None else None,
                          length_scale=length, noise_scale=noise, noise_w_scale=noise_w)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=cfg)
    buf.seek(0)
    audio, sr = sf.read(buf, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = np.gcd(SR, sr)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def trim(audio, thresh_db=-40.0, pad=0.03):
    if not len(audio):
        return audio
    frame = 160
    n = len(audio) // frame
    if n == 0:
        return audio
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    idx = np.where(db > thresh_db)[0]
    if not len(idx):
        return audio[:0]
    p = int(pad * SR)
    return audio[max(0, idx[0] * frame - p): min(len(audio), (idx[-1] + 1) * frame + p)]


def place(audio, rng):
    """Put the utterance at a random offset inside a 1 s window."""
    out = np.zeros(N, np.float32)
    if len(audio) > N:
        return None
    off = rng.integers(0, N - len(audio) + 1)
    out[off: off + len(audio)] = audio
    return out


def synthetic_noise(rng):
    t = np.arange(N) / SR
    kind = rng.choice(["white", "pink", "brown", "hum", "motor"])
    if kind == "white":
        x = rng.standard_normal(N)
    elif kind == "pink":
        f = np.fft.rfftfreq(N, 1 / SR); f[0] = 1
        x = np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) / np.sqrt(f), N)
    elif kind == "brown":
        x = np.cumsum(rng.standard_normal(N)); x -= x.mean()
    elif kind == "hum":
        base = rng.choice([50, 60])
        x = sum(np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
        x += 0.1 * rng.standard_normal(N)
    else:  # kneading motor: low whine with slow wobble + mechanical clicks
        f0 = rng.uniform(90, 220)
        x = np.sin(2 * np.pi * f0 * t + 3 * np.sin(2 * np.pi * rng.uniform(0.5, 3) * t))
        x += 0.3 * np.sin(2 * np.pi * 2 * f0 * t) + 0.2 * rng.standard_normal(N)
        clicks = rng.integers(0, N, size=rng.integers(2, 12))
        x[clicks] += rng.uniform(2, 6, size=len(clicks))
    x = x.astype(np.float32)
    return x / (np.abs(x).max() + 1e-9)


def mix(sig, noise, snr_db):
    ps = (sig ** 2).mean() + 1e-12
    pn = (noise ** 2).mean() + 1e-12
    return sig + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


def norm(x, rng):
    peak = np.abs(x).max() + 1e-9
    return (x / peak * 10 ** (rng.uniform(-14, -1) / 20)).astype(np.float32)


def write(out: Path, label, idx, x):
    sf.write(out / f"{label}.{idx:05d}.wav", np.clip(x, -1, 1), SR, subtype="PCM_16")


def load_ei_clips(cache: Path):
    """Edge Impulse's public KWS dataset (Google Speech Commands based).
    noise/  -> our 'noise'.
    yes/ + no/ -> our 'unknown' (real human speech, guaranteed not to be one of our keywords).
    Its own unknown/ folder is NOT used: it mixes other Speech Commands words, which include
    "stop" (one of our keywords), and the file names don't say which word each clip is."""
    z = fetch(EI_KEYWORDS_ZIP, cache / "keywords2.zip")
    clips = {"noise": [], "unknown": []}
    src_map = {"noise": "noise", "yes": "unknown", "no": "unknown"}
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            parts = Path(name).parts
            if not parts or parts[0] == "__MACOSX" or Path(name).name.startswith("._"):
                continue
            lab = src_map.get(parts[0])
            if lab and name.lower().endswith(".wav"):
                a, sr = sf.read(io.BytesIO(zf.read(name)), dtype="float32")
                if a.ndim > 1:
                    a = a.mean(axis=1)
                if sr != SR:
                    g = np.gcd(SR, sr); a = resample_poly(a, SR // g, sr // g).astype(np.float32)
                a = np.pad(a, (0, max(0, N - len(a))))[:N]
                clips[lab].append(a)
    log(f"EI clips: noise={len(clips['noise'])} unknown={len(clips['unknown'])}")
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keywords", default=str(Path(__file__).resolve().parent.parent / "keywords.txt"))
    ap.add_argument("--out", default=str(Path.home() / "washer/data/kws"))
    ap.add_argument("--cache", default=str(Path.home() / "washer/data/cache"))
    ap.add_argument("--per-keyword", type=int, default=400)
    ap.add_argument("--unknown", type=int, default=1200)
    ap.add_argument("--noise", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="generate only these labels")
    a = ap.parse_args()

    kws = [l.strip() for l in open(a.keywords, encoding="utf-8") if l.strip() and not l.startswith("#")]
    assert len(kws) == 18, f"expected 18 keywords, got {len(kws)}"
    out, cache = Path(a.out), Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)

    ei = load_ei_clips(cache)
    voices = load_voices(cache / "piper")
    weights = np.array([w for *_, w in voices], float); weights /= weights.sum()

    def background():
        if ei["noise"] and rng.random() < 0.6:
            return ei["noise"][rng.integers(len(ei["noise"]))]
        return synthetic_noise(rng)

    def tts_sample(word):
        for _ in range(6):
            name, v, n_spk, _ = voices[rng.choice(len(voices), p=weights)]
            spk = int(rng.integers(n_spk)) if n_spk > 1 else None
            text = random.choice([word, word.capitalize() + ".", word.capitalize() + "?", word + "!"])
            audio = trim(synth(v, text, spk, rng.uniform(0.75, 1.35), rng.uniform(0.4, 0.9), rng.uniform(0.5, 1.0)))
            if len(audio) < 0.12 * SR:
                continue
            if len(audio) > N:  # too slow: speed it up by resampling
                audio = resample_poly(audio, N - 400, len(audio)).astype(np.float32)
            x = place(audio, rng)
            if x is None:
                continue
            x = mix(x, background(), rng.uniform(5, 30)) if rng.random() < 0.7 else x + 1e-3 * rng.standard_normal(N).astype(np.float32)
            return norm(x, rng)
        return None

    labels = kws + ["unknown", "noise"]
    if a.only:
        labels = [l for l in labels if l in a.only]
    for lab in labels:
        made = len(list(out.glob(f"{lab}.*.wav")))
        target = a.per_keyword if lab in kws else (a.unknown if lab == "unknown" else a.noise)
        i = made
        while i < target:
            if lab in kws:
                x = tts_sample(lab)
            elif lab == "unknown":
                if ei["unknown"] and rng.random() < 0.4:
                    x = ei["unknown"][rng.integers(len(ei["unknown"]))].copy()
                    x = norm(mix(x, background(), rng.uniform(10, 30)), rng)
                else:
                    x = tts_sample(random.choice(UNKNOWN_WORDS))
            else:
                x = background() if rng.random() < 0.7 else mix(background(), synthetic_noise(rng), rng.uniform(0, 10))
                x = norm(x, rng) * (0.05 if rng.random() < 0.15 else 1.0)  # some near-silence
            if x is None:
                continue
            write(out, lab, i, x)
            i += 1
            if i % 100 == 0:
                log(f"{lab}: {i}/{target}")
        log(f"{lab}: done ({target})")
    log("dataset complete:", out)


if __name__ == "__main__":
    main()
