"""Continuous keyword spotting with the Edge Impulse .eim and the Python SDK's ImpulseRunner.

A 1 s window slides over the mic stream and is classified every 250 ms. Keywords above the
threshold are kept, repeats from overlapping windows are dropped, and the utterance closes
after ~1.5 s with no keyword. Yields (words, info) per utterance.
"""
import collections, math, time
import numpy as np

from config import (EIM_PATH, KWS_THRESHOLD, KWS_HOP_MS, UTTERANCE_SILENCE_S,
                    REPEAT_GAP_S, NON_WORD_LABELS, MIC_DEVICE)


class KeywordSpotter:
    def __init__(self, eim=EIM_PATH):
        from edge_impulse_linux.runner import ImpulseRunner
        self.runner = ImpulseRunner(str(eim))
        info = self.runner.init()
        p = info["model_parameters"]
        self.sr = int(p["frequency"])
        self.window = int(p["input_features_count"])  # samples in the impulse window (1 s)
        self.labels = p["labels"]
        self.project = info.get("project", {})

    def close(self):
        self.runner.stop()

    def classify(self, samples: np.ndarray):
        t = time.perf_counter()
        res = self.runner.classify(samples.astype(np.int16).tolist())
        cls = res["result"]["classification"]
        self.last_scores = cls  # full score vector of the latest window (live logging)
        label = max(cls, key=cls.get)
        return label, float(cls[label]), (time.perf_counter() - t) * 1000, res.get("timing", {})

    # ---- segmentation logic, separate from audio so it can be tested on files ----
    def utterances(self, windows, on_window=None):
        """windows: iterable of (t_seconds, samples). Yields (words, info).
        on_window(t, label, score, ms, accepted) is called for every classified window (live UI)."""
        words, last_word, last_word_t, last_kw_t = [], None, -1e9, None
        cls_ms = []
        for t, samples in windows:
            label, score, ms, _ = self.classify(samples)
            cls_ms.append(ms)
            is_kw = label not in NON_WORD_LABELS and score >= KWS_THRESHOLD
            accepted = is_kw and not (label == last_word and t - last_word_t < REPEAT_GAP_S)
            if on_window:
                on_window(t, label, score, ms, accepted)
            if is_kw:
                if accepted:
                    words.append(label)
                    if last_kw_t is None:
                        first_t = t
                last_word, last_word_t, last_kw_t = label, t, t
            elif words and last_kw_t is not None and t - last_kw_t >= UTTERANCE_SILENCE_S:
                yield words, {"kws_ms_avg": round(sum(cls_ms) / len(cls_ms), 1),
                              "kws_ms_max": round(max(cls_ms), 1),
                              "spoken_s": round(last_kw_t - first_t + 1.0, 2),
                              "closed_at": t}
                words, last_word, last_kw_t, cls_ms = [], None, None, []

    def mic_windows(self):
        import pyaudio
        pa = pyaudio.PyAudio()
        dev = _find_device(pa, MIC_DEVICE)
        hop = int(self.sr * KWS_HOP_MS / 1000)
        mic = MicStream(pa, dev, self.sr, hop)
        ring = collections.deque(np.zeros(self.window, np.int16), maxlen=self.window)
        t0 = time.perf_counter()
        try:
            while True:
                ring.extend(mic.read())
                yield time.perf_counter() - t0, np.fromiter(ring, np.int16, self.window)
        finally:
            mic.close(); pa.terminate()

    def file_windows(self, wav_path):
        import soundfile as sf
        a, sr = sf.read(wav_path, dtype="int16")
        assert sr == self.sr, f"{wav_path}: need {self.sr} Hz"
        if a.ndim > 1:
            a = a[:, 0]
        hop = int(self.sr * KWS_HOP_MS / 1000)
        a = np.concatenate([np.zeros(self.window, np.int16), a, np.zeros(int(self.sr * 2.5), np.int16)])
        for end in range(self.window, len(a) + 1, hop):
            yield (end - self.window) / self.sr, a[end - self.window:end]


class MicStream:
    """A mono int16 input that always delivers `hop` samples at `sr` (16 kHz) per read().
    Many USB microphones only support 44.1/48 kHz, so if the device rejects `sr` it is opened at
    48 kHz (or its native rate) and each chunk is resampled with a polyphase filter."""

    def __init__(self, pa, dev, sr, hop):
        import pyaudio
        native = int(pa.get_device_info_by_index(dev)["defaultSampleRate"]) if dev is not None else 44100
        err = None
        for rate in dict.fromkeys((sr, 48000, native, 44100)):
            try:
                self.native_hop = int(round(hop * rate / sr))
                self.stream = pa.open(format=pyaudio.paInt16, channels=1, rate=rate, input=True,
                                      input_device_index=dev, frames_per_buffer=self.native_hop)
                self.rate = rate
                break
            except Exception as e:  # PortAudio: "Invalid sample rate"
                err = e
        else:
            raise err
        g = math.gcd(sr, self.rate)
        self.up, self.down, self.sr, self.hop = sr // g, self.rate // g, sr, hop
        # High-pass at MIC_HIGHPASS_HZ: cheap USB mics behind a hub pick up mains hum and rumble
        # below 100 Hz that the (clean, synthetic) training data never had.
        from scipy.signal import butter, sosfilt_zi
        from config import MIC_HIGHPASS_HZ
        self.sos = butter(2, MIC_HIGHPASS_HZ, "highpass", fs=sr, output="sos") if MIC_HIGHPASS_HZ else None
        self.zi = sosfilt_zi(self.sos) * 0 if self.sos is not None else None

    def read(self):
        x = np.frombuffer(self.stream.read(self.native_hop, exception_on_overflow=False), np.int16)
        y = x.astype(np.float32)
        if self.rate != self.sr:
            from scipy.signal import resample_poly
            y = resample_poly(y, self.up, self.down, padtype="line")
            y = np.pad(y, (0, max(0, self.hop - len(y))))[:self.hop]
        if self.sos is not None:
            from scipy.signal import sosfilt
            y, self.zi = sosfilt(self.sos, y, zi=self.zi)
        return np.clip(np.round(y), -32768, 32767).astype(np.int16)

    def drain(self):
        """Drop audio buffered while we weren't reading (e.g. during a test recording)."""
        n = self.stream.get_read_available()
        if n:
            self.stream.read(n, exception_on_overflow=False)

    def close(self):
        self.stream.stop_stream(); self.stream.close()


def _find_device(pa, want):
    if want is None:
        return None
    if str(want).isdigit():
        return int(want)
    for i in range(pa.get_device_count()):
        d = pa.get_device_info_by_index(i)
        if d["maxInputChannels"] > 0 and str(want).lower() in d["name"].lower():
            return i
    raise SystemExit(f"no input device matching {want!r}")


def list_devices():
    import pyaudio
    pa = pyaudio.PyAudio()
    for i in range(pa.get_device_count()):
        d = pa.get_device_info_by_index(i)
        if d["maxInputChannels"] > 0:
            print(i, d["name"], int(d["defaultSampleRate"]))
    pa.terminate()
