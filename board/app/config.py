"""Shared settings for the "Talk to Your Washing Machine" cascade. Override any with WM_* env vars."""
import os
from pathlib import Path

APPLIANCE = os.environ.get("WM_APPLIANCE", "washing machine")
WM = Path(os.environ.get("WM_HOME", Path.home() / "washer"))

# Edge Impulse KWS
EIM_PATH = Path(os.environ.get("WM_EIM", WM / "models" / "kws.eim"))
KWS_THRESHOLD = float(os.environ.get("WM_KWS_THRESHOLD", 0.80))
KWS_HOP_MS = int(os.environ.get("WM_KWS_HOP_MS", 250))         # classify every 250 ms
UTTERANCE_SILENCE_S = float(os.environ.get("WM_SILENCE_S", 2.0))  # close utterance after 2 s (1.5 s split slow live speech)
REPEAT_GAP_S = float(os.environ.get("WM_REPEAT_GAP_S", 0.9))     # same word again within this = duplicate
NON_WORD_LABELS = {"noise", "unknown", "_noise", "_unknown"}
MIC_DEVICE = os.environ.get("WM_MIC")  # PyAudio device index or name substring; None = default

MIC_HIGHPASS_HZ = float(os.environ.get("WM_MIC_HIGHPASS_HZ", 100))  # 0 = off
# Live sessions are recorded (16 kHz WAV + per-window scores) while this file exists:
LIVE_RECORD_FLAG = WM / "logs" / "live" / "RECORD"

# llama-server endpoints (see setup/02-llama.sh)
LLM_URL = os.environ.get("WM_LLM_URL", "http://127.0.0.1:8080")
EMBED_URL = os.environ.get("WM_EMBED_URL", "http://127.0.0.1:8081")

# RAG
MANUAL_PDF = Path(os.environ.get("WM_MANUAL", WM / "manual" / "manual.pdf"))
RAG_DB = Path(os.environ.get("WM_RAG_DB", WM / "manual" / "manual.db"))
CHUNK_WORDS = int(os.environ.get("WM_CHUNK_WORDS", 100))
TOP_K = int(os.environ.get("WM_TOP_K", 2))
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

KEYWORDS_FILE = Path(os.environ.get("WM_KEYWORDS", WM / "src" / "keywords.txt"))
QUESTION_WORDS = {"how", "what", "why", "not"}


def keywords(path=None):
    p = Path(path) if path else KEYWORDS_FILE
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
