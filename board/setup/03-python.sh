#!/usr/bin/env bash
# Step 3: Python venv with the Edge Impulse Linux SDK, audio, RAG and TTS dataset tools.
set -euo pipefail
WM=~/washer
python3 -m venv "$WM/venv"
. "$WM/venv/bin/activate"
pip install --upgrade pip wheel
# opencv: the edge_impulse_linux SDK imports cv2 even for audio; PySocks: optional SOCKS proxy (tools/usb-tunnel.sh)
pip install edge_impulse_linux pyaudio numpy scipy soundfile requests piper-tts \
            "edgeimpulse-api==1.98.1" opencv-python-headless PySocks
python - <<'PY'
import importlib.metadata as m
for p in ["edge_impulse_linux", "edgeimpulse-api", "pyaudio", "numpy", "scipy", "soundfile", "piper-tts"]:
    print(p, m.version(p))
PY
echo "03-python done"
