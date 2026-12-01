#!/usr/bin/env bash
# Step 1: system packages for the washing machine cascade on the Arduino UNO Q (Debian 13, aarch64).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
# needrestart otherwise restarts services (incl. sshd / networking) after installs and
# can drop the SSH session or Wi-Fi mid-run. List only, never restart automatically.
export NEEDRESTART_MODE=l NEEDRESTART_SUSPEND=1
if [ -d /etc/needrestart ]; then
  echo "\$nrconf{restart} = 'l';" | sudo tee /etc/needrestart/conf.d/90-washer.conf >/dev/null
fi

sudo apt-get update
# The UNO Q image ships libasound2t64 from trixie-backports, so its -dev package must match.
sudo apt-get install -y --no-install-recommends -t trixie-backports libasound2-dev
sudo apt-get install -y --no-install-recommends \
  build-essential cmake pkg-config git ccache \
  python3-pip python3-venv python3-dev \
  sox libsox-fmt-all ffmpeg alsa-utils portaudio19-dev usbutils \
  poppler-utils sqlite3 \
  libcurl4-openssl-dev libopenblas-dev \
  nodejs npm \
  espeak-ng

# Edge Impulse Linux CLI (edge-impulse-linux, edge-impulse-linux-runner, ...)
sudo npm install -g edge-impulse-linux --unsafe-perm

mkdir -p ~/washer/{models,data,manual,src,logs}
echo "01-system done"
node --version; npm --version; cmake --version | head -1; gcc --version | head -1
command -v edge-impulse-linux edge-impulse-linux-runner
