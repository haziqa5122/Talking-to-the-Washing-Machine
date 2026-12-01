#!/usr/bin/env bash
# Download the GGUF models. Resumes partial files and retries, so Wi-Fi drops don't matter.
set -euo pipefail
M=~/washer/models
mkdir -p "$M"
get() {  # url dest expected_size_bytes
  local url=$1 dest=$2 size=$3
  for attempt in $(seq 1 30); do
    if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" -eq "$size" ]; then
      echo "ok   $(basename "$dest")"; return 0
    fi
    echo "try $attempt: $(basename "$dest") ($(stat -c %s "$dest" 2>/dev/null || echo 0)/$size)"
    curl -fL -C - --retry 5 --retry-delay 10 --connect-timeout 20 -sS -o "$dest" "$url" || sleep 30
  done
  echo "FAILED $(basename "$dest")"; return 1
}
size() { curl -fsIL "$1" | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}' | tr -d '\r'; }

Q=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf
E=https://huggingface.co/ggml-org/bge-small-en-v1.5-Q8_0-GGUF/resolve/main/bge-small-en-v1.5-q8_0.gguf
get "$Q" "$M/Qwen3.5-2B-Q4_0.gguf" "$(size "$Q")"
get "$E" "$M/bge-small-en-v1.5-q8_0.gguf" "$(size "$E")"
ls -la "$M"
echo "00-models done"
