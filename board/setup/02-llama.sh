#!/usr/bin/env bash
# Step 2: build llama.cpp (CPU, native ARM flags) and install two llama-server services:
#   washer-llm   :8080  Qwen3.5-2B Q4_0 (question rebuild + RAG answer)
#   washer-embed :8081  bge-small-en-v1.5 Q8_0 (embeddings for RAG)
set -euo pipefail
WM=~/washer
SRC=$WM/llama.cpp

if [ -x /usr/local/bin/llama-server ] && [ "${REBUILD:-0}" != 1 ]; then
  echo "llama-server already installed (REBUILD=1 to rebuild); only (re)writing the services"
else
  if [ ! -d "$SRC" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SRC"
  else
    git -C "$SRC" pull --ff-only
  fi
  cd "$SRC"
  git log -1 --format='llama.cpp commit %h (%cs)'
  # -j3: the 3.6 GiB board can run out of RAM compiling with all 4 cores.
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF         -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build build -j3 --target llama-server llama-cli llama-bench
  sudo install -m 755 build/bin/llama-server build/bin/llama-cli build/bin/llama-bench /usr/local/bin/
  find build/bin -name '*.so*' -exec sudo install -m 644 {} /usr/local/lib/ \; 2>/dev/null || true
  sudo ldconfig
fi

# --cache-ram 256: llama.cpp's host prompt cache defaults to 8 GiB and OOMs the 3.6 GiB board.
# -np 2: slot 0 keeps the rebuild prompt cached, slot 1 the answers (see app/llm.py).
sudo tee /etc/systemd/system/washer-llm.service >/dev/null <<EOF
[Unit]
Description=Washing machine SLM (Qwen3.5-2B, llama-server)
After=network.target

[Service]
User=$USER
ExecStart=/usr/local/bin/llama-server -m $WM/models/Qwen3.5-2B-Q4_0.gguf \\
  --host 127.0.0.1 --port 8080 -t 4 -c 4096 -np 2 --jinja --reasoning-budget 0 --cache-ram 256 \\
  --no-webui
Restart=on-failure
Nice=5

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/washer-embed.service >/dev/null <<EOF
[Unit]
Description=Washing machine embeddings (bge-small, llama-server)
After=network.target

[Service]
User=$USER
ExecStart=/usr/local/bin/llama-server -m $WM/models/bge-small-en-v1.5-q8_0.gguf \\
  --host 127.0.0.1 --port 8081 -t 2 -c 512 -b 512 -ub 512 --embedding --pooling cls \\
  --no-webui
Restart=on-failure
Nice=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now washer-llm washer-embed
echo "02-llama done"
