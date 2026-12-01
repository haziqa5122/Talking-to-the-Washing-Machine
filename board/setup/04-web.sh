#!/usr/bin/env bash
# Text web UI as a systemd service: http://<board-ip>:8000 (needs 02-llama.sh services and the RAG index).
set -euo pipefail
WM=$HOME/washer
sudo tee /etc/systemd/system/washer-web.service >/dev/null <<UNIT
[Unit]
Description=Washing machine assistant web UI (KWS + Qwen + RAG)
After=network-online.target washer-llm.service washer-embed.service
Wants=washer-llm.service washer-embed.service

[Service]
User=$USER
WorkingDirectory=$WM/src/app
Environment=PYTHONUNBUFFERED=1
ExecStart=$WM/venv/bin/python web.py --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now washer-web
echo "web UI: http://$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<NF;i++) if($i=="src") print $(i+1)}'):8000"
