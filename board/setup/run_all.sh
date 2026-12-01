#!/usr/bin/env bash
# Run the whole board setup detached from SSH, so a Wi-Fi drop can't kill it.
#   start:   setsid nohup bash ~/washer/src/setup/run_all.sh >/dev/null 2>&1 &
#   watch:   tail -f ~/washer/logs/setup.log ; cat ~/washer/logs/setup.status
# Each step writes a .done marker, so rerunning skips finished steps.
set -uo pipefail
WM=~/washer; S=$WM/src/setup; L=$WM/logs
mkdir -p "$L"
exec >>"$L/setup.log" 2>&1
status() { echo "$(date -Is) $*" | tee -a "$L/setup.status"; }

step() {  # name script
  local name=$1 script=$2
  if [ -f "$L/$name.done" ]; then status "skip $name"; return 0; fi
  status "start $name"
  if bash "$script"; then touch "$L/$name.done"; status "done $name"
  else status "FAILED $name"; exit 1; fi
}

status "run_all begin"
step 01-system "$S/01-system.sh"
step 00-models "$S/00-models.sh"
step 03-python "$S/03-python.sh"
step 02-llama  "$S/02-llama.sh"
step 04-web    "$S/04-web.sh"
status "run_all complete"
