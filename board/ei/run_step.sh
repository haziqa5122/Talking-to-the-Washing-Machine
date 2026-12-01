#!/usr/bin/env bash
# Run one or more train_kws.py steps detached on the board, logging to ~/washer/logs/ei_run.out
#   setsid nohup bash ~/washer/src/ei/run_step.sh features train test >/dev/null 2>&1 &
. ~/washer/proxy.env
export PYTHONUNBUFFERED=1
cd ~/washer/src/ei
L=~/washer/logs
rm -f $L/ei_run.status
for s in "$@"; do
  echo "=== $(date -Is) step $s" >> $L/ei_run.out
  if ! ../../venv/bin/python train_kws.py "$s" >> $L/ei_run.out 2>&1; then
    echo "FAILED $s" > $L/ei_run.status; exit 1
  fi
done
echo "done $*" > $L/ei_run.status
