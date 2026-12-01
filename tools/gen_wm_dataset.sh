#!/usr/bin/env bash
# Generate the isolated-word KWS dataset on the PC (Git Bash or Linux), 7 parallel processes:
# 18 keywords x 400 clips, 1,200 unknown, 1,200 noise -> data/kws/<label>.<id>.wav (1 s, 16 kHz).
# Piper voices and the Edge Impulse keyword dataset (noise + yes/no as unknown) are downloaded
# to data/cache on first run. Then add in-context clips with tools/gen_context_all.sh.
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=tools/.venv/Scripts/python.exe; [ -x "$PY" ] || PY=tools/.venv/bin/python
OUT=data/kws
mkdir -p "$OUT" data/logs
seed=10
for group in "how what why" "not start stop" "clean water timer" "door drain spin" \
             "rinse wash cycle" "filter detergent smell" "unknown noise"; do
  seed=$((seed + 1))
  $PY -X utf8 board/dataset/gen_dataset.py --keywords board/keywords.txt --out "$OUT" \
      --cache data/cache --seed $seed --only $group > "data/logs/gen_${group// /_}.log" 2>&1 &
done
wait
echo "generation finished"
ls "$OUT"/*.wav | sed 's#.*/##' | cut -d. -f1 | sort | uniq -c
