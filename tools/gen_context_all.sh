#!/usr/bin/env bash
# Generate in-context KWS clips on the PC with 4 parallel workers (~250/keyword, ~1200 unknown).
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
mkdir -p data/kws_ctx data/logs  # workers resume from existing clips (per prefix)
i=0
for p in a b c d; do
  i=$((i + 1))
  tools/.venv/Scripts/python.exe -X utf8 tools/gen_context.py --seed $((100 + i)) --prefix $p \
      --per-kw 63 --unknown 300 --max-sentences 3000 --threads 2 > data/logs/ctx_$p.log 2>&1 &
done
wait
echo "context generation finished"
ls data/kws_ctx/*.wav | sed 's#.*/##' | cut -d. -f1 | sort | uniq -c
