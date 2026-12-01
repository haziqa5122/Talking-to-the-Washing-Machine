#!/usr/bin/env bash
# After the in-context clips (data/kws_ctx) are copied to ~/washer/data/kws_ctx:
#   upload -> retrain impulse 2 (MFE + MobileNetV2) -> model testing -> new .eim -> on-device
#   benchmark -> fluent vs keyword-style cascade test.  Previous results are kept as *_isolated.
#   setsid nohup bash ~/washer/src/ei/ctx_retrain.sh >/dev/null 2>&1 &
. ~/washer/proxy.env
export PYTHONUNBUFFERED=1
L=~/washer/logs; D=~/washer/data; M=~/washer/models
P=~/washer/venv/bin/python
OUT=$L/ctx_retrain.out
: > $OUT; rm -f $L/ctx_retrain.status
step() { echo "=== $(date -Is) $*" >> $OUT; }
fail() { echo "FAILED $1" > $L/ctx_retrain.status; exit 1; }

step "assemble kws_final + upload context clips"
cp -l $D/kws_ctx/*.wav $D/kws_final/ 2>/dev/null
ls $D/kws_final/*.wav | wc -l >> $OUT
cd ~/washer/src/dataset
WM_KWS_DIR=$D/kws_final $P ei_reconcile.py plan >> $OUT 2>&1 || fail plan
WM_KWS_DIR=$D/kws_final $P ei_reconcile.py upload >> $OUT 2>&1 || fail upload
sleep 20
WM_KWS_DIR=$D/kws_final $P ei_reconcile.py plan >> $OUT 2>&1 || fail verify

step "back up isolated-word results"
for f in ei_tl_keras_metadata.json ei_test_impulse2.json eval_cascade.jsonl; do
  [ -f $L/$f ] && cp $L/$f $L/${f%.*}_isolated.${f##*.}
done
[ -f $M/kws_impulse2_float32.eim ] && cp $M/kws_impulse2_float32.eim $M/kws_impulse2_float32_isolated.eim

cd ~/washer/src/ei
for s in features train test; do
  step "impulse 2: $s"
  $P train_tl.py $s >> $OUT 2>&1 || fail "tl $s"
done
step "model testing report"
$P test_report.py >> $OUT 2>&1 || fail test_report

step "deploy new .eim"
EI_DEPLOY_IMPULSE=2 EI_DEPLOY_TYPE=float32 $P train_kws.py deploy >> $OUT 2>&1 || fail deploy

step "on-device benchmark (held-out test clips)"
$P bench_eim.py >> $OUT 2>&1 || fail bench

cd ~/washer/src/app
step "cascade: fluent, KWS only, thresholds"
for t in 0.6 0.7 0.8; do echo "--- fluent threshold $t" >> $OUT
  WM_KWS_THRESHOLD=$t $P eval_cascade.py --kws-only >> $OUT 2>&1 || fail "cascade fluent $t"; done
step "cascade: keyword-style, KWS only"
for t in 0.6 0.8; do echo "--- keyword-style threshold $t" >> $OUT
  WM_KWS_THRESHOLD=$t $P eval_cascade.py --kws-only --dir $D/sentences_tele >> $OUT 2>&1 || fail "cascade tele $t"; done
step "cascade: fluent, full (KWS + rebuild), default threshold"
$P eval_cascade.py >> $OUT 2>&1 || fail "cascade full"
cp $L/eval_cascade.jsonl $L/eval_cascade_context.jsonl
echo done > $L/ctx_retrain.status
step "done"
