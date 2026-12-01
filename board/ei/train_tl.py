#!/usr/bin/env python3
"""Impulse #2: MFE -> Transfer Learning (Keyword Spotting), fine-tuning Edge Impulse's
pre-trained MobileNetV2 0.35 KWS model. Lives next to the MFCC baseline (Impulse #1).

  python train_tl.py impulse    # create impulse 2 (1000 ms @16 kHz -> MFE vLatest -> keras-transfer-kws)
  python train_tl.py features   # generate MFE features
  python train_tl.py train      # fine-tune MobileNetV2 0.35 with spectrogram augmentation
  python train_tl.py test       # Model Testing on the held-out 20 % (impulse 2)
  python train_tl.py report     # save metadata to ~/washer/logs/ei_tl_*.json
"""
import json, sys, time
from pathlib import Path

import edgeimpulse_api as ei
from eiclient import client, wait_job, PROJECT_ID as PID

NAME = "MFE + Transfer Learning (MobileNetV2 0.35)"
MODEL = "transfer_kws_mobilenetv2_a35_d100"
TRAINING_CYCLES, LEARNING_RATE = 30, 0.01  # Edge Impulse's defaults for this block
LOGS = Path.home() / "washer/logs"

api = client()
I, jobs, learn, dsp = ei.ImpulseApi(api), ei.JobsApi(api), ei.LearnApi(api), ei.DSPApi(api)


def save(name, obj):
    data = obj.to_dict() if hasattr(obj, "to_dict") else obj
    (LOGS / f"ei_tl_{name}.json").write_text(json.dumps(data, indent=1, default=str))


def find():
    for imp in I.get_all_impulses(PID).impulses:
        if imp.name == NAME:
            return imp
    return None


def ids():
    imp = find()
    if not imp or not imp.dsp_blocks:
        sys.exit("impulse 2 not created yet: run `train_tl.py impulse`")
    return imp.id, imp.dsp_blocks[0].id, imp.learn_blocks[0].id


def latest(kind):
    return next(b.latest_implementation_version for b in I.get_impulse_blocks(PID).dsp_blocks if b.type == kind)


def step_impulse():
    if find() and find().dsp_blocks:
        print("impulse 2 already exists:", ids())
        return
    empty = next((x for x in I.get_all_impulses(PID).impulses if not x.dsp_blocks), None)
    imp_id = find().id if find() else (empty.id if empty else I.create_new_empty_impulse(PID).id)
    b = I.get_new_block_id(PID).block_id  # next free id; it doesn't reserve, so take consecutive ids
    inp, d, l = b, b + 1, b + 2
    req = ei.CreateImpulseRequest.from_dict({
        "name": NAME,
        "inputBlocks": [{"id": inp, "type": "time-series", "name": "Time series", "title": "Time series data",
                         "windowSizeMs": 1000, "windowIncreaseMs": 250, "frequencyHz": 16000, "padZeros": True}],
        "dspBlocks": [{"id": d, "type": "mfe", "name": "MFE", "title": "Audio (MFE)", "axes": ["audio"],
                       "input": inp, "implementationVersion": latest("mfe")}],
        "learnBlocks": [{"id": l, "type": "keras-transfer-kws", "name": "Transfer learning",
                         "title": "Transfer Learning (Keyword Spotting)", "dsp": [d]}],
    })
    I.create_impulse(PID, req, impulse_id=imp_id)
    _, d, l = ids()
    cfg = dsp.get_dsp_config(PID, d)
    save("mfe_config", cfg)
    print(f"impulse {imp_id} created: MFE v{latest('mfe')} (dsp {d}) -> transfer KWS (learn {l})")
    print("MFE parameters:", {p.param: p.value for g in cfg.config for p in g.items})
    # get_keras's generated model can't parse this response (BlockThresholdValue oneOf), so read raw JSON
    k = json.loads(learn.get_keras(PID, l, _preload_content=False).data)
    save("keras_default", k)
    print("default model:", k.get("visualLayers"))


def step_features():
    _, d, _ = ids()
    job = jobs.generate_features_job(PID, ei.GenerateFeaturesRequest(
        dsp_id=d, calculate_feature_importance=False, skip_feature_explorer=False))
    wait_job(api, job.id, "tl-features")


def step_train():
    _, _, l = ids()
    params = ei.SetKerasParameterRequest.from_dict({
        "mode": "visual",
        "visualLayers": [{"type": MODEL, "neurons": 0, "dropoutRate": 0.1}],
        "trainingCycles": TRAINING_CYCLES,
        "learningRate": LEARNING_RATE,
        "trainTestSplit": 0.2,
        "autoClassWeights": True,
        # Augmentation stays OFF (the block's default): with it on, EI's generated train.py calls
        # SpecAugment(spectrogram_shape=..., spectrogram_shape=...) -> SyntaxError (EI bug, Nov 2026).
        "augmentationPolicySpectrogram": {"enabled": False},
        "profileInt8": True,
    })
    learn.set_keras(PID, l, params)
    job = jobs.train_keras_job(PID, l, params)
    wait_job(api, job.id, "tl-train")
    step_report()


def step_test():
    imp_id, _, _ = ids()
    job = jobs.start_classify_job(PID, ei.StartClassifyJobRequest(), impulse_id=imp_id, category="testing")
    wait_job(api, job.id, "tl-model-testing")
    step_report()


def step_report():
    from train_kws import summarize
    imp_id, _, l = ids()
    km = json.loads(learn.get_keras_metadata(PID, l, _preload_content=False).data)
    save("keras_metadata", km)
    summarize(km, "transfer")


if __name__ == "__main__":
    steps = sys.argv[1:]  # one or more steps, run in order
    fns = [globals().get(f"step_{s}") for s in steps]
    if not steps or not all(fns):
        sys.exit(__doc__)
    for step, fn in zip(steps, fns):
        t = time.time()
        fn()
        print(f"[tl {step}] {time.time() - t:.0f}s")
