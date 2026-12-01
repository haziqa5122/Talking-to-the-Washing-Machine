#!/usr/bin/env python3
"""Drive the Edge Impulse KWS pipeline through the API (what the tutorial shows in Studio).

  python train_kws.py target      # latency/target device = Arduino UNO Q (QRB2210)
  python train_kws.py impulse     # 1000 ms window @16 kHz -> MFCC -> Classification (Keras)
  python train_kws.py features    # generate MFCC features (+ feature explorer, importance)
  python train_kws.py train       # train the 1D CNN with spectrogram augmentation
  python train_kws.py test        # Model Testing on the held-out 20 %
  python train_kws.py tuner       # EON Tuner targeting the UNO Q
  python train_kws.py deploy      # build Linux (AARCH64) .eim with EON Compiler, download it
  python train_kws.py report      # dump metrics/confusion matrices to ~/washer/logs/ei_*.json

Every step prints what it did and is safe to rerun.
"""
import json, sys, time
from pathlib import Path

import edgeimpulse_api as ei
from eiclient import client, wait_job, PROJECT_ID as PID

LOGS = Path.home() / "washer/logs"
MODELS = Path.home() / "washer/models"
TARGET = "arduino-unoq"
WINDOW_MS, STRIDE_MS, FREQ = 1000, 250, 16000
TRAINING_CYCLES, LEARNING_RATE = 100, 0.005

api = client()
impulse_api, jobs, learn, dsp = ei.ImpulseApi(api), ei.JobsApi(api), ei.LearnApi(api), ei.DSPApi(api)


def save(name, obj):
    LOGS.mkdir(parents=True, exist_ok=True)
    data = obj.to_dict() if hasattr(obj, "to_dict") else obj
    (LOGS / f"ei_{name}.json").write_text(json.dumps(data, indent=1, default=str))


def blocks():
    imp = impulse_api.get_impulse(PID).impulse
    if imp is None:
        sys.exit("no impulse yet: run `train_kws.py impulse` first")
    return imp, imp.dsp_blocks[0].id, imp.learn_blocks[0].id


def step_target():
    ei.ProjectsApi(api).update_project(PID, ei.UpdateProjectRequest(latency_device=TARGET))
    print("target device set to", TARGET)


def latest_version(block_type):
    for b in impulse_api.get_impulse_blocks(PID).dsp_blocks:
        if b.type == block_type:
            return b.latest_implementation_version
    raise SystemExit(f"no DSP block type {block_type}")


def step_impulse(recreate=False):
    if impulse_api.get_impulse(PID).impulse is not None:
        imp, d, l = blocks()
        ver = imp.dsp_blocks[0].implementation_version
        if ver == latest_version("mfcc") and not recreate:
            print(f"impulse already exists (dsp {d} v{ver}, learn {l}); leaving it")
            return
        # Without an explicit implementationVersion the API creates MFCC v1, which fails on
        # 16 kHz audio with the default 32 filters / FFT 256. Studio always uses the latest.
        print(f"deleting impulse with outdated MFCC v{ver}")
        impulse_api.delete_impulse(PID)
    req = ei.CreateImpulseRequest.from_dict({
        "inputBlocks": [{"id": 1, "type": "time-series", "name": "Time series", "title": "Time series data",
                         "windowSizeMs": WINDOW_MS, "windowIncreaseMs": STRIDE_MS,
                         "frequencyHz": FREQ, "padZeros": True}],
        "dspBlocks": [{"id": 2, "type": "mfcc", "name": "MFCC", "title": "Audio (MFCC)",
                       "axes": ["audio"], "input": 1,
                       "implementationVersion": latest_version("mfcc")}],
        "learnBlocks": [{"id": 3, "type": "keras", "name": "Classifier", "title": "Classification",
                         "dsp": [2]}],
    })
    impulse_api.create_impulse(PID, req)
    imp, d, l = blocks()
    print(f"impulse created: {WINDOW_MS} ms window, {STRIDE_MS} ms increase, {FREQ} Hz -> MFCC (dsp {d}) "
          f"-> Classification (learn {l})")
    cfg = dsp.get_dsp_config(PID, d)
    save("mfcc_config", cfg)
    print("MFCC parameters:", {p.param: p.value for g in cfg.config for p in g.items})


def step_features():
    imp, d, l = blocks()
    job = jobs.generate_features_job(PID, ei.GenerateFeaturesRequest(
        dsp_id=d, calculate_feature_importance=True, skip_feature_explorer=False))
    wait_job(api, job.id, "features")
    meta = dsp.get_dsp_metadata(PID, d)
    save("dsp_metadata", meta)
    print("features generated")


def step_train():
    imp, d, l = blocks()
    params = ei.SetKerasParameterRequest.from_dict({
        "mode": "visual",
        "trainingCycles": TRAINING_CYCLES,
        "learningRate": LEARNING_RATE,
        "trainTestSplit": 0.2,
        "autoClassWeights": True,
        "augmentationPolicySpectrogram": {
            "enabled": True, "warping": True,
            "freqMasking": "low", "timeMasking": "low", "gaussianNoise": "low",
        },
        "profileInt8": True,
    })
    learn.set_keras(PID, l, params)
    job = jobs.train_keras_job(PID, l, params)
    wait_job(api, job.id, "train")
    step_report(quiet=True)


def step_test():
    job = jobs.start_classify_job(PID, ei.StartClassifyJobRequest(), category="testing")
    wait_job(api, job.id, "model-testing")
    step_report(quiet=True)


def step_tuner():
    opt = ei.OptimizationApi(api)
    cfg_dict = json.loads(opt.get_config(PID, _preload_content=False).data)
    save("tuner_config_default", cfg_dict)
    cfg_dict.pop("success", None)
    # default target is a Cortex-M7 MCU; point it at the UNO Q (Linux, so no RAM/ROM limits)
    # Studio picks the "Keyword spotting" search space for you; over the API it must be set.
    cfg_dict.update({"targetDevice": {"name": TARGET}, "targetLatency": 100,
                     "name": "UNO Q KWS search", "compiler": ["tflite"],
                     "searchSpaceSource": {"type": "template"},
                     "searchSpaceTemplate": {"identifier": "speech_keyword", "classification": True,
                                             "anomaly": False, "regression": False}})
    opt.update_config(PID, ei.OptimizeConfig.from_dict(cfg_dict))
    job = jobs.optimize_job(PID)
    wait_job(api, job.id, "eon-tuner", poll=60, timeout=10 * 3600)
    save("tuner_state", opt.get_state(PID))
    print("EON Tuner finished; results in logs/ei_tuner_state.json")


def step_deploy():
    """Linux (AARCH64) .eim. EI_DEPLOY_IMPULSE picks the impulse (default 2 = MFE + transfer
    learning, the better model); EI_DEPLOY_TYPE float32|int8.
    Note: the Linux targets only support the full TensorFlow Lite engine ("tflite"). The EON
    Compiler is not available for them (hasEonCompiler: false); requesting tflite-eon fails."""
    import os
    imp_id = int(os.environ.get("EI_DEPLOY_IMPULSE", 2))
    mtype = os.environ.get("EI_DEPLOY_TYPE", "float32")
    req = ei.BuildOnDeviceModelRequest.from_dict({"engine": "tflite", "modelType": mtype})
    job = jobs.build_on_device_model_job(PID, "runner-linux-aarch64", req, impulse_id=imp_id)
    wait_job(api, job.id, "deploy")
    blob = ei.DeploymentApi(api).download_build(PID, "runner-linux-aarch64", model_type=mtype,
                                                 engine="tflite", impulse_id=imp_id,
                                                 _preload_content=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    out = MODELS / f"kws_impulse{imp_id}_{mtype}.eim"
    out.write_bytes(blob.data)
    out.chmod(0o755)
    link = MODELS / "kws.eim"  # what the app loads (config.EIM_PATH)
    link.unlink(missing_ok=True)
    link.symlink_to(out.name)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) -> kws.eim")


def summarize(km, tag):
    """Print overall + per-class validation accuracy from raw keras metadata JSON."""
    for mp in km.get("modelValidationMetrics", []):
        cm, labels = mp.get("confusionMatrix"), km.get("classNames") or mp.get("labels")
        print(f"[{tag}] validation {mp.get('type')}: accuracy {mp.get('accuracy', 0):.3f} loss {mp.get('loss', 0):.3f}")
        if cm and labels and mp.get("type") == "int8":
            for i, lab in enumerate(labels):
                tot = sum(cm[i]) or 1
                row = [100.0 * v / tot for v in cm[i]]  # counts -> row percentages
                print(f"   {lab:10s} {row[i]:6.1f}%  top confusions: " + ", ".join(
                    f"{labels[j]} {row[j]:.1f}%" for j in sorted(range(len(row)), key=lambda j: -row[j])
                    if j != i and row[j] >= 3)[:200])


def step_report(quiet=False):
    imp, d, l = blocks()
    # the generated client can't parse these responses (oneOf threshold values) -> raw JSON
    km = json.loads(learn.get_keras_metadata(PID, l, _preload_content=False).data)
    save("keras_metadata", km)
    summarize(km, "baseline")


if __name__ == "__main__":
    steps = sys.argv[1:]  # one or more steps, run in order
    fns = [globals().get(f"step_{s}") for s in steps]
    if not steps or not all(fns):
        sys.exit(__doc__)
    for step, fn in zip(steps, fns):
        t = time.time()
        fn()
        print(f"[{step}] {time.time() - t:.0f}s")
