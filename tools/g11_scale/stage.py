#!/usr/bin/env python3
"""Run the unchanged G7 preparation functions on the four scale variants.

Only model identity and output directory differ; the quantizer, transforms,
classifier-head policy, TensorRT builder, and full clean evaluation are reused.
"""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

from common import MODELS, MODELS_ROOT, PREP, ROOT, UPLOADS

sys.path.insert(0, str(PREP))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def import_weights(name):
    import timm
    import torch
    target = MODELS_ROOT / name
    target.mkdir(parents=True, exist_ok=True)
    identity = target / "identity.json"
    if identity.exists():
        old = json.loads(identity.read_text())
        if old["checkpoint"] != MODELS[name][1] or old["weights_sha256"] != digest(target / "weights.pth"):
            raise RuntimeError("Existing weights do not match frozen identity")
        print(f"{name}: weights already verified", flush=True)
        return
    checkpoint = MODELS[name][1]
    source = ROOT / "downloads" / UPLOADS[name]
    source_sha = digest(source)
    expected_prefix = source.stem.rsplit("-", 1)[1]
    if not source_sha.startswith(expected_prefix):
        raise RuntimeError(f"Uploaded checkpoint SHA256 does not match {source.name}: {source_sha}")
    classifier = timm.create_model(checkpoint, pretrained=False).cpu().float().eval()
    state = torch.load(source, map_location="cpu", weights_only=True)
    if "model" in state:
        state = state["model"]
    elif "state_dict" in state:
        state = state["state_dict"]
    classifier.load_state_dict(state, strict=True)
    cfg = classifier.pretrained_cfg
    if tuple(cfg["input_size"]) != (3, 224, 224) or int(cfg["num_classes"]) != 1000:
        raise RuntimeError("Checkpoint must be a 224px ImageNet-1k classifier")
    # Match the original G7 model_meta representation exactly.
    fields = ("url", "input_size", "interpolation", "mean", "std", "crop_pct",
              "first_conv", "classifier", "num_classes", "license", "original_img_size")
    meta = {k: list(v) if isinstance(v, (list, tuple)) else str(v)
            for k, v in cfg.items() if k in fields}
    torch.save(classifier.state_dict(), target / "weights.pth")
    (target / "model_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    (target / "pretrained_cfg.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    record = dict(model=name, display=MODELS[name][0], checkpoint=checkpoint,
                  parameters=sum(p.numel() for p in classifier.parameters()),
                  parameter_bytes_fp32=sum(p.numel() * p.element_size() for p in classifier.parameters()),
                  weights_file_bytes=(target / "weights.pth").stat().st_size,
                  weights_sha256=digest(target / "weights.pth"), timm=timm.__version__,
                  source_file=str(source), source_sha256=source_sha,
                  source_hash_prefix_verified=True, source_load_strict=True)
    identity.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record), flush=True)


def run_stage(a):
    name = a.model
    if a.stage == "import":
        import_weights(name)
        return
    if a.stage == "export":
        m = importlib.import_module("export_g7_onnx")
        m.WEIGHTS_ROOT = MODELS_ROOT
        m.export_one(name)
    elif a.stage == "calibration":
        m = importlib.import_module("dump_g7_calib_npy")
        sys.argv = [str(m.__file__), "--weights-root", str(MODELS_ROOT), "--models", name]
        m.main()
    elif a.stage == "quantize":
        m = importlib.import_module("quantize_g7_qdq_head")
        m.WEIGHTS_ROOT = MODELS_ROOT
        m.RECIPES[name] = {}  # The existing ResNet-50 and DeiT-S recipe.
        m.quantize_model(name)
        m.verify_head_quantized(name)
        fix = importlib.import_module("fix_qdq_for_trt86")
        fix.WEIGHTS_ROOT = MODELS_ROOT
        fix.fix_model(name)
    elif a.stage == "build":
        m = importlib.import_module("build_g7_explicit_engine")
        m.WEIGHTS_ROOT = MODELS_ROOT
        m.build(name, a.device)
    elif a.stage == "baseline":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != str(a.device):
            raise RuntimeError("CUDA_VISIBLE_DEVICES must name the requested physical GPU")
        m = importlib.import_module("eval_g7_clean")
        m.WEIGHTS_ROOT = MODELS_ROOT
        m.evaluate_one(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("import", "export", "calibration", "quantize", "build", "baseline"))
    p.add_argument("model", choices=MODELS)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    target = MODELS_ROOT / a.model
    target.mkdir(parents=True, exist_ok=True)
    # Preparation may run on any identical 4090. Fault measurements remain
    # on the separately pinned device in run.py/readiness.
    assignment = ROOT / "preparation_devices.json"
    if assignment.exists() and a.stage in ("quantize", "build", "baseline"):
        a.device = json.loads(assignment.read_text())[a.model]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.device)
    with (target / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = target / f"prepared_{a.stage}.json"
        execution = target / f"execution_{a.stage}.json"
        if marker.exists():
            if execution.exists():
                record = json.loads(execution.read_text())
                for relative, expected in record["outputs_sha256"].items():
                    if digest(target / relative) != expected:
                        raise RuntimeError(f"Prepared output changed: {a.model}/{relative}")
            print(f"{a.model} {a.stage}: already prepared (lock checked)", flush=True)
            return
        started = time.time()
        run_stage(a)
        outputs = {
            "import": ["identity.json", "weights.pth", "model_meta.json"],
            "export": ["model.onnx", "onnx_summary.json"],
            "calibration": ["calib_canonical.npy", "calib_canonical.json"],
            "quantize": ["model_qdq.onnx"],
            "build": ["clean.engine", "engine_summary.json"],
            "baseline": ["eval/clean_summary.json", "eval/fp32_predictions.csv", "eval/int8_predictions_run1.csv"],
        }[a.stage]
        record = dict(model=a.model, stage=a.stage, actual_preparation_device=a.device,
                      elapsed_seconds=time.time()-started,
                      outputs_sha256={name: digest(target / name) for name in outputs})
        execution.write_text(json.dumps(record, indent=2, sort_keys=True)+"\n")
        marker.write_text(json.dumps(record, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
