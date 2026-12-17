"""Sequential G7 clean preparation for the seven additional Fig. 9 engines.

No injection, bootstrap, sudo or changes to existing workloads. A failed
model is recorded independently so the remaining baselines can finish.
"""
import argparse
import csv
import fcntl
import json
import os
import shutil
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time
import traceback

from fetch import HERE, MANIFEST, ROOT, sha, source, verify

PROJECT = HERE.parents[1]
sys.path.insert(1, str(PROJECT / "tools/g11_scale"))
import common as g11
sys.path.insert(1, str(g11.PREP))
MODELS = ROOT / "models"
OUTPUTS = {
    "import": ["identity.json", "weights.pth", "model_meta.json", "pretrained_cfg.json"],
    "export": ["model.onnx", "onnx_summary.json"],
    "calibration": ["calib_canonical.npy", "calib_canonical.json"],
    "quantize": ["model_qdq.onnx", "quantization_recipe.json"],
    "build": ["clean.engine", "engine_summary.json"],
    "baseline": ["eval/clean_summary.json", "eval/fp32_predictions.csv", "eval/int8_predictions_run1.csv"],
}
# The inherited ViT-B recipe also quantizes LayerNorm inputs, putting the
# residual stream into per-tensor INT8; on ViT-S that alone cost ~10 pp.
# This op list is the existing Swin-T/CNN one: matmul inputs stay INT8.
QUANTIZE_OVERRIDES = {
    "vit_small_patch16_224": {"op_types_to_quantize": ["Conv", "Gemm", "MatMul"]},
}
SPLITS = {
    g11.CALIB_CSV: (1, "983b24cf368aff33a0bf387838f582ed8f164d71cdfadef46c0b30f0f4c254c3"),
    g11.EVAL_CSV: (10, "9ff84afcc5d8577d6ee77d9ac81f939c7c42d504dad38d1d67217a0382ff63a1"),
}


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def splits():
    seen = set()
    for file, (count, digest) in SPLITS.items():
        if sha(file) != digest:
            raise ValueError(f"Changed split {file}")
        with file.open() as f:
            rows = list(csv.DictReader(f))
        if Counter(int(r["label"]) for r in rows) != {k: count for k in range(1000)}:
            raise ValueError(f"Class distribution changed {file}")
        for r in rows:
            path = Path(r["path"])
            if path in seen or not path.is_file():
                raise ValueError(f"Duplicate or missing image {path}")
            seen.add(path)
    print("PASS disjoint G7 manifests, 1000 calibration + 10000 evaluation images", flush=True)


def import_model(name):
    import torch
    import timm
    from safetensors.torch import load_file
    spec, dest = MANIFEST[name], MODELS / name
    verify(name, source(name))
    model = timm.create_model(spec["checkpoint"], pretrained=False).cpu().float().eval()
    state = load_file(str(source(name)), device="cpu")
    if name.startswith("swin_"):
        from timm.models.swin_transformer import checkpoint_filter_fn
        state = checkpoint_filter_fn(state, model)
    model.load_state_dict(state, strict=True)
    cfg = model.pretrained_cfg
    if int(cfg["num_classes"]) != 1000 or cfg["input_size"][0] != 3:
        raise ValueError("Expected an RGB ImageNet-1k checkpoint")
    with torch.inference_mode():
        scores = model(torch.zeros(1, 3, 224, 224))
        if tuple(scores.shape) != (1, 1000) or not torch.isfinite(scores).all():
            raise ValueError("224px smoke check failed")
    fields = ("url", "input_size", "interpolation", "mean", "std", "crop_pct",
              "first_conv", "classifier", "num_classes", "license", "original_img_size")
    meta = {k: list(v) if isinstance(v, (tuple, list)) else str(v)
            for k, v in cfg.items() if k in fields}
    meta["input_size"] = [3, 224, 224]
    torch.save(model.state_dict(), dest / "weights.pth")
    write(dest / "model_meta.json", meta)
    write(dest / "pretrained_cfg.json", cfg)
    write(dest / "identity.json", dict(
        model=name, display=spec["display"], checkpoint=spec["checkpoint"],
        native_input=cfg["input_size"], evaluation_input=meta["input_size"],
        parameters=sum(p.numel() for p in model.parameters()),
        parameter_bytes_fp32=sum(p.numel()*p.element_size() for p in model.parameters()),
        weights_file_bytes=(dest/"weights.pth").stat().st_size, weights_sha256=sha(dest/"weights.pth"),
        timm=timm.__version__, source_file=str(source(name)), source_sha256=spec["sha256"],
        source_revision=spec["revision"], source_load_strict=True))


def stage(name, step):
    dest = MODELS / name
    base = MANIFEST[name]["base"]
    if step == "import":
        import_model(name)
    elif step == "export":
        import export_g7_onnx as m
        m.WEIGHTS_ROOT = MODELS
        m.export_one(name)
    elif step == "calibration":
        import dump_g7_calib_npy as m
        sys.argv = [m.__file__, "--weights-root", str(MODELS), "--models", name]
        m.main()
    elif step == "quantize":
        import quantize_g7_qdq_head as q
        import bypass_g7_qdq_activations as b
        import fix_qdq_for_trt86 as fix
        q.WEIGHTS_ROOT = b.WEIGHTS_ROOT = fix.WEIGHTS_ROOT = MODELS
        q.RECIPES[name] = {**q.RECIPES[base], **QUANTIZE_OVERRIDES.get(name, {})}
        # ModelOpt can rewrite its input while preprocessing. Keep the original
        # FP32 export immutable for hash verification and reproducible resumes.
        scratch = ROOT / "modelopt_work" / name
        scratch.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(dest / "model.onnx", scratch / "model.onnx")
        calib = scratch / "calib_canonical.npy"
        if not calib.exists():
            calib.symlink_to(dest / "calib_canonical.npy")
        if calib.resolve() != dest / "calib_canonical.npy":
            raise ValueError("Unexpected calibration path in ModelOpt directory")
        q.WEIGHTS_ROOT = scratch.parent
        q.quantize_model(name)
        (scratch / "model_qdq.onnx").replace(dest / "model_qdq.onnx")
        q.WEIGHTS_ROOT = MODELS
        patterns = b.BYPASS_PATTERNS.get(base, [])
        count = b.bypass_activations(name, patterns) if patterns else 0
        if patterns and count == 0:
            raise RuntimeError("G7 swish activation rule did not match")
        fix.fix_model(name)
        if not q.verify_head_quantized(name):
            raise RuntimeError("No quantizers")
        write(dest / "quantization_recipe.json", dict(g7_reference=base, settings=q.RECIPES[name],
              bypass_patterns=patterns, activations_bypassed=count, classifier_head_quantized=True))
    elif step == "build":
        import build_g7_explicit_engine as m
        m.WEIGHTS_ROOT = MODELS
        m.build(name, 0)
        build = json.loads((dest/"engine_summary.json").read_text())
        c = build["qdq_census"]
        if c["weight_quantizers_per_channel"] < 1 or c["weight_quantizers_per_tensor"] or build["software"]["tensorrt"] != "8.6.1":
            raise ValueError("Unexpected TRT or weight quantization")
    elif step == "baseline":
        import eval_g7_clean as m
        m.WEIGHTS_ROOT = MODELS
        m.evaluate_one(name)


def wait_idle():
    while True:
        gpu = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                       "--format=csv,noheader,nounits"], text=True).strip()
        if not gpu:
            return
        print("Waiting for GPU 0, active PIDs", gpu, flush=True)
        time.sleep(30)


def run_model(name, stop):
    dest = MODELS / name
    dest.mkdir(exist_ok=True, parents=True)
    until = time.monotonic() + 5400
    if not source(name).exists():
        print("Waiting for", source(name), flush=True)
    while not source(name).exists():
        if time.monotonic() > until:
            raise FileNotFoundError(source(name))
        time.sleep(15)
    verify(name, source(name))
    env = g11.environment(0)
    for step, outputs in OUTPUTS.items():
        marker = dest / f"prepared_{step}.json"
        if marker.exists():
            record = json.loads(marker.read_text())
            if record["source"] != MANIFEST[name] or record["outputs_sha256"] != {f: sha(dest/f) for f in outputs}:
                raise ValueError(f"Previously prepared output changed for {name}/{step}")
        else:
            if step in ("quantize", "build", "baseline"):
                wait_idle()
            python = g11.MODELOPT_PYTHON if step == "quantize" else g11.PYTHON
            log = ROOT / "prep_logs" / f"{name}_{step}.log"
            print(time.strftime("%F %T"), "START", name, step, log, flush=True)
            started = time.monotonic()
            with log.open("a") as f:
                subprocess.run([str(python), "-B", str(HERE/"clean.py"), "--models", name, "--stage", step],
                               cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            write(marker, dict(step=step, model=name, source=MANIFEST[name], device=0,
                  elapsed_seconds=time.monotonic()-started, outputs_sha256={f: sha(dest/f) for f in outputs}))
            print(time.strftime("%F %T"), "PASS", name, step, flush=True)
        if step == stop:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MANIFEST), default=list(MANIFEST))
    parser.add_argument("--stage", choices=OUTPUTS, help=argparse.SUPPRESS)
    parser.add_argument("--through", choices=OUTPUTS, default="baseline")
    args = parser.parse_args()
    if args.stage:
        if len(args.models) != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            parser.error("Internal worker requires one model on device 0")
        stage(args.models[0], args.stage)
        return
    (ROOT / "prep_logs").mkdir(parents=True, exist_ok=True)
    with (ROOT / "clean.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        splits()
        failures = []
        for name in args.models:
            try:
                run_model(name, args.through)
            except Exception:
                traceback.print_exc()
                failures.append(name)
        if failures:
            raise SystemExit("Inspect failed clean stages: " + ", ".join(failures))
        print("Requested clean stages complete. No injection started.", flush=True)


if __name__ == "__main__":
    main()
