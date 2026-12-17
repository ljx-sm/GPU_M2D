"""Use the existing G5/G8 fault protocol with bootstrap-derived scale entries."""
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

from common import PROJECT, ROOT, MODELS_ROOT, BERS, EVAL_CSV, CALIB_CSV, workload

SPEC = PROJECT / "tools/g5_faultinj/g11_workloads.json"
RUNNER = PROJECT / "build-g10-perf2/gpu_m2d_resnet50_int8_g1_5"


class MissingAllocationEvidence(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def fault_model():
    sys.path.insert(0, str(PROJECT / "tools/g5_faultinj"))
    m = importlib.import_module("fault_model")
    return importlib.reload(m)


def baseline(model):
    directory = MODELS_ROOT / model
    ident = read(directory / "identity.json")
    build = read(directory / "engine_summary.json")
    clean = read(directory / "eval/clean_summary.json")
    assert build["status"] == clean["status"] == "PASS"
    assert clean["images"] == 10000 and build["calibration"]["images"] == 1000
    assert clean["int8"]["repeated_identical"] is True
    assert clean["evaluation_manifest_sha256"] == sha(EVAL_CSV)
    assert sha(directory / "clean.engine") == build["engine_sha256"] == clean["int8"]["engine_sha256"]
    assert sha(directory / "model_qdq.onnx") == build["onnx_sha256"], "Engine source ONNX changed"
    assert sha(directory / "calib_canonical.npy") == build["calibration"]["npy_sha256"]
    assert sha(directory / "weights.pth") == ident["weights_sha256"]
    assert build["precision"] == "int8_ptq_explicit_qdq"
    return ident, build, clean


def passthrough(model):
    _, build, _ = baseline(model)
    p = build["preprocessing"]
    return ["--engine", str(MODELS_ROOT / model / "clean.engine"),
            "--class-count", "1000", "--preprocess", "canonical",
            "--resize-scale", str(p["resize_scale"]), "--interp", p["interpolation"],
            "--mean", ",".join(map(str, p["mean"])),
            "--std", ",".join(map(str, p["std"]))]


def summaries(root, model, level=None, trials=None, mode=None):
    found = []
    for path in sorted(Path(root).glob("run_*/summary.json")):
        data = read(path)
        if data.get("workload") != workload(model):
            continue
        if level is not None and data.get("level") != level:
            continue
        if trials is not None and data.get("trials_requested") != trials:
            continue
        if mode is not None and data.get("fault_mode", "dram_only") != mode:
            continue
        found.append((path, data))
    return found


def verified(root, model, level, trials, mode):
    _, build, _ = baseline(model)
    for path, data in reversed(summaries(root, model, level, trials, mode)):
        resolved = data.get("trials_completed", 0) + data.get("process_fatal_count", 0)
        if data.get("status") != "G5_CAMPAIGN_VERIFIED" or resolved != trials:
            continue
        if data.get("engine_sha256") != build["engine_sha256"] or data.get("runner_sha256") != sha(RUNNER):
            continue
        if mode == "dram_sram" and not (data.get("g8_cache_ber_frozen") is True
                                         and data.get("g8_cache_rho") == 10):
            continue
        validate_golden(model, path.parent)
        return path
    return None


def bootstrap(model):
    _, build, _ = baseline(model)
    root = ROOT / "bootstrap" / model
    for path in reversed(sorted(root.glob("run_bootstrap_*/bootstrap.json"))):
        data = read(path)
        if (data["workload"] == workload(model)
                and data["engine_sha256"] == build["engine_sha256"]
                and data["runner_sha256"] == sha(RUNNER)):
            return path
    return None


def freeze(model, bootstrap_path):
    fm = fault_model()
    old = read(ROOT / "original_workloads.json")
    assert json.loads(json.dumps({k: fm.WORKLOADS[k] for k in old})) == old, "Historical workloads changed"
    for k in old:
        if old[k]["resident_bytes_nominal"]:
            fm.assert_frozen_levels(k)
    boot = read(bootstrap_path)
    _, build, _ = baseline(model)
    assert boot["schema_version"] == "gpu-m2d.g5.bootstrap.v1"
    assert boot["workload"] == workload(model)
    assert boot["engine_sha256"] == build["engine_sha256"]
    assert boot["resident_bits"] == boot["resident_bytes"] * 8 and boot["resident_bytes"] > 0
    validate_golden(model, Path(bootstrap_path).parent)
    levels = []
    for i, ber in enumerate(BERS, 1):
        bits = round(ber * boot["resident_bits"])
        comp = fm.resolve_composition(bits, exhaustive_limit=10**9)
        assert comp == fm.resolve_composition(bits)
        levels.append(dict(level=f"L{i}", ber=ber, bits=bits, s=comp[0], d=comp[1], t=comp[2]))
    specs = read(SPEC)
    old_entry = specs[workload(model)]
    if old_entry["resident_bytes_nominal"]:
        assert old_entry["resident_bytes_nominal"] == boot["resident_bytes"]
        assert old_entry["levels"] == levels
        assert old_entry["engine_sha256"] == build["engine_sha256"]
        return
    specs[workload(model)] = dict(resident_bytes_nominal=boot["resident_bytes"], levels=levels,
        engine_sha256=build["engine_sha256"], bootstrap_json=str(bootstrap_path),
        full_injection_surface=True)
    atomic(SPEC, specs)
    fault_model().assert_frozen_levels(workload(model))


def add_classes(model, bootstrap_path):
    sys.path.insert(0, str(PROJECT / "tools/g8_cache"))
    import derive_alloc_classes as dac
    root = ROOT / "evidence" / model
    data = dac.collect(root)
    key = workload(model)
    if key not in data["evidence"]:
        raise MissingAllocationEvidence(f"No VERIFIED DRAM-only restore evidence: {model}")
    classes = dac.classify(data["evidence"][key], data["labels"][key])
    classes = {k: sorted(a for a in values if a.startswith("trt-internal-"))
               for k, values in classes.items()}
    with (Path(bootstrap_path).parent / "g1_5_allocations.csv").open() as f:
        internal = {r["allocation_id"] for r in csv.DictReader(f)
                    if r["allocation_id"].startswith("trt-internal-")}
    missing = internal - set(classes["read_only"]) - set(classes["engine_written"])
    if missing:
        raise MissingAllocationEvidence(f"No restore evidence for {model}: {sorted(missing)}")
    specs = read(SPEC)
    entry = specs[key]
    if entry.get("cache_alloc_classes") is not None:
        assert entry["cache_alloc_classes"] == classes, "Refusing to change frozen lifetime classes"
    else:
        entry["cache_alloc_classes"] = classes
        entry["cache_class_evidence"] = data["runs"][key]
        atomic(SPEC, specs)
    atomic(ROOT / "validation" / f"{model}_allocation_classes.json", dict(
        model=model, classes=classes, runs=data["runs"][key],
        evidence={a: dict(c) for a, c in data["evidence"][key].items()},
        all_internal_allocations_classified=True))


def fingerprints(model):
    ident, build, clean = baseline(model)
    return dict(engine_sha256=build["engine_sha256"], weights_sha256=ident["weights_sha256"],
                runner_sha256=sha(RUNNER), eval_manifest_sha256=sha(EVAL_CSV),
                calibration_manifest_sha256=sha(CALIB_CSV),
                golden_predictions_sha256=sha(MODELS_ROOT/model/"eval/int8_predictions_run1.csv"),
                protocol_sources_sha256={name: sha(PROJECT/name) for name in (
                    "tools/g5_faultinj/fault_model.py", "tools/g5_faultinj/run_g5_campaign.py",
                    "tools/g8_cache/cache_model.py", "tools/g8_cache/residency_map.py",
                    "scripts/run_g2_observer_probe.sh", "tools/g11_scale/run.py",
                    "tools/g11_scale/protocol.py", "tools/g11_scale/common.py")},
                frozen_workload=fault_model().WORKLOADS[workload(model)])


def validate_golden(model, run_dir):
    with (MODELS_ROOT/model/"eval/int8_predictions_run1.csv").open() as f:
        reference = [(int(r["sample_id"]), r["image"], int(r["target"]),
                      int(r["prediction"]), float(r["probability"])) for r in csv.DictReader(f)]
    paths = sorted(Path(run_dir).glob("segment_*/g1_5_g5_clean_pass.csv"))
    if not paths:
        paths = [Path(run_dir)/"g1_5_g5_clean_pass.csv"]
    details = []
    for path in paths:
        with path.open() as f:
            actual = [(int(r["image_index"]), r["path"], int(r["label"]),
                       int(r["clean_class"]), float(r["clean_probability"])) for r in csv.DictReader(f)]
        assert len(actual) == len(reference) == 10000
        assert [r[:4] for r in actual] == [r[:4] for r in reference], f"Runner clean classes differ: {path}"
        # G7 prediction_csv clips valid probabilities to [0,1] and prints
        # nine decimals; the C++ CSV prints raw values with nine significant
        # digits (including tolerated softmax roundoff slightly above 1).
        # Normalize only for this cross-export comparison, never raw results.
        error = max(abs(min(1., max(0., a[4])) - b[4]) for a, b in zip(actual, reference))
        assert error <= 1e-9, f"Runner clean probabilities differ beyond CSV precision: {path}: {error}"
        details.append(dict(path=str(path), sha256=sha(path), images=10000,
                            classes_identical=True, max_clamped_probability_csv_error=error))
    atomic(ROOT/"validation"/f"{model}_{Path(run_dir).name}_clean.json", dict(
        status="CLEAN_BASELINE_VERIFIED", checks=details,
        probability_comparison="G7 [0,1] clipping and 1e-9 CSV rounding tolerance only"))
    return {str(path): sha(path) for path in paths}
