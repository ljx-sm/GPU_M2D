"""Recompute clean Top-1 and export Fig. 9 extension progress from verified rows."""
import csv
import io
import json
import os
import math
from pathlib import Path
from clean import ROOT, MODELS, MANIFEST, OUTPUTS, SPLITS, g11, sha, source, verify, write


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_predictions(path, info):
    require(sha(path) == info["predictions_sha256"], f"Changed predictions {path}")
    with path.open() as f, g11.EVAL_CSV.open() as ref:
        correct = count = 0
        for i, (row, expected) in enumerate(zip(csv.DictReader(f), csv.DictReader(ref), strict=True)):
            require(int(row["sample_id"]) == i and row["image"] == expected["path"]
                    and row["target"] == expected["label"], f"Evaluation set mismatch {path}:{i}")
            predicted = int(row["prediction"])
            require(row["valid"] == "1" and 0 <= predicted < 1000 and 0 <= float(row["probability"]) <= 1,
                    f"Invalid prediction {path}:{i}")
            hit = predicted == int(row["target"])
            require(int(row["correct"]) == hit, f"Incorrect label comparison {path}:{i}")
            correct += int(hit)
            count += 1
    require(count == 10000 and math.isclose(correct / count, info["top1_accuracy"], abs_tol=1e-12),
            f"Top-1 disagreement {path}")
    return correct / 100


def audit(name):
    spec = MANIFEST[name]
    directory = MODELS / name
    verify(name, source(name))
    for step, files in OUTPUTS.items():
        marker = json.loads((directory / f"prepared_{step}.json").read_text())
        require(marker["source"] == spec and marker["outputs_sha256"] == {f:sha(directory/f) for f in files},
                f"Checkpoint or prepared files changed for {name}/{step}")
    read = lambda f: json.loads((directory / f).read_text())
    clean = read("eval/clean_summary.json")
    build = read("engine_summary.json")
    ident = read("identity.json")
    cal = read("calib_canonical.json")
    require(ident["source_sha256"] == spec["sha256"] and ident["source_load_strict"], "Invalid source")
    require(clean["status"] == build["status"] == "PASS" and clean["images"] == 10000
            and clean["int8"]["repeated_identical"] is True, "Incomplete baseline")
    require(build["software"]["tensorrt"] == "8.6.1" and build["precision"] == "int8_ptq_explicit_qdq"
            and build["engine_sha256"] == clean["int8"]["engine_sha256"] == sha(directory/"clean.engine")
            and build["onnx_sha256"] == sha(directory/"model_qdq.onnx"), "Engine mismatch")
    require(sha(g11.EVAL_CSV) == clean["evaluation_manifest_sha256"] == SPLITS[g11.EVAL_CSV][1]
            and sha(g11.CALIB_CSV) == SPLITS[g11.CALIB_CSV][1]
            and cal["calibration_manifest"] == str(g11.CALIB_CSV)
            and build["calibration"]["npy_sha256"] == cal["npy_sha256"] == sha(directory/"calib_canonical.npy")
            and cal["images"] == 1000 and cal["shape"] == [1000,3,224,224], "Split/calibration mismatch")
    require(all(clean["preprocessing"][k] == build["preprocessing"][k] == cal[k]
                for k in ("mean","std","resize_scale","interpolation"))
            and clean["preprocessing"]["input_size"] == [3,224,224], "Preprocessing mismatch")
    fp = check_predictions(directory / "eval/fp32_predictions.csv", clean["fp32"])
    trt = check_predictions(directory / "eval/int8_predictions_run1.csv", clean["int8"])
    loss = round(fp-trt, 2)
    require(abs(loss - clean["quantization_loss_pp"]) < 1e-8, "Loss mismatch")
    return dict(fp32_top1_pct=fp, int8_top1_pct=trt, loss_pp=loss,
                int8_repeat_identical=True, engine_sha256=build["engine_sha256"])


def report():
    rows = []
    for name, spec in MANIFEST.items():
        folder = MODELS / name
        row = dict(model=spec["display"], checkpoint=spec["checkpoint"], status="awaiting weights",
                   fp32_mb="", int8_engine_mb="", fp32_top1_pct="", int8_top1_pct="", loss_pp="",
                   int8_repeat_identical="", engine_sha256="")
        if source(name).is_file():
            row["status"] = "downloaded"
        for step in OUTPUTS:
            if not (folder / f"prepared_{step}.json").is_file():
                break
            row["status"] = step
            if step == "import":
                row["fp32_mb"] = round((folder/"weights.pth").stat().st_size/1e6, 3)
            if step == "build":
                row["int8_engine_mb"] = round((folder/"clean.engine").stat().st_size/1e6, 3)
            if step == "baseline":
                row.update(audit(name))
                row["status"] = "verified"
        rows.append(row)
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"baselines.csv.{os.getpid()}.tmp"
    tmp.write_text(stream.getvalue())
    tmp.replace(out / "baselines.csv")
    tmp = out / f"baselines.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(rows, indent=2, sort_keys=True)+"\n")
    tmp.replace(out / "baselines.json")
    print(stream.getvalue(), end="")
    return rows


if __name__ == "__main__":
    report()
