#!/usr/bin/env python3
"""Export measured Table 1 inputs without editing the paper."""
import csv
import io
import json
from pathlib import Path

from common import MODELS, MODELS_ROOT, PROJECT, ROOT, workload
import protocol as p

ORIGINAL = {
    "resnet50": "ResNet-50", "mobilenetv3_large_100": "MobileNetV3-L",
    "efficientnet_b0": "EfficientNet-B0", "deit_small_patch16_224": "DeiT-S",
    "swin_tiny_patch4_window7_224": "Swin-T", "vit_base_patch16_224": "ViT-B",
}


def cache_measurements(root, key):
    found = []
    for path in sorted(root.glob("run_*/summary.json")):
        s = p.read(path)
        if s.get("workload") != key or s.get("status") != "G5_CAMPAIGN_VERIFIED":
            continue
        if s.get("fault_mode") != "dram_sram" or s.get("g8_cache_rho") != 10:
            continue
        for segment in s.get("segment_details", []):
            c = segment.get("g8_cache") or {}
            if c:
                found.append(dict(level=s["level"], ber=s["g8_cache_ber"] / 10,
                                  r_eff_bits=c["r_eff_bits"], n_cache=c["n_cache"], summary=str(path)))
    return found


def main():
    fm = p.fault_model()
    rows = []
    for model, label in list(ORIGINAL.items()) + [(k, v[0]) for k, v in MODELS.items()]:
        new = model in MODELS
        directory = MODELS_ROOT / model if new else Path("/data1/luojx/g7_models") / model
        clean_path = directory / "eval/clean_summary.json"
        if not clean_path.exists():
            if new:
                raise RuntimeError(f"Clean baseline is not ready: {model}")
            continue
        clean = p.read(clean_path)
        build = p.read(directory / "engine_summary.json")
        assert clean["status"] == build["status"] == "PASS" and clean["images"] == 10000
        assert clean["int8"]["engine_sha256"] == build["engine_sha256"] == p.sha(directory / "clean.engine")
        key = workload(model) if new else "g7v2_imagenet1k_" + model
        entry = fm.WORKLOADS[key]
        levels = [r for r in entry["levels"] if r["ber"] >= 1e-7]
        root = ROOT / "checkpoints" / model if new else PROJECT / "artifacts/g8/rho10/campaign"
        measurements = cache_measurements(root, key)
        low = next((x for x in reversed(measurements) if x["ber"] == 1e-7), None)
        high = next((x for x in reversed(measurements) if abs(x["ber"] - 1e-5) < 1e-15), None)
        row = dict(model=label, family="CNN" if model.startswith(("resnet", "mobilenet", "efficientnet")) else "Transformer",
            new_scale_variant=new,
            fp32_weights_file_bytes=(directory / "weights.pth").stat().st_size,
            fp32_onnx_bytes=(directory / "model.onnx").stat().st_size,
            int8_engine_bytes=(directory / "clean.engine").stat().st_size,
            fp32_top1_percent=round(clean["fp32"]["top1_accuracy"]*100, 4),
            int8_top1_percent=round(clean["int8"]["top1_accuracy"]*100, 4),
            quantization_loss_pp=round(clean["quantization_loss_pp"], 4),
            images=clean["images"], int8_repeat_identical=clean["int8"]["repeated_identical"],
            R_bytes=entry["resident_bytes_nominal"] or "",
            R_eff_L1_bytes=low["r_eff_bits"]/8 if low else "",
            B_L1=levels[0]["bits"] if entry["resident_bytes_nominal"] else "",
            B_L7=levels[-1]["bits"] if entry["resident_bytes_nominal"] else "",
            n_cache_L1=low["n_cache"] if low else "", n_cache_L7=high["n_cache"] if high else "",
            engine_sha256=build["engine_sha256"], clean_summary=str(clean_path))
        rows.append(row)
    out = ROOT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    csv_out = io.StringIO()
    writer = csv.DictWriter(csv_out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (out / "table1_models.csv").write_text(csv_out.getvalue())
    headers = ["Model", "FP32 weights (MB)", "FP32 ONNX (MB)", "INT8 engine (MB)", "FP32 Top-1", "INT8 Top-1", "Loss (pp)", "R (MB)", "R_eff at L1 (MB)"]
    lines = ["# Measured model-scale preparation results", "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"]*len(headers)) + " |"]
    for r in rows:
        cells = [r["model"], f'{r["fp32_weights_file_bytes"]/1e6:.3f}', f'{r["fp32_onnx_bytes"]/1e6:.3f}',
                 f'{r["int8_engine_bytes"]/1e6:.3f}', f'{r["fp32_top1_percent"]:.2f}%',
                 f'{r["int8_top1_percent"]:.2f}%', f'{r["quantization_loss_pp"]:.2f}',
                 f'{r["R_bytes"]/1e6:.3f}' if r["R_bytes"] else "pending",
                 f'{r["R_eff_L1_bytes"]/1e6:.3f}' if r["R_eff_L1_bytes"] else "pending"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "MB means 1,000,000 bytes. FP32 baseline uses the original timm model; INT8 uses TensorRT 8.6.1 explicit per-channel Q/DQ, including the classifier head.",
              "", "FP32 serialized weights and FP32 ONNX are both reported so the table's file-size definition can be explicit. Engine file size is distinct from runtime injection surface R.",
              "", "R_eff and cache flip counts are process-specific measurements; the L1 checkpoint is a reference, not a reusable residency map. Each formal process remeasures its own residency.",
              "", "The new four models use the full measured injection surface. Original MobileNet retains its historical scoped surface. No paper files were modified."]
    (out / "table1_models.md").write_text("\n".join(lines)+"\n")
    p.atomic(out / "table1_models.json", rows)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
