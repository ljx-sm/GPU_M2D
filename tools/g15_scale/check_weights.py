"""CPU-only compatibility check at the fixed Fig. 9 input resolution."""
import argparse
import csv
import gc
import time
import torch
from safetensors.torch import load_file
import timm
from timm.models.swin_transformer import checkpoint_filter_fn
from clean import MANIFEST, ROOT, g11, source, verify, write
from build_g7_int8_engine import INTERPOLATION_CV, preprocess_image
import numpy as np


def check(name, image):
    spec = MANIFEST[name]
    verify(name, source(name))
    model = timm.create_model(spec["checkpoint"], pretrained=False).cpu().float().eval()
    state = load_file(str(source(name)), device="cpu")
    if name.startswith("swin_"):
        state = checkpoint_filter_fn(state, model)
    model.load_state_dict(state, strict=True)
    cfg = model.pretrained_cfg
    mean, std = [np.array(cfg[k], dtype=np.float32).reshape(1,1,3) for k in ("mean", "std")]
    x = preprocess_image(image, mean, std, INTERPOLATION_CV[cfg["interpolation"]], int(224 // cfg["crop_pct"]))
    with torch.inference_mode():
        y = model(torch.from_numpy(x))
        if tuple(y.shape) != (1,1000) or not torch.isfinite(y).all():
            raise ValueError(f"Output contract failure for {name}")
    return dict(model=name, checkpoint=spec["checkpoint"], sha256=spec["sha256"],
                parameters=sum(p.numel() for p in model.parameters()), strict_load=True,
                configured_input=cfg["input_size"], tested_input=list(x.shape),
                output_shape=list(y.shape), all_finite=True, calibration_sample=image,
                sample_prediction=int(y.argmax()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with g11.CALIB_CSV.open() as file:
        image = next(csv.DictReader(file))["path"]
    rows = []
    for name in sorted(MANIFEST, key=lambda n: not source(n).exists()):
        until = time.monotonic()+1200
        while args.wait and not source(name).exists() and time.monotonic()<until:
            time.sleep(5)
        row = check(name, image)
        rows.append(row)
        print(name, row["parameters"], row["tested_input"], row["output_shape"], flush=True)
        write(ROOT / "weight_checks.json", rows)
        gc.collect()
