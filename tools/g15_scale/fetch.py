"""Fetch immutable timm safetensors or validate manual uploads. No GPU use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "artifacts/g15_scale"
MANIFEST = json.loads((HERE / "weights.json").read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source(model):
    return ROOT / "downloads" / (MANIFEST[model]["checkpoint"] + ".safetensors")


def verify(model, path):
    spec = MANIFEST[model]
    if path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
        raise ValueError(f"Size or SHA256 mismatch: {path}")


def fetch(model, online):
    spec = MANIFEST[model]
    target = source(model)
    if not target.exists():
        cache = (Path.home() / ".cache/huggingface/hub" / ("models--timm--" + spec["checkpoint"])
                 / "blobs" / spec["sha256"])
        part = target.with_suffix(".part")
        if cache.is_file():
            verify(model, cache)
            shutil.copyfile(cache, part)
        elif online:
            url = f"https://huggingface.co/timm/{spec['checkpoint']}/resolve/{spec['revision']}/model.safetensors"
            print("Downloading", model, flush=True)
            subprocess.run(["curl", "--proto", "=https", "-fsSL", "--connect-timeout", "15",
                            "--speed-limit", "1024", "--speed-time", "60", "--retry", "3",
                            "--max-time", "1200", "-C", "-", "-o", str(part), url], check=True)
        else:
            raise FileNotFoundError(target)
        verify(model, part)
        part.replace(target)
    verify(model, target)
    print("SHA256 OK", target.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    (ROOT / "downloads").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch, model, args.download) for model in MANIFEST]
        for job in jobs:
            job.result()
