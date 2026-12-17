#!/usr/bin/env python3
"""Rebind checked input-cache headers to the optimized runner, keeping payloads."""
import argparse
import hashlib
from pathlib import Path
import shutil
import struct
import time

from common import DEFAULT_ROOT, MODELS, PROJECT, atomic_json, read_json, require, sha


def cache_key(runner_sha: str, csv_sha: str, count: int, passthrough: list[str]) -> bytes:
    options = dict(zip(passthrough[::2], passthrough[1::2], strict=True))
    digest = hashlib.sha256()
    digest.update(b"gpu-m2d g5 host image cache key v1")
    digest.update(struct.pack(">II", 1, 1))
    digest.update(bytes.fromhex(runner_sha))
    digest.update(bytes.fromhex(csv_sha))
    digest.update(struct.pack(">QQIII", count, 3 * 224 * 224,
        int(options["--preprocess"] == "canonical"), int(options["--resize-scale"]),
        {"bicubic": 2, "bilinear": 1}[options["--interp"]]))
    for name in ("--mean", "--std"):
        for value in options[name].split(","):
            digest.update(struct.pack(">f", float(value)))
    return digest.digest()


def verify_payload(path: Path, key: bytes, count: int) -> dict:
    started = time.monotonic()
    with path.open("rb") as source:
        header = source.read(92)
        require(len(header) == 92 and header[:8] == b"GM2DIMGC" and
                struct.unpack_from("<I", header, 8)[0] == 1 and header[12:44] == key,
                f"Cache header/key mismatch: {path}")
        images, per_image = struct.unpack_from("<QQ", header, 44)
        require(images == count and per_image == 3 * 224 * 224, "Cache shape differs")
        digest, size = hashlib.sha256(), 0
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
            size += len(block)
        require(size == images * per_image * 4 and digest.digest() == header[60:92],
                f"Full cache payload checksum failed: {path}")
    return dict(path=str(path), key_sha256=key.hex(), payload_sha256=digest.hexdigest(),
                payload_bytes=size, full_verification_seconds=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--runner", type=Path, default=PROJECT / "build-g10-perf/gpu_m2d_resnet50_int8_g1_5")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--prepared-file", type=Path)
    args = parser.parse_args()
    root, runner = args.root.resolve(), args.runner.resolve()
    assets = read_json(root / "assets.json")
    reference = root / "performance_optimization/reference"
    manifest = read_json(reference / "manifest.json")
    original_source = (reference / "apps/resnet50_int8_g1_5.cpp").read_text()
    new_source = (PROJECT / "apps/resnet50_int8_g1_5.cpp").read_text()
    for start, end in (("struct PreprocessSpec {", "// ---- G5 campaign host-image cache"),
                       ("Options parse_options(", "std::vector<char> read_binary_file("),
                       ("std::array<unsigned char, 32> image_cache_key(", "// Returns true and fills")):
        old = original_source[original_source.index(start):original_source.index(end)]
        new = new_source[new_source.index(start):new_source.index(end)]
        require(old == new, "Preprocessing or cache-key implementation changed")
    old_runner_sha = sha(Path(assets["models"][MODELS[0]]["runner"]))
    require(old_runner_sha == manifest["original_runner_sha256"], "Original runner was overwritten")
    runner_sha = sha(runner)
    out = root / "performance_optimization"
    cache_dir = args.cache_dir.resolve() if args.cache_dir else out / "image_cache"
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    prepared_file = args.prepared_file.resolve() if args.prepared_file else out / "prepared.json"
    base = dict(runner=str(runner), runner_sha256=runner_sha, original_runner_sha256=old_runner_sha,
        cache_dir=str(cache_dir), assets_sha256=sha(root / "assets.json"),
        inventory_sha256=sha(root / "trial_inventory.jsonl"),
        scientific_parameters_changed=False, cache_payloads_changed=False)
    atomic_json(prepared_file, dict(status="G10_PERFORMANCE_CACHES_PREPARING", caches={}, **base))
    records, verified = {}, {}
    for model in MODELS:
        asset = assets["models"][model]
        count, flags = assets["images_per_trial"], asset["runner_passthrough"]
        old_key = cache_key(old_runner_sha, assets["samples_sha256"], count, flags)
        new_key = cache_key(runner_sha, assets["samples_sha256"], count, flags)
        old_dir = Path(flags[flags.index("--image-cache-dir") + 1])
        original = old_dir / f"g5img_{old_key.hex()[:16]}.bin"
        target = cache_dir / f"g5img_{new_key.hex()[:16]}.bin"
        if target not in verified:
            if not target.exists():
                # Header-only rebinding. The complete copied payload must match
                # the old stored digest; no original cache file is modified.
                with original.open("rb") as source:
                    header = source.read(92)
                require(header[12:44] == old_key, "Original cache key differs")
                temporary = target.with_suffix(".tmp")
                shutil.copyfile(original, temporary)
                with temporary.open("r+b") as destination:
                    destination.seek(12)
                    destination.write(new_key)
                audit = verify_payload(temporary, new_key, count)
                temporary.replace(target)
                verified[target] = dict(audit, path=str(target))
            else:
                verified[target] = verify_payload(target, new_key, count)
        records[model] = dict(original_cache=str(original), original_key_sha256=old_key.hex(),
                              **verified[target])
        atomic_json(prepared_file, dict(status="G10_PERFORMANCE_CACHES_PREPARING", caches=records, **base))
        print(f"{model}: full payload verified, new binary-bound cache ready", flush=True)
    result = dict(status="G10_PERFORMANCE_ASSETS_PREPARED", caches=records, **base)
    atomic_json(prepared_file, result)


if __name__ == "__main__":
    main()
