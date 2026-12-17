#!/usr/bin/env python3
"""Resumable clean preparation only; never starts a formal fault campaign."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from common import MODELS, MODELS_ROOT, ROOT, PROJECT, PYTHON, MODELOPT_PYTHON, environment

STAGES = ("import", "export", "calibration", "quantize", "build", "baseline")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--device", type=int, choices=(0, 1, 2), default=0)
    a = p.parse_args()
    logs = ROOT / "prep_logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = environment(a.device)
    for model in a.models:
        for stage in a.stages:
            marker = MODELS_ROOT / model / f"prepared_{stage}.json"
            if marker.exists():
                print(f"{model} {stage}: already prepared", flush=True)
                continue
            python = MODELOPT_PYTHON if stage == "quantize" else PYTHON
            cmd = [str(python), "-B", str(Path(__file__).with_name("stage.py")), stage, model,
                   "--device", str(a.device)]
            print(f"{model} {stage}: START", flush=True)
            started = time.time()
            log = logs / f"{model}_{stage}.log"
            with log.open("a") as output:
                output.write(f"\nSTART {time.strftime('%F %T')} {cmd!r}\n")
                output.flush()
                result = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=output, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"{model} {stage}: FAILED ({result.returncode}); see {log}")
            # stage.py records the actual executor and hashes while holding
            # its model lock; a second controller must not overwrite it.
            if not marker.exists():
                marker.write_text(json.dumps(dict(stage=stage, model=model, device=a.device,
                                                  elapsed_seconds=time.time()-started, log=str(log)), indent=2)+"\n")
            print(f"{model} {stage}: PASS ({time.time()-started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
