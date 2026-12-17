#!/usr/bin/env python3
"""Read-only progress for model preparation and the separate formal campaign."""
import csv
import json
from pathlib import Path
import time

from common import ROOT, MODELS, MODELS_ROOT, workload


def main():
    for model, (label, _) in MODELS.items():
        directory = MODELS_ROOT / model
        ready = ROOT / "readiness" / f"{model}.json"
        stages = [p.stem.removeprefix("prepared_") for p in sorted(directory.glob("prepared_*.json"))]
        print(f"{label}: preparation={','.join(stages)}; ready={ready.exists()}")
        clean = directory / "eval/clean_summary.json"
        if clean.exists():
            data = json.loads(clean.read_text())
            print(f"  clean FP32={100*data['fp32']['top1_accuracy']:.2f}% INT8={100*data['int8']['top1_accuracy']:.2f}%")
        for phase in ("evidence", "checkpoints", "formal"):
            for run in sorted((ROOT / phase / model).glob("run_*")):
                summary = run / "summary.json"
                if summary.exists():
                    data = json.loads(summary.read_text())
                    if data.get("workload") != workload(model):
                        continue
                    print(f"  {phase}/{data.get('level')}: {data.get('status')} "
                          f"completed={data.get('trials_completed',0)} "
                          f"process_fatal={data.get('process_fatal_count',0)} "
                          f"requested={data.get('trials_requested',0)}")
                else:
                    count = 0
                    newest = 0
                    for path in run.glob("segment_*/g1_5_g5_trial_result.csv"):
                        with path.open() as f:
                            count += sum(1 for _ in csv.DictReader(f))
                        newest = max(newest, path.stat().st_mtime)
                    age = f"last trial CSV update {time.time()-newest:.0f}s ago" if newest else "awaiting trial records"
                    print(f"  {phase}/{run.name}: no final summary; finished rows={count}; {age}")


if __name__ == "__main__":
    main()
