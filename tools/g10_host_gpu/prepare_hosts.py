#!/usr/bin/env python3
"""Prepare independent Host candidates with bounded CPU concurrency; no GPU calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import DEFAULT_ROOT, MODELS, require
from host import HostSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 8), default=list(range(1, 8)))
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    require(1 <= args.trials <= 100 and 1 <= args.workers <= 8, "Invalid trial/worker count")
    for model in args.models:
        sampler = HostSampler(args.root.resolve(), model)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(sampler.prepare_trial, sampler.asset["levels"][number - 1], i):
                       (number, i) for number in args.levels for i in range(args.trials)}
            for future in as_completed(futures):
                number, index = futures[future]
                result = future.result()
                print(f"{model} L{number} t{index:03d}: {result['status']}", flush=True)
        sampler.connection.close()


if __name__ == "__main__":
    main()
