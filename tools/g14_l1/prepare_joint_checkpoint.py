"""Supply one auditable L1 checkpoint plan at the existing G5 campaign gate."""
import argparse
from pathlib import Path

from check_resnet50_replay import one_bit_plan
from model import read_trace, write_zero_delivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("zero", "timed", "early"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    trace = args.work / "l1_reference.bin"
    if args.mode == "zero":
        if write_zero_delivery(args.work / "trial_0.l1plan", trace) != {2}:
            raise ValueError("reference exceeds the initial-convolution scope")
    else:
        accesses = read_trace(trace)
        if {row.launch for row in accesses} != {2}:
            raise ValueError("reference exceeds the initial-convolution scope")
        one_bit_plan(args.work, accesses, timed=True, registry_name="g1_5_allocations.csv",
                     early=args.mode == "early")


if __name__ == "__main__":
    main()
