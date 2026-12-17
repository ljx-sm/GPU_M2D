"""Sample shared-memory SBU source sites from a validated exposure trace."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

from scoped_exposure import SRAM_BERS


def source_draws(binary, table, trace, draws):
    with tempfile.NamedTemporaryFile(mode="w") as request:
        for rank, position, bit, ordinal in sorted(draws):
            request.write(f"{rank}\t{position}\t{bit}\t{ordinal}\n")
        request.flush()
        with subprocess.Popen(["zstd", "-q", "-dc", trace], stdout=subprocess.PIPE) as decoder:
            with subprocess.Popen([binary, table, request.name], stdin=decoder.stdout, text=True,
                                  stdout=subprocess.PIPE) as replay:
                decoder.stdout.close()
                output, _ = replay.communicate()
                if replay.returncode or decoder.wait():
                    raise ValueError("source-draw replay failed")
    results = {}
    for row in output.splitlines():
        if not row.startswith("F\t"):
            continue
        ordinal, rank, sm, cta, byte, bit, first, tick, end, last_reader = map(int, row.split()[1:])
        if ordinal in results or not first <= tick < end:
            raise ValueError("invalid sampled shared-memory lifetime")
        results[ordinal] = dict(launch=rank, sm=sm, cta=cta, shared_byte=byte, bit=bit,
                                residence_start_tick=first, source_tick=tick, residence_end_tick=end,
                                last_reader_tick=last_reader, visible_in_trace=last_reader > tick)
    if set(results) != set(range(len(draws))):
        raise ValueError("sample count does not match the requested draws")
    return list(results[k] for k in range(len(draws)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="per-model profile containing validated exposure.json")
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", type=int, choices=range(5), default=0)
    parser.add_argument("--ber", type=float, choices=SRAM_BERS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    report = json.loads((args.profile / "exposure.json").read_text())
    image = report["images"][args.image]
    if image["image"] != args.image:
        raise ValueError("unexpected image index in profile")
    expected = round(args.ber * image["confirmed_bits"])
    candidates = [(int(k), r) for k, r in image["by_launch"].items() if r["confirmed_bits"]]
    weights = [r["confirmed_bits"] for _, r in candidates]
    rng = random.Random(args.seed)
    sites = []
    used = set()
    for _ in range(8):
        if len(sites) == expected:
            break
        draw_count = expected - len(sites)
        draws = [(rank, rng.randrange(r["confirmed_byte_ticks"]), rng.randrange(8), ordinal)
                 for ordinal, (rank, r) in enumerate(rng.choices(candidates, weights=weights, k=draw_count))]
        for site in source_draws(args.replay.resolve(), args.profile / "launch_table.tsv",
                                 args.profile / f"trace.{args.image}.bin.zst", draws):
            identity = tuple(site[key] for key in ("launch", "cta", "shared_byte", "bit", "residence_start_tick"))
            if identity not in used:
                used.add(identity)
                sites.append(site)
    if len(sites) != expected:
        raise ValueError("could not sample the requested number of distinct live bits")
    record = dict(model=report["model"], image=args.image, sram_ber=args.ber, seed=args.seed,
                  exposure_bits=image["confirmed_bits"], expected_sources=expected,
                  visible_in_reference=sum(site["visible_in_trace"] for site in sites),
                  sources=sites)
    with args.output.open("x") as output:
        json.dump(record, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
