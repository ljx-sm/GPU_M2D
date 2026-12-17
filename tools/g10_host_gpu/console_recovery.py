#!/usr/bin/env python3
"""Mirror a tmux pane while the original G10 controller remains alive.

This optional maintenance helper does not participate in trial execution or
scientific outcome classification. Place its output on the local scratch disk
so that a full shared result volume cannot disable the console log again.
"""
import argparse
import json
import os
from pathlib import Path
import select
import time


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller-pid", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ready-file", required=True, type=Path)
    args = parser.parse_args()
    if args.controller_pid <= 1:
        parser.error("Expected an existing G10 controller PID")
    if not args.output.is_file() or args.output.is_symlink():
        parser.error("Prepare a regular scratch log before attaching the pane")
    with args.output.open("ab", buffering=0) as output:
        args.ready_file.write_text(json.dumps({
            "logger_pid": os.getpid(), "controller_pid": args.controller_pid,
            "output": str(args.output), "attached_unix": time.time(),
        }, indent=2) + "\n")
        output.write(b"\n# G10 live tmux console mirror attached.\n")
        while True:
            readable, _, _ = select.select([0], [], [], 2)
            if readable:
                data = os.read(0, 65536)
                if not data:
                    break
                output.write(data)
            elif not alive(args.controller_pid):
                break
        output.flush()
        os.fsync(output.fileno())


if __name__ == "__main__":
    main()
