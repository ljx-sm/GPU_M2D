#!/usr/bin/env python3
"""Prepare and optionally install an additive user-cron backstop for G10."""
import argparse
from pathlib import Path
import shlex
import subprocess
import time

from common import DEFAULT_ROOT, PROJECT, atomic_json, require, sha
from supervisor import initialize

BEGIN = "# BEGIN GPU_M2D_G10_SUPERVISOR"
END = "# END GPU_M2D_G10_SUPERVISOR"


def cron_text(previous, root):
    require(previous.count(BEGIN) == previous.count(END) <= 1, "Ambiguous existing supervisor cron block")
    if BEGIN in previous:
        first, remaining = previous.split(BEGIN, 1)
        _, last = remaining.split(END, 1)
        previous = first + last.lstrip("\n")
    command = shlex.join(["/usr/bin/env", "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONDONTWRITEBYTECODE=1", "/usr/bin/python3", "-B", str(PROJECT / "tools/g10_host_gpu/supervisor.py"),
        "--root", str(root), "ensure"])
    command += " >> " + shlex.quote(str(root / "watchdog/cron.log")) + " 2>&1"
    require("%" not in command, "Cron paths containing percent need explicit handling")
    return previous.rstrip("\n") + ("\n\n" if previous.strip() else "") + "\n".join([
        BEGIN, "@reboot " + command, "* * * * * " + command, END, ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--install", action="store_true", help="Install the prepared additive user crontab")
    args = parser.parse_args()
    root = args.root.resolve()
    initialize(root)
    current = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    require(current.returncode == 0 or (current.returncode == 1 and "no crontab for" in current.stderr),
            f"Cannot safely read existing crontab: {current.stderr}")
    directory = root / "watchdog/installation" / str(time.time_ns())
    directory.mkdir(parents=True)
    (directory / "previous_crontab.txt").write_text(current.stdout)
    prepared = directory / "prepared_crontab.txt"
    prepared.write_text(cron_text(current.stdout, root))
    proof = dict(previous=str(directory / "previous_crontab.txt"), prepared=str(prepared),
                 previous_sha256=sha(directory / "previous_crontab.txt"), prepared_sha256=sha(prepared), installed=False)
    if args.install:
        # This host's crontab truncates filename arguments at 100 characters.
        # Use the short path within the durable experiment root.
        subprocess.run(["crontab", str(prepared.relative_to(root))], cwd=root, check=True)
        installed = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=True)
        require(installed.stdout == prepared.read_text(), "Installed crontab differs from reviewed file")
        proof["installed"] = True
    atomic_json(root / "watchdog/cron_installation.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
