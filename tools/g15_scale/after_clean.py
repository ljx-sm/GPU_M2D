"""One-shot handoff from the clean queue to G11 diagnostics. No formal trials."""
import fcntl
import subprocess
import sys
import time
from clean import HERE, PROJECT, ROOT, write, MODELS, MANIFEST
from report import report


def main():
    with (ROOT / "handoff.lock").open("a") as unique:
        fcntl.flock(unique, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Waiting for clean preparation to finish", flush=True)
        with (ROOT / "clean.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
        for model in MANIFEST:
            if not (MODELS/model/"prepared_baseline.json").is_file():
                raise SystemExit(f"Baseline missing for {model}. No diagnostics launched.")
        rows = report()
        if any(r["status"] != "verified" for r in rows):
            raise SystemExit("Inspect baselines.csv before running diagnostics.")
        for phase in ("--bootstrap-only", "--prepare-only"):
            print(time.strftime("%F %T"), phase, flush=True)
            subprocess.run([sys.executable, "-u", "-B", str(HERE/"campaign.py"), phase],
                           cwd=PROJECT, check=True)
        write(ROOT/"handoff.json", dict(status="READY_FOR_FORMAL", formal_started=False,
                                       models=list(MANIFEST), completed=time.time()))
        print("All diagnostic checks passed. Formal trials have not started.", flush=True)


if __name__ == "__main__":
    main()
