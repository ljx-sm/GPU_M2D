"""Refresh clean baseline reports on completed stages until the driver exits."""
import fcntl
import time
import traceback
from clean import ROOT, MODELS, MANIFEST, OUTPUTS
from report import report


def watch():
    previous = None
    with (ROOT/"clean.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock, fcntl.LOCK_UN)
                finished = True
            except BlockingIOError:
                finished = False
            current = tuple((name, step) for name in MANIFEST for step in OUTPUTS
                            if (MODELS/name/f"prepared_{step}.json").exists())
            if current != previous or finished:
                try:
                    report()
                except Exception:
                    traceback.print_exc()
                    if finished:
                        raise
                previous = current
            if finished:
                return
            time.sleep(30)


if __name__ == "__main__":
    watch()
