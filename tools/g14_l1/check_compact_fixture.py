"""Check compact timed delivery against a tiny CUDA load/bypass fixture."""
import os
from pathlib import Path
import subprocess
import tempfile
import time

from model import LOAD, read_trace
from prepare_sparse import compact_plan


def main():
    project = Path(__file__).resolve().parents[2]
    base = project / "artifacts/g14_l1"
    library = base / "staging/m2d_l1.so"
    exe = base / "staging/m2d_l1_timed_fixture"
    work = Path(tempfile.mkdtemp(prefix="compact_fixture.", dir=base / "checkpoints"))
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, M2D_L1_GPU0_UUID=uuid,
               LD_PRELOAD=str(library), M2D_L1_CLOCK_AFTER_LOAD="1",
               M2D_L1_MAX_RECORDS="128", M2D_L1_MAX_THREADS="64",
               M2D_L1_OPCODE_POLICY=str(project / "tools/g14_l1/fixture_opcodes.txt"))
    trace, plan, log = (work / name for name in ("trace.bin", "one.l1plan", "fixture.log"))
    print(work, flush=True)
    with log.open("w") as output, subprocess.Popen(
        [str(exe), str(trace), "--timed"], env=env, stdin=subprocess.PIPE, stdout=output,
        stderr=subprocess.STDOUT, text=True,
    ) as child:
        try:
            deadline = time.monotonic() + 15
            while child.poll() is None and "capture ready" not in log.read_text():
                if time.monotonic() >= deadline:
                    raise TimeoutError("compact fixture capture timed out")
                time.sleep(0.1)
            if child.poll() is None:
                reads = [a for a in read_trace(trace) if a.kind == LOAD]
                if len(reads) != 2 or reads[0].address != reads[1].address or reads[0].sm != reads[1].sm:
                    raise ValueError("expected two same-SM reads of the same word")
                a = reads[0]
                compact_plan(plan, dict(base=a.address // 32 * 32, address=a.address,
                                        sm=a.sm, launch=a.launch, delay_ticks=1, bit=3,
                                        reference_readers=2), (32, 64, 16))
                child.communicate(f"{plan} 8\n", timeout=15)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    trace_log = log.read_text()
    print(trace_log)
    if child.returncode or "M2D_L1_FIXTURE_PASS" not in trace_log or "changed_loads=1" not in trace_log:
        raise SystemExit(f"Compact timed fixture failed. See {log}")


if __name__ == "__main__":
    main()
