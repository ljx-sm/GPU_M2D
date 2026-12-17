"""Preserve and retry only proven pre-injection GPU co-tenancy rejections."""
from pathlib import Path

from common import atomic_json, logged, read_json, require, sha
from storage import prepare_gpu_output, commit_gpu_output


def idle_rejection_before_injection(summary: dict, text: str) -> bool:
    failures = summary.get("failures", [])
    return (summary.get("status") == "FAIL_CLOSED" and summary.get("trials_requested") == 1 and
        summary.get("lost_event_count") == 0 and bool(failures) and
        all("G8 idle rule: residency pass not on an idle GPU" in f and
            "other compute app(s) on the GPU:" in f for f in failures) and
        "event=RUNTIME_BEGIN," in text and "event=CAMPAIGN_GATE_WAIT," in text and
        "event=TRIAL_BEGIN," not in text and "event=CAMPAIGN_WORK_BEGIN," not in text)


def execute_on_idle_gpu(command: list[str], gpu_root: Path, console: Path,
                        storage_root: Path | None = None) -> None:
    while True:
        summaries = list(gpu_root.glob("run_*/summary.json"))
        if not summaries:
            require(not list(gpu_root.glob("run_*")),
                    f"Incomplete GPU attempt without summary under {gpu_root}; "
                    f"inspect {console} before any retry")
            if storage_root:
                prepare_gpu_output(storage_root, gpu_root)
            code = logged(command, console, None)
            summaries = list(gpu_root.glob("run_*/summary.json"))
            require(bool(summaries), f"GPU controller exited {code} without a summary; see {console}")
        require(len(summaries) == 1,
                f"Expected one GPU summary under {gpu_root}, found {len(summaries)}; see {console}")
        summary_path = summaries[0]
        summary = read_json(summary_path)
        text = "\n".join(p.read_text(errors="replace") for p in summary_path.parent.rglob("harness.log"))
        if storage_root:
            commit_gpu_output(storage_root, gpu_root)
        if not idle_rejection_before_injection(summary, text):
            return
        archive_root = gpu_root.parent / "environment_rejected"
        archive_root.mkdir(exist_ok=True)
        attempt = archive_root / f"attempt_{len(list(archive_root.glob('attempt_*'))):03d}"
        attempt.mkdir()
        relative = summary_path.relative_to(gpu_root)
        gpu_root.rename(attempt / "gpu")
        if console.exists():
            console.rename(attempt / console.name)
        archived = attempt / "gpu" / relative
        atomic_json(attempt / "rejection.json", dict(
            status="ENVIRONMENT_REJECTED_BEFORE_GPU_INJECTION", scientific_outcome_counted=False,
            old_prefix=str(gpu_root), archived_prefix=str(attempt / "gpu"),
            summary=str(archived), summary_sha256=sha(archived),
            candidate_sha256=summary["engine_sha256"], gpu_seed=summary["seed"]))
        print(f"Preserved pre-injection co-tenancy rejection: {attempt}; retrying same candidate/seed", flush=True)
