#!/usr/bin/env python3
"""Keep G10 alive using fixed recovery rules, durable evidence and singleton locks."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import threading
import time
import traceback

from common import DEFAULT_ROOT, MODELS, PROJECT, atomic_json, library_environment, read_json, require, sha
from storage import RESULT_RESERVE, spool_target
from late_timeout import CleanupPending
from execution_scope import active_models

FROZEN_FILES = ("assets.json", "trial_inventory.jsonl", "preparation.json", "runtime_optimization.json",
                "performance_optimization/prepared_perf2.json")
SESSION = "g10_watchdog"


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def scan_results(root):
    """Validate identities before deciding that a model can be skipped."""
    assets = read_json(root / "assets.json")
    hashes, counts = {}, dict.fromkeys(MODELS, 0)
    for model in MODELS:
        for number in range(1, 8):
            seen = set()
            for path in (root / "trials" / model / f"L{number}").glob("t*/result.json"):
                result = read_json(path)
                index = result.get("trial_index")
                require(type(index) is int and 0 <= index < 100 and index not in seen and
                        path.parent.name == f"t{index:03d}" and result["model"] == model and
                        result["level"] == assets["models"][model]["levels"][number - 1] and
                        result["status"] in ("JOINT_TRIAL_VERIFIED", "PROTOCOL_UNRESOLVED"),
                        f"Invalid or duplicate published identity: {path}")
                seen.add(index)
                hashes[str(path)] = sha(path)
                counts[model] += 1
    return hashes, counts


def protected_update(previous, current):
    for file, digest in previous.items():
        require(current.get(file) == digest, f"Published result changed or disappeared: {file}")
    return {**previous, **current}


def initialize(root):
    directory = root / "watchdog"
    directory.mkdir(exist_ok=True)
    with exclusive(directory / "initialization.lock"):
        if (directory / "baseline.json").exists():
            verify_baseline(root)
            return
        hashes, counts = scan_results(root)
        # Bind both the production tools and the supervisor to reviewed code.
        code = list((PROJECT / "tools/g10_host_gpu").glob("*.py"))
        code += [PROJECT / "tools/g5_faultinj/run_g5_campaign.py", PROJECT / "scripts/run_g2_observer_probe.sh"]
        runtime = read_json(root / "runtime_optimization.json")
        code += [Path(runtime["runner"])]
        baseline = dict(created_wall_time_ns=time.time_ns(), initial_boot_id=boot_id(), device=0,
            device_uuid="GPU-073312bc-2ac3-6a27-5cab-99c057a7758a",
            frozen_sha256={name: sha(root / name) for name in FROZEN_FILES},
            code_sha256={str(p): sha(p) for p in code}, initial_result_sha256=hashes,
            initial_model_counts=counts, images_per_trial=10000, trials_per_level=100,
            automatic_recovery_limit_per_identity=1)
        atomic_json(directory / "baseline.json", baseline)
        atomic_json(directory / "published_hashes.json", hashes)


def verify_baseline(root):
    baseline = read_json(root / "watchdog/baseline.json")
    for name, digest in baseline["frozen_sha256"].items():
        require(sha(root / name) == digest, f"Frozen configuration changed: {name}")
    for file, digest in baseline["code_sha256"].items():
        require(sha(Path(file)) == digest, f"Reviewed executable/source changed: {file}")
    return baseline


def update_ledger(root):
    path = root / "watchdog/published_hashes.json"
    previous = read_json(path)
    current, counts = scan_results(root)
    merged = protected_update(previous, current)
    for file in set(current) - set(previous):
        for evidence, digest in read_json(Path(file))["evidence_sha256"].items():
            require(sha(Path(evidence)) == digest, f"New result evidence failed checksum: {evidence}")
    if merged != previous:
        atomic_json(path, merged)
    return counts


def gpu_state(device=0):
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", str(device), "--query-gpu=uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15)
        apps = subprocess.run(["nvidia-smi", "-i", str(device),
                              "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
    except (subprocess.TimeoutExpired, OSError) as error:
        return dict(available=False, error=str(error))
    if uuid.returncode or apps.returncode:
        return dict(available=False, error=uuid.stderr + apps.stderr)
    actual = uuid.stdout.strip()
    return dict(available=True, uuid=actual,
                apps=[line for line in apps.stdout.splitlines() if line.split(",")[0].strip() == actual])


def orphan_workers(root, proc=Path("/proc")):
    """Do not overwrite candidates/plans while an orphaned project worker is alive."""
    direct = {str(PROJECT / "tools/g10_host_gpu" / name) for name in
              ("run.py", "prepare_hosts.py", "root_host_dram.py", "diagnose_l2_quality.py", "diagnose_repeat.py")}
    scoped = {str(PROJECT / "tools/g5_faultinj/run_g5_campaign.py"),
              str(read_json(root / "runtime_optimization.json")["runner"])}
    result = []
    for directory in proc.glob("[0-9]*"):
        if int(directory.name) == os.getpid():
            continue
        try:
            args = directory.joinpath("cmdline").read_bytes().decode(errors="replace").split("\0")
            related = any(arg == str(root) or arg.startswith(str(root) + "/") for arg in args)
            known = any(arg in direct for arg in args) or (related and (any(arg in scoped for arg in args) or
                    any(Path(arg).name == "stage11_trial" for arg in args if arg)))
            if known:
                result.append(dict(pid=int(directory.name), worker=next((Path(a).name for a in args
                    if a in direct or a in scoped or Path(a).name == "stage11_trial"), "project-worker")))
        except (OSError, ValueError):
            continue  # Processes may exit while /proc is being read.
    return result


class Supervisor:
    def __init__(self, root, interval=30):
        self.root, self.directory, self.interval = root, root / "watchdog", interval
        self.child = None
        self.output_thread = None
        self.last_status = None
        self.stop_audit = threading.Event()
        self.counts = {}

    def status(self, state, **details):
        value = dict(state=state, updated_wall_time_ns=time.time_ns(), supervisor_pid=os.getpid(),
            boot_id=boot_id(), controller_pid=self.child.pid if self.child and self.child.poll() is None else None,
            model_counts=self.counts, project_free_gib=round(shutil.disk_usage(self.root).free / 2**30, 2), **details)
        progress = self.root / "progress.json"
        if progress.exists():
            value["last_published_trial"] = read_json(progress)
        atomic_json(self.directory / "status.json", value)
        signature = (state, json.dumps(details, sort_keys=True),
                     json.dumps(value.get("last_published_trial"), sort_keys=True))
        if signature != self.last_status:
            with (self.directory / "events.jsonl").open("a", buffering=1) as out:
                out.write(json.dumps(value) + "\n")
            print(f"G10_SUPERVISOR {state}: {details}; progress={value.get('last_published_trial')}", flush=True)
            self.last_status = signature

    def audit(self):
        with (self.directory / "gpu_occupancy.jsonl").open("a", buffering=1) as out:
            while not self.stop_audit.is_set():
                frame = dict(start_wall_time_ns=time.time_ns())
                try:
                    frame.update(gpu_state())
                except Exception as error:
                    frame.update(available=False, error=str(error))
                frame["end_wall_time_ns"] = time.time_ns()
                out.write(json.dumps(frame) + "\n")
                self.stop_audit.wait(5)

    def stream(self, child, offset):
        # The controller owns a regular durable stdout file, never this reader's
        # pipe or terminal. Losing the supervisor cannot interrupt GPU work.
        with (self.root / "formal.log").open("rb") as log:
            log.seek(offset)
            while True:
                line = log.readline()
                if line:
                    try:
                        sys.stdout.buffer.write(line)
                        sys.stdout.buffer.flush()
                    except OSError:
                        return
                elif child.poll() is not None:
                    return
                else:
                    time.sleep(0.5)

    def start(self, models):
        command = [sys.executable, "-B", str(PROJECT / "tools/g10_host_gpu/run.py"),
                   "--root", str(self.root), "--device", "0", "--host-workers", "8", "--models", *models]
        record = dict(command=command, boot_id=boot_id(), started_wall_time_ns=time.time_ns())
        # Write boot provenance before launching anything that can inject faults.
        atomic_json(self.directory / "controller.json", record)
        with (self.root / "formal.log").open("ab", buffering=0) as log:
            offset = log.tell()
            self.child = subprocess.Popen(command, cwd=PROJECT, env=library_environment(),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record["pid"] = self.child.pid
        atomic_json(self.directory / "controller.json", record)
        self.output_thread = threading.Thread(target=self.stream, args=(self.child, offset), daemon=True)
        self.output_thread.start()
        self.status("CONTROLLER_STARTED", command=command)

    def outstanding(self):
        trials = set()
        active = set(active_models(self.root))
        for gpu in self.root.glob("trials/*/L*/t*/gpu"):
            if gpu.relative_to(self.root / "trials").parts[0] in active and not (gpu.parent / "result.json").exists():
                trials.add(gpu.parent)
        for gpu in (self.root / "gpu_spool").glob("trials/*/L*/t*/gpu"):
            trial = self.root / gpu.relative_to(self.root / "gpu_spool").parent
            if trial.relative_to(self.root / "trials").parts[0] in active and not (trial / "result.json").exists():
                trials.add(trial)
        return sorted(trials)

    def cycle(self):
        verify_baseline(self.root)
        self.counts = update_ledger(self.root)
        if (self.directory / "PAUSE").exists():
            self.status("PAUSED_NO_NEW_CONTROLLERS")
            return
        if (self.directory / "review_required.json").exists():
            self.status("REVIEW_REQUIRED", report=str(self.directory / "review_required.json"))
            return
        if self.child and self.child.poll() is None:
            self.status("RUNNING")
            return  # Never infer a hang from a quiet inference/log; original 7200 s timeout applies.
        if self.child:
            self.output_thread.join(timeout=10)
            atomic_json(self.directory / "controller_exit.json", dict(pid=self.child.pid,
                returncode=self.child.returncode, ended_wall_time_ns=time.time_ns()))
            self.child = None
        try:
            with exclusive(self.root / "campaign.lock"):
                pass
        except BlockingIOError:
            # Adopt an existing manual controller without restarting or killing it.
            origin = self.directory / "controller.json"
            if not origin.exists():
                atomic_json(origin, dict(boot_id=boot_id(), adopted_external_controller=True))
            self.status("EXISTING_CONTROLLER_RUNNING")
            return
        workers = orphan_workers(self.root)
        if workers:
            self.status("WAITING_EXISTING_PROJECT_WORKERS", workers=workers)
            return
        gpu = gpu_state()
        if not gpu["available"]:
            self.status("WAITING_GPU_DRIVER", diagnostic=gpu)
            return
        require(gpu["uuid"] == read_json(self.directory / "baseline.json")["device_uuid"], "GPU UUID changed")
        if gpu["apps"]:
            self.status("WAITING_GPU_IDLE", apps=gpu["apps"])
            return
        if shutil.disk_usage(self.root).free < RESULT_RESERVE:
            self.status("WAITING_DISK_SPACE", minimum_free_gib=32)
            return
        selected = active_models(self.root)
        pending = [model for model in selected if self.counts[model] < 700]
        if not pending:
            if not (self.directory / "completed.json").exists():
                self.status("VERIFYING_ALL_FINAL_EVIDENCE")
                with (self.directory / "final_verification.log").open("ab") as out:
                    code = subprocess.run([sys.executable, "-B", str(PROJECT / "tools/g10_host_gpu/analyze.py"),
                        "--root", str(self.root), "--verify-evidence"], cwd=PROJECT, stdout=out,
                        stderr=subprocess.STDOUT).returncode
                require(code == 0, "Final evidence verification failed")
                atomic_json(self.directory / "completed.json", dict(finished_wall_time_ns=time.time_ns(),
                    status=read_json(self.root / "analysis/summary.json")["status"], model_counts=self.counts,
                    active_models=selected))
            self.status("SELECTED_SCOPE_FINISHED" if set(selected) != set(MODELS) else "ALL_REGISTERED_IDENTITIES_FINISHED")
            return
        # Recheck the lock around repairs. The live runner has its own independent lock too.
        with exclusive(self.root / "campaign.lock"):
            from automatic_recovery import recover_trial, recover_interrupted_hosts, finish_archive
            from performance import validated_runtime
            origin = self.directory / "controller.json"
            rebooted = origin.exists() and read_json(origin).get("boot_id") != boot_id()
            assets = read_json(self.root / "assets.json")
            pending_archives = list(self.root.glob("trials/*/L*/t*/recovery_pending.json"))
            for pending_archive in pending_archives:
                self.status("FINISHING_INTERRUPTED_ARCHIVE", trial=str(pending_archive.parent))
                finish_archive(pending_archive.parent)
            trials = self.outstanding()
            require(len(trials) <= 1, f"Multiple uncommitted GPU identities require inspection: {trials}")
            if trials:
                self.status("AUDITING_STOPPED_TRIAL", trial=str(trials[0]), proven_reboot=rebooted)
                recovery = recover_trial(self.root, trials[0], assets, 0, validated_runtime(self.root), rebooted)
                with (self.directory / "recoveries.jsonl").open("a", buffering=1) as out:
                    out.write(json.dumps(dict(wall_time_ns=time.time_ns(), **recovery)) + "\n")
            archived = recover_interrupted_hosts(self.root, rebooted)
            if archived:
                atomic_json(self.directory / f"host_recovery_{time.time_ns()}.json", dict(archived=archived))
            # No unexplained no-progress restart loop: one controller is launched for a new
            # identity, or after a positively supported repair above. A second identical
            # idle/startup failure without new results/outstanding evidence requires review.
            hashes = read_json(self.directory / "published_hashes.json")
            fingerprint = dict(result_count=len(hashes), pending_models=pending)
            prior = self.directory / "launch_fingerprint.json"
            require(trials or pending_archives or archived or rebooted or not prior.exists() or read_json(prior) != fingerprint,
                    "Controller exited without new results or a recoverable retained attempt")
            atomic_json(prior, fingerprint)
        self.start(pending)

    def run(self):
        with exclusive(self.directory / "supervisor.lock"):
            thread = threading.Thread(target=self.audit, daemon=True)
            thread.start()
            try:
                while True:
                    try:
                        self.cycle()
                        if (self.directory / "completed.json").exists():
                            break
                    except BlockingIOError:
                        self.status("WAITING_CAMPAIGN_LOCK")
                    except CleanupPending as error:
                        self.status("WAITING_DELAYED_CLEANUP", reason=str(error))
                    except (subprocess.TimeoutExpired, FileNotFoundError) as error:
                        # Missing scientific inputs must not be treated as temporary driver trouble.
                        self.hold(error)
                    except Exception as error:
                        self.hold(error)
                    time.sleep(self.interval)
            finally:
                self.stop_audit.set()
                thread.join(timeout=35)

    def hold(self, error):
        report = self.directory / "review_required.json"
        if not report.exists():
            atomic_json(report, dict(state="REVIEW_REQUIRED", error=str(error),
                traceback=traceback.format_exc(), wall_time_ns=time.time_ns(),
                action="Existing evidence retained; no unknown-error rerun, resampling, threshold change or outcome conversion"))
        self.status("REVIEW_REQUIRED", report=str(report))


def ensure(root):
    try:
        _ensure(root)
    except BlockingIOError:
        return  # Another cron/manual ensure already owns the launch lock.


def _ensure(root):
    directory = root / "watchdog"
    require((directory / "baseline.json").exists(), "Initialize the supervisor before enabling automatic startup")
    if (directory / "PAUSE").exists() or (directory / "completed.json").exists():
        return
    with exclusive(directory / "ensure.lock"):
        try:
            with exclusive(directory / "supervisor.lock"):
                pass
        except BlockingIOError:
            return
        existing = subprocess.run(["tmux", "has-session", "-t", SESSION], capture_output=True).returncode == 0
        command = "exec " + shlex.join(["/usr/bin/python3", "-B", str(PROJECT / "tools/g10_host_gpu/supervisor.py"),
                                        "--root", str(root), "run"])
        if existing:
            subprocess.run(["tmux", "new-window", "-d", "-t", SESSION, "-n", "supervisor", "-c", str(PROJECT), command], check=True)
        else:
            subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(PROJECT), command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("action", choices=("init", "run", "ensure", "status", "pause", "enable"))
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    root = args.root.resolve()
    require(args.interval >= 5, "Poll interval must be at least five seconds")
    if args.action == "init":
        initialize(root)
    elif args.action == "run":
        Supervisor(root, args.interval).run()
    elif args.action == "ensure":
        ensure(root)
    elif args.action == "status":
        print(json.dumps(read_json(root / "watchdog/status.json"), indent=2, ensure_ascii=False))
    elif args.action == "pause":
        (root / "watchdog/PAUSE").write_text("Disable automatic starts; leave the active controller alone.\n")
    elif args.action == "enable":
        (root / "watchdog/PAUSE").unlink(missing_ok=True)
        ensure(root)


if __name__ == "__main__":
    main()
