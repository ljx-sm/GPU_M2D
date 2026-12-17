"""The automatic supervisor must not duplicate or selectively replace scientific trials."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from common import atomic_json, sha
from automatic_recovery import (archive_uninjected, finish_archive, interrupted_before_injection,
                                isolated_quality_rejection, recover_interrupted_hosts, recover_trial)
from supervisor import MODELS, PROJECT, Supervisor, ensure, exclusive, orphan_workers, protected_update, scan_results
from install_supervisor import cron_text


class SupervisorTests(unittest.TestCase):
    def quality_fixture(self):
        summary = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: G8 residency-map self-check failed (fail-closed): "
                      "order effect +4.79% beyond +-3% (sweep-order artifact)"],
            segment_details=[dict(completed=0, crashed_trial=None, runner_alive_before_cleanup=True,
                runner_alive_after_cleanup=False, runner_returncode_before_cleanup=None,
                runner_returncode_after_cleanup=-15, runner_cleanup_wait_timeout=False)])
        text = "\n".join(f"event={event}," for event in
                         ("RUNTIME_BEGIN", "CLEAN_PASS_END", "L2_PROBE_PASS_END", "CAMPAIGN_GATE_WAIT"))
        return summary, text

    def test_quality_retry_excludes_injection_event_loss_unknown_gates_and_live_children(self):
        s, text = self.quality_fixture()
        self.assertTrue(isolated_quality_rejection(s, text))
        for event in ("TRIAL_BEGIN", "CAMPAIGN_WORK_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED"):
            self.assertFalse(isolated_quality_rejection(s, text + f"\nevent={event},"))
        self.assertFalse(isolated_quality_rejection(dict(s, lost_event_count=1), text))
        self.assertFalse(isolated_quality_rejection(dict(s, failures=["mapping failed"]), text))
        for key, value in (("runner_alive_after_cleanup", True), ("runner_returncode_after_cleanup", -9),
                           ("runner_cleanup_wait_timeout", True), ("completed", 1)):
            changed = dict(s, segment_details=[dict(s["segment_details"][0], **{key: value})])
            self.assertFalse(isolated_quality_rejection(changed, text))

    def test_reboot_partial_requires_durable_phase_log_and_no_gpu_work(self):
        with tempfile.TemporaryDirectory() as temp:
            gpu = Path(temp) / "gpu"
            segment = gpu / "run_test/segment_000"
            segment.mkdir(parents=True)
            self.assertFalse(interrupted_before_injection(gpu))
            log = segment / "harness.log"
            log.write_text("event=RUNTIME_BEGIN,\nevent=CLEAN_PASS_BEGIN,\n")
            self.assertTrue(interrupted_before_injection(gpu))
            for name in ("work.csv", "work_detail.json", "cache_work.csv", ".release_test"):
                (segment / name).touch()
                self.assertFalse(interrupted_before_injection(gpu))
                (segment / name).unlink()
            log.write_text(log.read_text() + "event=TRIAL_BEGIN,\n")
            self.assertFalse(interrupted_before_injection(gpu))

    def test_archive_never_replaces_a_result_or_already_injected_attempt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root / "trials/model/L1/t000"
            segment = trial / "gpu/run_test/segment_000"
            segment.mkdir(parents=True)
            (trial / "result.json").write_text("original verified result")
            with self.assertRaises(RuntimeError):
                archive_uninjected(root, trial, {}, 7, "test")
            (trial / "result.json").unlink()
            (segment / "harness.log").write_text("event=CAMPAIGN_WORK_BEGIN,\n")
            with self.assertRaises(RuntimeError):
                archive_uninjected(root, trial, {}, 7, "test")
            self.assertTrue(segment.exists())

    def test_archive_is_one_per_identity_preserves_bytes_and_finishes_after_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trial = root / "trials/model/L1/t000"
            source = trial / "gpu/run_test/segment_000/harness.log"
            source.parent.mkdir(parents=True)
            source.write_text("event=RUNTIME_BEGIN,\nevent=CAMPAIGN_GATE_WAIT,\n")
            atomic_json(trial / "host.json", dict(candidate_sha256="original"))
            host = dict(candidate_sha256="original")
            atomic_json(trial / "gpu_storage.json", dict(status="COMMITTED_TO_PROJECT",
                full_byte_identity_verified=True, file_sha256={str(source.relative_to(trial / "gpu")): sha(source)}))
            before = source.read_bytes()
            with patch("automatic_recovery.finish_archive", side_effect=RuntimeError("simulated shutdown")):
                with self.assertRaises(RuntimeError):
                    archive_uninjected(root, trial, host, 123, "test")
            plan = json.loads((trial / "recovery_pending.json").read_text())
            destination = Path(plan["archive"])
            (trial / "gpu").rename(destination / "gpu")  # Shutdown after the first rename.
            finish_archive(trial)
            self.assertEqual((destination / "gpu/run_test/segment_000/harness.log").read_bytes(), before)
            certificate = json.loads(Path(json.loads((trial / "storage_recovery.json").read_text())["certificate"]).read_text())
            self.assertEqual(certificate["candidate_sha256"], "original")
            self.assertEqual(certificate["gpu_seed"], 123)
            self.assertFalse((trial / "recovery_pending.json").exists())
            with self.assertRaises(RuntimeError):
                archive_uninjected(root, trial, host, 123, "test")

    def test_completed_native_host_plan_survives_reboot_and_unfinished_plan_is_archived(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, state in enumerate(("completed", "started")):
                trial = root / f"trials/model/L1/t{index:03d}"
                (trial / "dram").mkdir(parents=True)
                (trial / "dram/trial_state.txt").write_text(f"outcome={state}\n")
                (trial / "sram.json").write_text("frozen SRAM plan")
            self.assertEqual(recover_interrupted_hosts(root, False), [])
            archives = recover_interrupted_hosts(root, True)
            self.assertEqual(len(archives), 1)
            self.assertTrue((root / "trials/model/L1/t000/dram/trial_state.txt").exists())
            self.assertEqual((root / "trials/model/L1/t001/sram.json").read_text(), "frozen SRAM plan")
            self.assertEqual((Path(archives[0]) / "dram/trial_state.txt").read_text(), "outcome=started\n")

    def test_published_hash_ledger_rejects_modification_or_disappearance(self):
        self.assertEqual(protected_update({"one": "a"}, {"one": "a", "two": "b"}), {"one": "a", "two": "b"})
        for current in ({}, {"one": "changed"}):
            with self.assertRaises(RuntimeError):
                protected_update({"one": "a"}, current)

    def test_singleton_lock_blocks_second_controller(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lock"
            with exclusive(path):
                with self.assertRaises(BlockingIOError):
                    with exclusive(path):
                        self.fail("A second controller acquired the same lock")

    def test_existing_controller_is_adopted_without_gpu_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "watchdog").mkdir()
            controller = Supervisor(root)
            with exclusive(root / "campaign.lock"), patch("supervisor.verify_baseline"), \
                    patch("supervisor.update_ledger", return_value=dict.fromkeys(MODELS, 0)), \
                    patch.object(controller, "start") as launch, patch("supervisor.gpu_state") as gpu:
                controller.cycle()
                launch.assert_not_called()
                gpu.assert_not_called()
            self.assertEqual(json.loads((root / "watchdog/status.json").read_text())["state"], "EXISTING_CONTROLLER_RUNNING")

    def test_unknown_error_creates_persistent_report_and_does_not_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "watchdog").mkdir()
            controller = Supervisor(root)
            controller.hold(RuntimeError("unknown mapping failure"))
            with patch("supervisor.verify_baseline"), \
                    patch("supervisor.update_ledger", return_value=dict.fromkeys(MODELS, 0)), \
                    patch.object(controller, "start") as launch:
                controller.cycle()
                launch.assert_not_called()
            self.assertIn("unknown mapping failure", (root / "watchdog/review_required.json").read_text())

    def test_result_identity_scan_does_not_skip_wrong_level(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = dict(models={m:dict(levels=[dict(level=f"L{i}") for i in range(1, 8)]) for m in MODELS})
            atomic_json(root / "assets.json", assets)
            path = root / f"trials/{MODELS[0]}/L1/t000/result.json"
            result = dict(model=MODELS[0], trial_index=0, level=dict(level="L1"), status="JOINT_TRIAL_VERIFIED")
            atomic_json(path, result)
            self.assertEqual(scan_results(root)[1][MODELS[0]], 1)
            atomic_json(path, dict(result, level=dict(level="L2")))
            with self.assertRaises(RuntimeError):
                scan_results(root)

    def test_cron_installation_preserves_other_jobs_and_is_idempotent(self):
        existing = "SHELL=/bin/sh\n15 3 * * * /usr/bin/backup\n"
        first = cron_text(existing, Path("/data/project"))
        self.assertTrue(first.startswith(existing))
        self.assertEqual(first, cron_text(first, Path("/data/project")))
        self.assertEqual(first.count("# BEGIN GPU_M2D_G10_SUPERVISOR"), 1)
        self.assertIn("@reboot", first)
        self.assertIn("* * * * *", first)

    def test_orphan_scan_waits_for_relevant_worker_without_touching_other_projects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "root"
            proc = Path(temp) / "proc"
            runner = "/project/gpu_runner"
            atomic_json(root / "runtime_optimization.json", dict(runner=runner))
            for pid, output in ((10, str(root / "trials/model/output")), (11, "/another/project/output")):
                path = proc / str(pid)
                path.mkdir(parents=True)
                (path / "cmdline").write_bytes((runner + "\0--output-prefix\0" + output + "\0").encode())
            with patch("supervisor.os.getpid", return_value=9999):
                self.assertEqual(orphan_workers(root, proc), [dict(pid=10, worker="gpu_runner")])

    def test_controller_survives_supervisor_terminal_and_pipe_loss(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "watchdog").mkdir()
            controller = Supervisor(root)
            child = SimpleNamespace(pid=12345, poll=lambda: None)
            with patch("supervisor.subprocess.Popen", return_value=child) as launch, \
                    patch("supervisor.threading.Thread"):
                controller.start([MODELS[-1]])
            args, options = launch.call_args
            self.assertTrue(options["start_new_session"])
            self.assertEqual(options["stdin"], subprocess.DEVNULL)
            self.assertEqual(Path(options["stdout"].name), root / "formal.log")
            self.assertNotEqual(options["stdout"], subprocess.PIPE)
            self.assertEqual(args[0][-2:], ["--models", MODELS[-1]])
            self.assertNotIn("--trials", args[0])

    def test_concurrent_cron_ensure_is_a_quiet_noop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            atomic_json(root / "watchdog/baseline.json", {})
            with exclusive(root / "watchdog/ensure.lock"), patch("supervisor.subprocess.run") as launch:
                ensure(root)
                launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
