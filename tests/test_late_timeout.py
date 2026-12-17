"""Historical cleanup failure is recoverable only after positive terminal-state evidence."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from late_timeout import CleanupPending, candidate, cleanup_snapshot, process_state


class LateTimeoutTests(unittest.TestCase):
    def fixture(self):
        summary = dict(status="FAIL_CLOSED", trials_requested=1, segments=1, lost_event_count=0,
            started_wall_time_ns=10**18, ended_wall_time_ns=10**18+7265*10**9,
            failures=["segment failed closed: runner did not reach the campaign gate"],
            target_tgid=1234, device=0, device_uuid="GPU-original",
            segment_details=[dict(campaign_gate_timeout=True, completed=0, crashed_trial=None,
                runner_alive_before_cleanup=True, runner_alive_after_cleanup=True,
                runner_returncode_before_cleanup=None, runner_returncode_after_cleanup=None,
                runner_cleanup_wait_timeout=True)])
        text = "GPU_M2D_EVENT,event=RUNTIME_BEGIN,pid=1234,tgid=1234,wall_time_ns=1,\n"
        return summary, text

    def test_original_timeout_before_inference_can_be_recovered(self):
        summary, text = self.fixture()
        self.assertTrue(candidate(summary, text, 87))

    def test_gpu_injection_or_missing_runtime_cannot_be_relabelled_as_host_timeout(self):
        summary, text = self.fixture()
        for event in ("CAMPAIGN_GATE_WAIT", "CAMPAIGN_WORK_BEGIN", "TRIAL_BEGIN", "SITE_FLIPPED", "CACHE_FLIPPED"):
            self.assertFalse(candidate(summary, text+f"event={event},\n", 87))
        self.assertFalse(candidate(summary, text.replace("event=RUNTIME_BEGIN,", ""), 87))

    def test_no_shortened_scientific_timeout_or_unproven_host_damage(self):
        summary, text = self.fixture()
        self.assertFalse(candidate(summary, text, 0))
        self.assertFalse(candidate(dict(summary, ended_wall_time_ns=summary["started_wall_time_ns"]+7199*10**9), text, 87))
        self.assertFalse(candidate(dict(summary, lost_event_count=1), text, 87))
        self.assertFalse(candidate(dict(summary, failures=["mapping failed"]), text, 87))
        for field in ("campaign_gate_timeout", "runner_cleanup_wait_timeout", "runner_alive_before_cleanup"):
            changed = dict(summary, segment_details=[dict(summary["segment_details"][0], **{field: False})])
            self.assertFalse(candidate(changed, text, 87))

    def test_alive_sleeping_or_uninterruptible_process_never_counts_as_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = Path(temp)
            (proc/"1234").mkdir()
            for state in ("S", "R", "D", "Z", "X"):
                (proc/"1234/stat").write_text(f"1234 (runner with spaces) {state} 1 2 3\n")
                self.assertEqual(process_state(1234, proc)["terminal"], state in ("Z", "X"))
            (proc/"1234/stat").unlink()
            self.assertEqual(process_state(1234, proc)["state"], "ABSENT")

    def test_live_process_waits_without_querying_or_resetting_gpu(self):
        summary, _ = self.fixture()
        with patch("late_timeout.Path.read_text", return_value="systemd\n"), \
                patch("late_timeout.process_state", return_value=dict(state="D", terminal=False)), \
                patch("late_timeout.subprocess.run") as launch:
            with self.assertRaises(CleanupPending):
                cleanup_snapshot(summary)
            launch.assert_not_called()

    def test_private_pid_namespace_cannot_prove_host_process_absence(self):
        summary, _ = self.fixture()
        with patch("late_timeout.Path.read_text", return_value="python\n"), \
                patch("late_timeout.process_state") as inspect:
            with self.assertRaisesRegex(RuntimeError, "host process namespace"):
                cleanup_snapshot(summary)
            inspect.assert_not_called()

    def test_terminal_process_still_requires_original_gpu_identity_and_idle_state(self):
        summary, _ = self.fixture()
        query = lambda stdout: SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        with patch("late_timeout.Path.read_text", return_value="systemd\n"), \
                patch("late_timeout.process_state", return_value=dict(state="ABSENT", terminal=True)):
            with patch("late_timeout.subprocess.run", side_effect=[query("GPU-wrong\n"), query("")]):
                with self.assertRaisesRegex(RuntimeError, "UUID"):
                    cleanup_snapshot(summary)
            with patch("late_timeout.subprocess.run", side_effect=[query("GPU-original\n"), query("GPU-original, 10, runner\n")]):
                with self.assertRaises(CleanupPending):
                    cleanup_snapshot(summary)
            with patch("late_timeout.subprocess.run", side_effect=[query("GPU-original\n"), query("GPU-other, 11, unrelated\n")]):
                self.assertEqual(cleanup_snapshot(summary)["gpu_apps"], [])


if __name__ == "__main__":
    unittest.main()
