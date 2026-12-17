"""Regression tests for delayed CUDA termination masking a campaign timeout."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("g5_cleanup_under_test",
    PROJECT / "tools/g5_faultinj/run_g5_campaign.py")
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)
sys.path.insert(0, str(PROJECT / "tools/g10_host_gpu"))
from gpu_environment import execute_on_idle_gpu


class DelayedProcess:
    stdout = None
    def __init__(self, remains_alive):
        self.remains_alive = remains_alive
        self.code = None
        self.terminated = self.killed = False
    def poll(self):
        return self.code
    def terminate(self):
        self.terminated = True
    def kill(self):
        self.killed = True
    def wait(self, timeout):
        if not self.killed or self.remains_alive:
            raise subprocess.TimeoutExpired("delayed CUDA teardown", timeout)
        self.code = -9
        return self.code


class CleanupTests(unittest.TestCase):
    def test_second_wait_timeout_keeps_logs_and_closes_observer(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "harness.log"
            captured = campaign.JournaledOutput(path)
            text = b"GPU_M2D_EVENT,event=RUNTIME_BEGIN,\nGPU_M2D_EVENT,event=CLEAN_PASS_BEGIN,\n"
            captured.extend(text)
            self.assertEqual(path.read_bytes(), text)  # Already durable before cleanup.
            observer = Mock()
            process = DelayedProcess(remains_alive=True)
            extra = dict(campaign_gate_timeout=True)
            campaign.cleanup_segment(process, observer, captured, path, extra, kill_wait_seconds=.01)
            observer.close.assert_called_once()
            self.assertTrue(process.terminated and process.killed)
            self.assertTrue(extra["campaign_gate_timeout"])
            self.assertTrue(extra["runner_cleanup_wait_timeout"])
            self.assertTrue(extra["runner_alive_after_cleanup"])
            self.assertEqual(path.read_bytes(), text)

    def test_delayed_exit_preserves_original_timeout_and_natural_returncode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "harness.log"
            process = DelayedProcess(remains_alive=False)
            extra = dict(campaign_gate_timeout=True)
            campaign.cleanup_segment(process, Mock(), bytearray(b"original evidence\n"), path, extra)
            self.assertIsNone(extra["runner_returncode_before_cleanup"])
            self.assertEqual(extra["runner_returncode_after_cleanup"], -9)
            self.assertFalse(extra["runner_alive_after_cleanup"])
            self.assertTrue(extra["campaign_gate_timeout"])
            self.assertEqual(path.read_text(), "original evidence\n")

    def test_observer_error_still_saves_child_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "harness.log"
            observer = Mock()
            observer.close.side_effect = RuntimeError("observer close failed")
            with self.assertRaisesRegex(RuntimeError, "observer close failed"):
                campaign.cleanup_segment(None, observer, bytearray(b"retained child output\n"), path, {})
            self.assertEqual(path.read_text(), "retained child output\n")

    def test_missing_summary_never_automatically_reruns_a_partial_attempt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "gpu"
            directory = root / "run_partial/segment_000"
            directory.mkdir(parents=True)
            evidence = directory / "g1_5_mapping.csv"
            evidence.write_text("original mapping")
            with patch("gpu_environment.logged") as launch:
                with self.assertRaisesRegex(RuntimeError, "Incomplete GPU attempt"):
                    execute_on_idle_gpu(["must-not-execute"], root, Path(temporary) / "gpu.log")
                launch.assert_not_called()
            self.assertEqual(evidence.read_text(), "original mapping")


if __name__ == "__main__":
    unittest.main()
