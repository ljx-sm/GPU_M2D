"""Regression checks for the observed ENOSPC interruption and durable outputs."""
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from common import atomic_json, sha
from storage import commit_gpu_output, prepare_gpu_output, spool_target, wait_for_space


class StorageRecoveryTests(unittest.TestCase):
    def test_gpu_output_survives_interrupted_publication_and_keeps_logical_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gpu = root / "trials/model/L1/t034/gpu"
            scratch = spool_target(root, gpu)
            self.assertTrue(scratch.is_relative_to(root))  # Raw evidence survives /tmp cleanup.
            try:
                prepare_gpu_output(root, gpu)
                self.assertTrue(gpu.is_symlink())
                run = gpu / "run_test"
                run.mkdir()
                output = run / "image_detail.csv"
                output.write_bytes(b"image_index,probability\n0,0.75\n")
                os.link(output, run / "same_data.csv")
                atomic_json(run / "summary.json", dict(image_detail_output=str(output)))
                before = sha(output)
                # A stop between unlinking the link and promoting the copy
                # must reconnect intact scratch instead of launching again.
                gpu.unlink()
                prepare_gpu_output(root, gpu)
                self.assertEqual(sha(output), before)
                self.assertEqual(output.stat().st_ino, (run / "same_data.csv").stat().st_ino)
                commit_gpu_output(root, gpu)
                self.assertFalse(gpu.is_symlink())
                self.assertFalse(scratch.exists())
                self.assertEqual(sha(output), before)
                summary = json.loads((run / "summary.json").read_text())
                self.assertEqual(output.stat().st_ino, (run / "same_data.csv").stat().st_ino)
                self.assertEqual(Path(summary["image_detail_output"]).read_bytes(), output.read_bytes())
                self.assertEqual(json.loads((gpu.parent / "gpu_storage.json").read_text())["status"],
                                 "COMMITTED_TO_PROJECT")
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)

    def test_failed_copy_keeps_original_scratch_and_can_resume_without_gpu_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gpu = root / "trials/model/L1/t034/gpu"
            scratch = spool_target(root, gpu)
            try:
                prepare_gpu_output(root, gpu)
                (gpu / "result.csv").write_bytes(b"all ten thousand measured predictions")
                before = sha(gpu / "result.csv")
                real_copy = shutil.copy2
                calls = 0
                def copy(source, destination):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise OSError(errno.ENOSPC, "test storage exhaustion")
                    return real_copy(source, destination)
                with patch("storage.shutil.copy2", side_effect=copy), patch("storage.wait_for_space") as waiting:
                    commit_gpu_output(root, gpu)
                self.assertGreaterEqual(waiting.call_count, 2)
                self.assertEqual(sha(gpu / "result.csv"), before)
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)

    def test_atomic_metadata_retries_identical_payload_on_enospc(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            real_write = Path.write_text
            calls = 0
            def write(target, value):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError(errno.ENOSPC, "test metadata exhaustion")
                return real_write(target, value)
            with patch.object(Path, "write_text", write), patch("storage.wait_for_space") as waiting:
                atomic_json(path, dict(seed=123, candidate_sha256="same", accuracy=78.42))
            self.assertEqual(json.loads(path.read_text()), dict(seed=123, candidate_sha256="same", accuracy=78.42))
            waiting.assert_called_once()

    def test_cleanup_permission_does_not_discard_a_committed_measurement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gpu = root / "trials/model/L1/t034/gpu"
            scratch = spool_target(root, gpu)
            try:
                prepare_gpu_output(root, gpu)
                (gpu / "result.csv").write_text("complete measured output")
                with patch("storage.shutil.rmtree", side_effect=PermissionError("root-owned diagnostic")):
                    commit_gpu_output(root, gpu)
                self.assertEqual((gpu / "result.csv").read_text(), "complete measured output")
                self.assertEqual(json.loads((gpu.parent / "scratch_cleanup.json").read_text())["status"],
                                 "DEFERRED_PERMISSION_CLEANUP")
            finally:
                if scratch.exists():
                    shutil.rmtree(scratch)


if __name__ == "__main__":
    unittest.main()
