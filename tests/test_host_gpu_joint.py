"""Regression tests for scientific failure attribution and Host->GPU baselines."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/g10_host_gpu"))
from common import host_rates, level_spec, seed_key
from prepare_performance import verify_payload
from gpu_environment import idle_rejection_before_injection
from performance import use_fast_runtime_slot, validated_runtime
from host import candidate_buffer, materialize_candidate, static_sram_effects
from run import clean_control, gpu_command, host_failure, measure_gpu_run
from analyze import point_stats


def write_csv(path, values):
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


class HostGPUJointTests(unittest.TestCase):
    def test_environment_retry_never_hides_an_injected_or_host_failure(self):
        summary = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: G8 idle rule: residency pass not on an idle GPU "
                      "(fail-closed): other compute app(s) on the GPU: [another_pid]"])
        text = "GPU_M2D_EVENT,event=RUNTIME_BEGIN,\nGPU_M2D_EVENT,event=CAMPAIGN_GATE_WAIT,"
        self.assertTrue(idle_rejection_before_injection(summary, text))
        self.assertFalse(idle_rejection_before_injection(summary, text + "\nevent=TRIAL_BEGIN,"))
        self.assertFalse(idle_rejection_before_injection(summary, text + "\nevent=CAMPAIGN_WORK_BEGIN,"))
        self.assertFalse(idle_rejection_before_injection(dict(summary, lost_event_count=1), text))
        self.assertFalse(idle_rejection_before_injection(dict(summary, failures=["runner did not reach the campaign gate"]), text))
        self.assertFalse(idle_rejection_before_injection(dict(summary, failures=["G8 idle rule: residency pass not on an idle GPU: R_eff too small"]), text))

    def test_new_sram_ber_replaces_old_rate_ratio(self):
        rates = host_rates(1e-6, 1e-5, 20515066, 213308576, 3793146935424)
        self.assertAlmostEqual(rates["dram_poisson_mean"], 213.30868265, places=5)
        self.assertAlmostEqual(rates["sram_poisson_mean"], 1.84896598, places=4)
        self.assertFalse(rates["old_k_sigma_30000_used"])
        # Doubling only the traced residency exposure doubles the SRAM count,
        # while the Host DRAM count stays fixed.
        doubled = host_rates(1e-6, 1e-5, 20515066, 213308576, 7586293870848)
        self.assertEqual(doubled["dram_poisson_mean"], rates["dram_poisson_mean"])
        self.assertEqual(doubled["sram_poisson_mean"], 2 * rates["sram_poisson_mean"])

    def test_level_alignment_does_not_use_resnet_source_level_number(self):
        self.assertEqual(level_spec(1)["host_dram_ber"], "1e-8")
        self.assertEqual(level_spec(1)["gpu_dram_ber"], "1e-7")
        self.assertEqual(level_spec(7)["gpu_l2_ber"], "1e-4")
        asset = dict(runner="/runner", engine="/clean.engine", workload="g7v2_imagenet1k_resnet50",
                     runner_passthrough=["--class-count", "1000", "--preprocess", "canonical"])
        command = gpu_command(dict(models={"resnet50": asset}, samples="/images.csv"),
            "resnet50", dict(gpu_source_level="L3"), Path("/candidate.engine"), Path("/new"), 0, 7)
        self.assertEqual(command[command.index("--level") + 1], "L3")
        self.assertEqual(command[command.index("--cache-rho") + 1], "10")
        self.assertEqual(command[command.index("--engine") + 1], "/candidate.engine")

    def test_sources_and_replicates_have_independent_reproducible_keys(self):
        values = {seed_key(7, model, "a" * 64, "L1", i, source)
                  for model in ("resnet50", "vit_base_patch16_224")
                  for i in range(100) for source in ("host_dram", "host_sram", "gpu")}
        self.assertEqual(len(values), 600)
        self.assertEqual(seed_key(7, "resnet50", "a" * 64, "L1", 0, "gpu"),
                         seed_key(7, "resnet50", "a" * 64, "L1", 0, "gpu"))

    def test_clean_control_reads_bootstrap_pass_without_campaign_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "clean_controls/resnet50/gpu/run_bootstrap_gpu0_test"
            directory.mkdir(parents=True)
            predictions = directory / "g1_5_g5_clean_pass.csv"
            write_csv(predictions, [dict(image_index=i, path=f"/images/{i}", label=i % 1000,
                clean_class=i % 1000, clean_probability="0.9") for i in range(10000)])
            (directory / "summary.json").write_text(json.dumps(
                dict(status="G5_BOOTSTRAP_MEASURED", engine_sha256="a" * 64)))
            assets = dict(models=dict(resnet50=dict(engine_sha256="a" * 64,
                                                   golden_pass=str(predictions))))
            result = clean_control(root, "resnet50", assets, 0)
            self.assertEqual(result["status"], "PRISTINE_CONTROL_VERIFIED")
            self.assertEqual(clean_control(root, "resnet50", assets, 0), result)

    def test_sram_refill_cancellation_and_dynamic_delivery(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("create table reads(line,episode,time,byte,size,seq)")
        connection.executemany("insert into reads values (?,?,?,?,?,?)",
            [(0, 1, 10, 0, 1, 0), (0, 1, 20, 0, 1, 1), (0, 1, 30, 0, 1, 2),
             (0, 2, 50, 0, 1, 3)])
        events = {(1, 0): [15], (1, 1): [5], (1, 2): [35],
                  (1, 3): [5, 6], (1, 4): [5], (2, 4): [45]}
        visible, dynamic = static_sram_effects(connection, events, {0, 1, 2, 3, 4})
        self.assertEqual(visible, {4})
        self.assertEqual(dynamic, [0, 1])  # refill must restore the epoch-1-only error
        connection.close()

    def test_reusable_engine_slot_restores_pristine_before_each_trial(self):
        original = bytes(range(256))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def plan(index, bits):
                return dict(model="resnet50", level=dict(level="L1"), trial_index=index,
                    engine_sha256=hashlib.sha256(original).hexdigest(),
                    joint_mask_bits=bits, actual_hamming=len(bits),
                    candidate_sha256=hashlib.sha256(candidate_buffer(original, bits)).hexdigest())
            first, second = plan(0, [0, 13]), plan(1, [127])
            path = materialize_candidate(root, original, first)
            self.assertEqual(path.read_bytes(), candidate_buffer(original, [0, 13]))
            self.assertEqual(materialize_candidate(root, original, second), path)
            self.assertEqual(path.read_bytes(), candidate_buffer(original, [127]))
            self.assertEqual(path.read_bytes()[0], original[0])
            self.assertEqual(materialize_candidate(root, original, first), path)
            self.assertEqual(path.read_bytes(), candidate_buffer(original, [0, 13]))
            self.assertEqual(len(list(root.rglob("*.engine"))), 1)
            with self.assertRaises(RuntimeError):
                materialize_candidate(root, original, dict(first, candidate_sha256="0" * 64))
            scratch_root = root / "scratch_project"
            scratch_root.mkdir()
            destination = root / "cleared_scratch_directory"
            (scratch_root / "runtime").symlink_to(destination, target_is_directory=True)
            slot = materialize_candidate(scratch_root, original, first)
            self.assertEqual(slot.resolve(), destination / "candidate.engine")
            self.assertEqual(slot.read_bytes(), candidate_buffer(original, [0, 13]))
            before = materialize_candidate(root, original, second).read_bytes()
            fast = root / "local_fast_runtime"
            use_fast_runtime_slot(root, fast)
            self.assertTrue((root / "runtime").is_symlink())
            self.assertEqual((root / "runtime/candidate.engine").read_bytes(), before)
            self.assertEqual((root / "runtime_before_fast_storage/candidate.engine").read_bytes(), before)
            self.assertEqual(materialize_candidate(root, original, first).read_bytes(),
                             candidate_buffer(original, [0, 13]))

    def test_optimized_cache_still_checks_the_last_payload_byte(self):
        import struct
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.bin"
            payload = bytes(3 * 224 * 224 * 4)
            key = bytes(range(32))
            header = b"GM2DIMGC" + struct.pack("<I", 1) + key + struct.pack("<QQ", 1, 3 * 224 * 224)
            path.write_bytes(header + hashlib.sha256(payload).digest() + payload)
            self.assertEqual(verify_payload(path, key, 1)["payload_bytes"], len(payload))
            with path.open("r+b") as destination:
                destination.seek(-1, 2)
                destination.write(b"\x01")
            with self.assertRaises(RuntimeError):
                verify_payload(path, key, 1)

    def test_reboot_restores_only_fully_verified_durable_input_payload(self):
        import struct
        from common import sha
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner = root / "runner"
            runner.write_bytes(b"unchanged verified binary")
            assets = root / "assets.json"
            assets.write_text(json.dumps(dict(images_per_trial=1)))
            inventory = root / "trial_inventory.jsonl"
            inventory.write_text("frozen identities")
            report = root / "validation.json"
            report.write_text(json.dumps(dict(evidence_sha256={})))
            key = bytes(range(32))
            payload = bytes(3 * 224 * 224 * 4)
            active = root / "cleared_scratch/g5img_test.bin"
            durable = root / "derived_input_cache" / active.name
            durable.parent.mkdir()
            durable.write_bytes(b"GM2DIMGC" + struct.pack("<I", 1) + key +
                struct.pack("<QQ", 1, 3 * 224 * 224) + hashlib.sha256(payload).digest() + payload)
            prepared = root / "prepared.json"
            prepared.write_text(json.dumps(dict(caches=dict(model=dict(path=str(active),
                original_cache=str(root / "also_lost_original.bin"), key_sha256=key.hex(),
                payload_sha256=hashlib.sha256(payload).hexdigest())))))
            runtime = dict(status="G10_OPTIMIZED_RUNNER_VERIFIED", runner=str(runner),
                runner_sha256=sha(runner), assets_sha256=sha(assets), inventory_sha256=sha(inventory),
                validation=str(report), validation_sha256=sha(report),
                prepared=str(prepared), prepared_sha256=sha(prepared))
            (root / "runtime_optimization.json").write_text(json.dumps(runtime))
            self.assertEqual(validated_runtime(root), runtime)
            self.assertTrue(active.is_symlink())
            self.assertEqual(active.resolve(), durable)
            active.unlink()
            with durable.open("r+b") as destination:
                destination.seek(-1, 2)
                destination.write(b"\x01")
            with self.assertRaises(RuntimeError):
                validated_runtime(root)
            self.assertFalse(active.exists())

    def test_optimized_runner_retains_fault_level_seed_and_preprocessing(self):
        asset = dict(runner="/original", workload="g7v2_imagenet1k_resnet50",
                     runner_passthrough=["--class-count", "1000", "--preprocess", "canonical",
                                         "--image-cache-dir", "/old_cache"])
        assets = dict(models=dict(resnet50=asset), samples="/same_images.csv")
        args = (assets, "resnet50", dict(gpu_source_level="L3"), Path("/same_candidate"), Path("/out"), 0, 123)
        original = gpu_command(*args)
        optimized = gpu_command(*args, runtime=dict(runner="/optimized", cache_dir="/new_cache"))
        expected = ["/optimized" if x == "/original" else "/new_cache" if x == "/old_cache" else x
                    for x in original]
        self.assertEqual(optimized, expected)

    def test_infrastructure_and_gpu_deaths_are_not_host_due(self):
        summary = dict(lost_event_count=0,
            failures=["segment failed closed: runner did not reach the campaign gate"],
            segment_details=[dict(runner_returncode_before_cleanup=-6)])
        runtime = "GPU_M2D_EVENT,event=RUNTIME_BEGIN,\n"
        text = runtime + "TensorRT engine deserialization failed"
        self.assertEqual(host_failure(summary, text, 1), "HOST_DESERIALIZE_FAIL")
        self.assertEqual(host_failure(summary, runtime, 1), "HOST_ABORT")
        self.assertEqual(host_failure(summary, runtime + "required binding is absent: data", 1),
                         "HOST_INTERFACE_FAIL")
        self.assertIsNone(host_failure(summary, text, 0))
        self.assertIsNone(host_failure(dict(summary, lost_event_count=1), text, 1))
        self.assertIsNone(host_failure(dict(summary, failures=["snapshot coverage failure"]), text, 1))
        self.assertIsNone(host_failure(summary, text + "\nGPU_M2D_EVENT,event=TRIAL_BEGIN,", 1))
        alive = dict(summary, segment_details=[dict(runner_alive_before_cleanup=True)])
        self.assertIsNone(host_failure(alive, runtime, 1))
        timeout = dict(summary, segment_details=[dict(campaign_gate_timeout=True)])
        self.assertEqual(host_failure(timeout, runtime, 1), "HOST_TIMEOUT")
        pending = dict(summary, segment_details=[dict(campaign_gate_timeout=True,
                                                     runner_alive_after_cleanup=True)])
        self.assertIsNone(host_failure(pending, runtime, 1))
        self.assertIsNone(host_failure(pending, text, 1))
        mismatch = runtime + "G8 residency pass was not neutral (clean-pass mismatch)"
        self.assertIsNone(host_failure(alive, mismatch, 1))
        self.assertEqual(host_failure(alive, mismatch, 1, True), "HOST_UNSTABLE_REFERENCE")
        self.assertIsNone(host_failure(dict(alive, lost_event_count=1), mismatch, 1, True))

    def check_initial_cuda_fatal_is_scoped(self, error):
        summary = dict(status="FAIL_CLOSED", trials_requested=1, lost_event_count=0,
            failures=["segment failed closed: runner did not reach the campaign gate"],
            segment_details=[dict(runner_returncode_before_cleanup=1,
                runner_returncode_after_cleanup=1, runner_alive_after_cleanup=False)])
        text = ("GPU_M2D_EVENT,event=RUNTIME_BEGIN,\n"
                "GPU_M2D_EVENT,event=CLEAN_PASS_BEGIN,\n"
                "GPU_M2D_G1_5_FAIL: synchronize inference stream failed: "
                f"{error}\n")
        self.assertEqual(host_failure(summary, text, 4), "HOST_PROCESS_FATAL")
        self.assertIsNone(host_failure(summary, text, 0))
        self.assertIsNone(host_failure(dict(summary, lost_event_count=1), text, 4))
        self.assertIsNone(host_failure(dict(summary, failures=["observer setup failed"]), text, 4))
        for marker in ("CLEAN_PASS_END", "L2_PROBE_PASS_BEGIN", "CAMPAIGN_GATE_WAIT",
                       "CAMPAIGN_WORK_BEGIN", "TRIAL_BEGIN"):
            with self.subTest(marker=marker):
                self.assertIsNone(host_failure(summary, text + f"event={marker},\n", 4))
        self.assertIsNone(host_failure(summary, text.replace("event=CLEAN_PASS_BEGIN,", ""), 4))
        self.assertIsNone(host_failure(summary,
            text.replace("GPU_M2D_G1_5_FAIL: synchronize inference stream failed:",
                         "TensorRT: stream destruction failed:"), 4))
        for code in (0, 124):
            changed = dict(summary, segment_details=[dict(runner_returncode_before_cleanup=code,
                runner_returncode_after_cleanup=code, runner_alive_after_cleanup=False)])
            self.assertIsNone(host_failure(changed, text, 4))
        alive = dict(summary, segment_details=[dict(runner_returncode_before_cleanup=1,
            runner_returncode_after_cleanup=1, runner_alive_after_cleanup=True)])
        self.assertIsNone(host_failure(alive, text, 4))

    def test_illegal_instruction_is_host_fatal_only_in_the_initial_clean_pass(self):
        self.check_initial_cuda_fatal_is_scoped("an illegal instruction was encountered")

    def test_misaligned_address_is_host_fatal_only_in_the_initial_clean_pass(self):
        self.check_initial_cuda_fatal_is_scoped("misaligned address")

    def test_address_space_error_is_host_fatal_only_in_the_initial_clean_pass(self):
        self.check_initial_cuda_fatal_is_scoped("operation not supported on global/shared address space")

    def test_host_damage_is_compared_with_pristine_not_candidate_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = root / "trial.csv"
            detail = root / "detail.csv"
            write_csv(trial, [dict(injected_outcome="BENIGN")])
            # The GPU injector calls this benign relative to the already-damaged
            # Host candidate. End-to-end predictions all disagree with pristine.
            write_csv(detail, [dict(image_index=i, evaluated="1", clean_class="2",
                injected_class="2", injected_probability="0.9") for i in range(10000)])
            golden = [dict(image_index=i, label="1", clean_class="1", clean_probability="0.9")
                      for i in range(10000)]
            result = measure_gpu_run(dict(status="G5_CAMPAIGN_VERIFIED", trials_requested=1,
                images_per_trial=10000, process_fatal_count=0,
                trial_result_output=str(trial), image_detail_output=str(detail)), golden)
            self.assertEqual(result["outcome"], "SDC_TOP1")
            self.assertEqual(result["top1_pct"], 0)
            self.assertEqual(result["changed_top1_images_vs_pristine"], 10000)

    def test_missing_and_pending_are_not_counted_as_failures(self):
        records = [dict(trial_index=i, status="JOINT_TRIAL_VERIFIED", outcome=outcome,
                       completed=completed, top1_pct=accuracy)
                   for i, (outcome, completed, accuracy) in enumerate([
                       ("BENIGN", True, 100), ("SDC_TOP1", True, 0),
                       ("HOST_DESERIALIZE_FAIL", False, None), ("GPU_PROCESS_FATAL", False, None)])]
        records.append(dict(trial_index=4, status="PROTOCOL_UNRESOLVED",
                            outcome="HOST_DYNAMIC_DELIVERY_REQUIRED", completed=False, top1_pct=None))
        result = point_stats(records, 5)
        self.assertEqual(result["normal_trials"], 2)
        self.assertEqual(result["conditional_top1_pct"], 50)
        self.assertEqual(result["effective_top1_observed_pct"], 25)
        self.assertIsNone(result["effective_top1_pct"])
        self.assertEqual(result["effective_top1_requested_lower_bound_pct"], 20)
        self.assertEqual(result["effective_top1_requested_upper_bound_pct"], 40)
        self.assertEqual(result["protocol_missing_trials"], 1)
        self.assertEqual(result["gpu_injection_trials"], 3)
        self.assertAlmostEqual(result["gpu_crash_pct_of_gpu_injection_trials"], 100 / 3)
        self.assertEqual(point_stats([], 100)["pending_trials"], 100)
        with self.assertRaises(RuntimeError):
            point_stats(records + [records[0]], 6)


if __name__ == "__main__":
    unittest.main()
