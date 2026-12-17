"""Reuse REMU's PFN-based DRAM generator and residency-aware SRAM sampler."""
from __future__ import annotations

import bisect
import collections
import csv
import fcntl
import gzip
import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path

from common import (ENGINE_BASE, PROJECT, REMU, atomic_json, external_module, host_rates,
                    logged, read_json, require, rows, seed_key, sha)
from storage import wait_for_space


def key_values(path: Path) -> dict:
    return dict(line.rstrip().split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def static_sram_effects(connection, transitions: dict, targets: set[int]):
    """Evaluate every read, including reads in later clean refill epochs."""
    visible, dynamic = set(), []
    for times in transitions.values():
        times.sort()
    for bit in sorted(targets):
        byte = bit // 8
        states = set()
        for epoch, time in connection.execute(
                "select episode,time from reads where line=? and byte<=? and byte+size>?",
                (byte // 64, byte, byte)):
            states.add(bisect.bisect_right(transitions.get((epoch, bit), ()), time) % 2)
        if states == {1}:
            visible.add(bit)
        elif states == {0, 1}:
            dynamic.append(bit)
    return visible, dynamic


def candidate_buffer(original: bytes, bits: list[int] | set[int]) -> bytearray:
    require(len(bits) == len(set(bits)) and
            all(0 <= bit < len(original) * 8 for bit in bits), "Invalid candidate XOR mask")
    candidate = bytearray(original)
    for bit in bits:
        candidate[bit // 8] ^= 1 << (bit % 8)
    actual = sum((int.from_bytes(original[i:i + (1 << 20)], "little") ^
                  int.from_bytes(candidate[i:i + (1 << 20)], "little")).bit_count()
                 for i in range(0, len(candidate), 1 << 20))
    require(actual == len(bits), "Candidate Hamming mismatch")
    return candidate


def materialize_candidate(root: Path, original: bytes, host: dict) -> Path:
    """One reusable on-disk slot, written only by the sequential GPU controller."""
    require(hashlib.sha256(original).hexdigest() == host["engine_sha256"], "Pristine Engine changed")
    candidate = candidate_buffer(original, host["joint_mask_bits"])
    require(len(host["joint_mask_bits"]) == host["actual_hamming"] and
            hashlib.sha256(candidate).hexdigest() == host["candidate_sha256"],
            "Reconstructed candidate differs from its registered plan")
    path = root / "runtime/candidate.engine"
    if path.parent.is_symlink():
        # The derived runtime slot may live on local scratch storage. A cleared
        # scratch directory is rebuilt before writing this trial's full Engine.
        path.parent.resolve().mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"candidate.engine.tmp.{os.getpid()}")
    temporary.write_bytes(candidate)
    temporary.chmod(0o444)
    os.replace(temporary, path)
    require(sha(path) == host["candidate_sha256"], "Runtime candidate write/read verification failed")
    atomic_json(path.parent / "active_candidate.json", dict(model=host["model"],
        level=host["level"]["level"], trial_index=host["trial_index"],
        candidate_sha256=host["candidate_sha256"], actual_hamming=host["actual_hamming"]))
    return path


def validate_dram(trial: Path, engine_size: int, target: int) -> set[int]:
    state = key_values(trial / "trial_state.txt")
    require(state.get("outcome") == "completed", f"DRAM generator failed: {state}")
    require(state.get("valid_injection") == "1" and int(state["actual_flip_bits"]) == target
            and state.get("source_engine_unchanged_after_injection") == "1",
            "DRAM actual Hamming/source preservation gate failed")
    pages = rows(trial / "page_mapping.csv")
    count = ((engine_size + (2 << 20) - 1) // (2 << 20)) * 512
    require(len(pages) == count, "Wrong HugeTLB page count")
    for i, page in enumerate(pages):
        require(int(page["page_index"]) == i and page["roundtrip_pass"] == "1", "Page roundtrip failed")
        pfn = int(page["pfn"], 16)
        require(int(page["pa_page"], 16) == pfn * 4096, "PFN/PA mismatch")
        head = int(pages[(i // 512) * 512]["pfn"], 16)
        require(head % 512 == 0 and pfn == head + i % 512, "HugeTLB PFNs are not contiguous")
    checkpoints = rows(trial / "pfn_stability.csv")
    require([r["checkpoint"] for r in checkpoints] ==
            ["after_forest_build", "before_injection", "after_injection", "final_inject_only"] and
            all(r["pass"] == "1" and int(r["failures"]) == 0 for r in checkpoints),
            "PFNs changed during DRAM generation")
    require(not rows(trial / "pfn_mismatches.csv"), "PFN mismatch log is nonempty")
    bits = set()
    by_event = collections.defaultdict(list)
    for r in rows(trial / "fault_bits.csv"):
        offset, bit = int(r["engine_offset"]), int(r["bit_index"])
        require(0 <= offset < engine_size and 0 <= bit < 8, "DRAM bit outside Engine")
        identity = offset * 8 + bit
        require(identity not in bits, "Duplicate DRAM bit")
        bits.add(identity)
        by_event[r["event_id"]].append(r)
        page = pages[offset // 4096]
        require(int(r["pa"], 16) == int(page["pa_page"], 16) + offset % 4096 and
                int(r["va"], 16) == int(page["va_page"], 16) + offset % 4096,
                "DRAM offset/VA/PA mismatch")
        pa = int(r["pa"], 16)
        expected_da = pa if pa < 2 << 30 else pa - (2 << 30)
        da = (int(r["domain"]) << 34 | int(r["row"]) << 18 |
              int(r["bank"]) << 15 | int(r["channel"]) << 14 |
              int(r["column"]) << 4 | int(r["byte_lane"]))
        require(da == int(r["da"], 16) == expected_da, "Logical DRAM/PA reverse mapping mismatch")
        require(int(r["byte_before"]) ^ int(r["byte_after"]) == 1 << bit,
                "Actual DRAM XOR did not match the selected bit")
    require(len(bits) == target, "DRAM source transition count mismatch")
    event_rows = rows(trial / "events.csv")
    require(len(event_rows) == len(by_event), "DRAM event ledger differs from bit records")
    for event in event_rows:
        members = by_event[event["event_id"]]
        require(event["adjacency_valid"] == "1" and len(members) == int(event["multiplicity"]),
                "DRAM MCU multiplicity/adjacency mismatch")
        for i, (left, right) in enumerate(zip(members, members[1:])):
            require(all(left[k] == right[k] for k in
                        ("domain", "channel", "bank", "byte_lane", "bit_index")),
                    "DRAM MCU crossed a domain/channel/bank/bit lane")
            delta = (abs(int(left["row"]) - int(right["row"])),
                     abs(int(left["column"]) - int(right["column"])))
            axis = event["axis_1" if i == 0 else "axis_2"]
            require(axis in ("ROW", "COLUMN") and delta == ((1, 0) if axis == "ROW" else (0, 1)),
                    "DRAM MCU is not the selected nearest-neighbor path")
    return bits


class HostSampler:
    def __init__(self, root: Path, model: str):
        self.root, self.model = root, model
        self.assets = read_json(root / "assets.json")
        self.asset = self.assets["models"][model]
        self.master_seed = self.assets["master_seed"]
        self.trace_root = root / "host_traces" / model
        self.trace = read_json(self.trace_root / "trace.json")
        require(self.trace["status"] == "HOST_TRACE_VERIFIED" and
                self.trace["engine_sha256"] == self.asset["engine_sha256"], "Host trace identity mismatch")
        for path, digest in self.trace["evidence_sha256"].items():
            require(sha(Path(path)) == digest, f"Host evidence changed: {path}")
        self.source = REMU / "joint_memory_faults/cache_trace/generate_step7_sram_fault_plans.py"
        self.sram = external_module("g10_remu_sram", self.source)
        self.original = Path(self.asset["engine"]).read_bytes()
        require(hashlib.sha256(self.original).hexdigest() == self.asset["engine_sha256"],
                "Clean Engine identity mismatch")
        self.episodes, self.slots, self.starts = [], {}, {}
        self.episode_rows = {}
        cumulative = 0
        with gzip.open(self.trace["episodes"], "rt", newline="") as source:
            for r in csv.DictReader(source):
                size = int(r["eligible_bits"])
                duration = int(r["residency_duration_ns"])
                require(int(r["bit_time_exposure_bit_ns"]) == size * duration, "Episode bit-time mismatch")
                cumulative += size * duration
                e = self.sram.Episode(
                    int(r["episode_id"]), int(r["residency_epoch"]), int(r["fill_sequence"]),
                    int(r["engine_line_index"]), int(r["line_address"]), int(r["set"]), int(r["way"]),
                    int(r["eligible_byte_start"]), int(r["eligible_byte_end_exclusive"]), size,
                    int(r["fill_time_ns"]), int(r["close_time_ns"]), duration, size * duration, cumulative)
                self.episodes.append(e)
                self.slots.setdefault((e.set_index, e.way), []).append(e)
                self.episode_rows[e.episode_id] = r
        self.total_exposure = cumulative
        expected = self.trace["residency_summary"]["exposure"]["sum_episode_B_times_tau_bit_ns"]
        require(cumulative == expected, "Total Host exposure mismatch")
        self.cumulative = [e.cumulative_exposure_bit_ns for e in self.episodes]
        for slot, values in self.slots.items():
            values.sort(key=lambda e: e.fill_time_ns)
            require(all(a.close_time_ns <= b.fill_time_ns for a, b in zip(values, values[1:])),
                    "Overlapping cache slot residencies")
            self.starts[slot] = [e.fill_time_ns for e in values]
        self.by_id = {e.episode_id: e for e in self.episodes}
        self.connection = self.build_read_index()
        self.read_lock = threading.Lock()

    def build_read_index(self):
        path = self.trace_root / "reads.sqlite"
        identity = self.trace_root / "reads_index.json"
        expected = {"canonical_sha256": sha(Path(self.trace["canonical_csv"])),
                    "episodes_sha256": sha(Path(self.trace["episodes"]))}
        if identity.exists():
            frozen = read_json(identity)
            require(all(frozen[k] == v for k, v in expected.items()) and
                    sha(path) == frozen["sqlite_sha256"], "Host read index changed")
            return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        temporary = path.with_suffix(f".tmp.{os.getpid()}")
        connection = sqlite3.connect(temporary)
        connection.execute("pragma journal_mode=off")
        connection.execute("create table reads(line integer, episode integer, time integer, byte integer, size integer, seq integer)")
        line_episodes = collections.defaultdict(list)
        for e in self.episodes:
            r = self.episode_rows[e.episode_id]
            line_episodes[e.engine_line_index].append((int(r["fill_line_touch_sequence"]),
                int(r["close_line_touch_sequence_exclusive"]), e.episode_id))
        for values in line_episodes.values():
            values.sort()
        line_starts = {k: [x[0] for x in v] for k, v in line_episodes.items()}
        touch = 0
        batch = []
        with gzip.open(self.trace["canonical_csv"], "rt", newline="") as source:
            for r in csv.DictReader(source):
                require(r["access_type"] == "read", "Non-read Host trace operand")
                byte, size = int(r["engine_byte_start"]), int(r["size_bytes"])
                end = min(byte + size, len(self.original))
                for line in range(byte // 64, (end - 1) // 64 + 1):
                    touch += 1
                    index = bisect.bisect_right(line_starts[line], touch) - 1
                    start, close, epoch = line_episodes[line][index]
                    require(start <= touch < close, "Read assigned to a stale cache epoch")
                    low, high = max(byte, line * 64), min(end, (line + 1) * 64)
                    batch.append((line, epoch, int(r["normalized_elapsed_ns"]), low,
                                  high - low, int(r["global_sequence"])))
                    if len(batch) >= 10000:
                        connection.executemany("insert into reads values (?,?,?,?,?,?)", batch)
                        batch.clear()
        connection.executemany("insert into reads values (?,?,?,?,?,?)", batch)
        require(touch == self.trace["residency_summary"]["counts"]["cache_line_touches"],
                "Host indexed read count mismatch")
        connection.execute("create index reads_line on reads(line)")
        connection.commit()
        connection.close()
        os.replace(temporary, path)
        atomic_json(identity, {**expected, "sqlite_sha256": sha(path), "line_touches": touch})
        return sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def sram_plan(self, level: dict, trial: int):
        rates = host_rates(float(level["host_dram_ber"]), float(level["host_sram_reference_ber"]),
                           self.trace["duration_ns"], len(self.original) * 8, self.total_exposure)
        cumulative_budget = 0
        cumulative_counts = dict(SBU=0, MCU2=0, MCU3=0)
        for index in range(trial + 1):
            key = seed_key(self.master_seed, self.model, self.asset["engine_sha256"],
                           level["level"], index, "host_sram")
            budget = self.sram.poisson_ptrs(rates["sram_poisson_mean"], self.sram.CounterUniform(key, "poisson"))
            counts = self.sram.category_counts(budget, cumulative_budget, cumulative_counts)
            cumulative_budget += budget
            for name, value in counts.items():
                cumulative_counts[name] += value
        events = [self.sram.select_event(i, kind, key, self.episodes, self.cumulative,
                    self.total_exposure, self.slots, self.starts, self.by_id, ENGINE_BASE)
                  for i, kind in enumerate(self.sram.shuffled_classes(counts, key))]
        require(sum(len(e["members"]) for e in events) == budget, "SRAM transition count mismatch")
        transitions = collections.defaultdict(list)
        targets = set()
        for event in events:
            for member in event["members"]:
                bit = member["engine_bit_offset"]
                require(0 <= bit < len(self.original) * 8, "SRAM member outside Engine")
                require(member["residency_fill_time_ns"] <= event["event_time_ns"] <
                        member["residency_close_time_ns_exclusive"], "SRAM event outside residency")
                require(member["logical_bank"] == member["way"] and member["array_row"] == member["set"]
                        and member["array_column"] == member["line_byte"] * 8 + member["bit_index"],
                        "SRAM logical coordinate mismatch")
                expected_bit = (member["line_address"] * 64 + member["line_byte"] - ENGINE_BASE) * 8 + member["bit_index"]
                require(bit == expected_bit, "SRAM coordinate/Engine reverse mapping mismatch")
                transitions[member["episode_id"], bit].append(event["event_time_ns"])
                targets.add(bit)
        with self.read_lock:
            visible, dynamic = static_sram_effects(self.connection, transitions, targets)
        return dict(seed_sha256=key.hex(), sampler_source_sha256=sha(self.source),
                    rates=rates, source_transitions=budget,
                    composition=counts, events=events, visible_static_bits=sorted(visible),
                    dynamic_bits=dynamic)

    def dram_plan(self, level: dict, trial: int, out: Path, rates: dict) -> set[int]:
        key = seed_key(self.master_seed, self.model, self.asset["engine_sha256"], level["level"], trial, "host_dram")
        target = self.sram.poisson_ptrs(rates["dram_poisson_mean"], self.sram.CounterUniform(key, "poisson"))
        binary = REMU / "tests/stage11/build_common_exposure_step8/stage11_trial"
        roi = out / "engine_roi.json"
        atomic_json(roi, dict(schema_version=1, coordinate="serialized_engine_byte_offset",
            interval_semantics="half_open", engines={"int8_ptq": dict(path=self.asset["engine"],
            sha256=self.asset["engine_sha256"], size_bytes=len(self.original),
            overall_engine=dict(start=0, end=len(self.original)))}))
        config = out / "dram_config.json"
        atomic_json(config, dict(schema_version=2, model=self.model, master_seed=self.master_seed,
            engine_roi_config=str(roi), error_model_config=str(REMU / "tests/stage10/error_models.yaml"),
            dram_mapping=str(REMU / "tests/stage5/lpddr4_nx_16g_host512_explicit_domain.yaml"),
            host_segments=str(REMU / "raw_results/address_mapping/pa_da/host_dram_segments.csv"),
            probe_inputs=self.assets["samples"], evaluation_inputs=self.assets["samples"],
            clean_predictions={"int8_ptq": self.asset["golden_pass"]},
            runtime=dict(base_page_size=4096, engine_buffer_policy="explicit_hugetlb_2mb",
                         hugetlb_page_size=2 << 20, max_attempts_per_event=1000000),
            policies=dict(require_hugetlb_pfn_contiguity=True)))
        directory = out / "dram"
        directory.mkdir(exist_ok=True)
        if not (directory / "trial_state.txt").exists():
            command = ["sudo", "-n", str(PROJECT / "scripts/run_g2_observer_probe.sh"),
                "--api", "g10hostdram", "--root", str(self.root), "--config", str(config),
                "--ber", level["host_dram_ber"], "--trial-id", out.name,
                "--replicate-index", str(trial),
                "--seed-namespace", "G10_HOST_DRAM_" + self.asset["engine_sha256"] + "_" + level["level"],
                "--target-flip-bits", str(target), "--output-dir", str(directory)]
            require(logged(command, out / "dram.log") == 0, f"Host DRAM generation failed; see {out}")
        bits = validate_dram(directory, len(self.original), target)
        atomic_json(out / "dram_audit.json", dict(status="PFN_DRAM_PLAN_VERIFIED", source_bits=target,
                    poisson_seed_sha256=key.hex(), generator_sha256=sha(binary),
                    faults_sha256=sha(directory / "fault_bits.csv")))
        return bits

    def prepare_trial(self, level: dict, trial: int) -> dict:
        directory = self.root / "trials" / self.model / level["level"] / f"t{trial:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "host.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._prepare_trial(level, trial)

    def _prepare_trial(self, level: dict, trial: int) -> dict:
        out = self.root / "trials" / self.model / level["level"] / f"t{trial:03d}"
        out.mkdir(parents=True, exist_ok=True)
        manifest = out / "host.json"
        if manifest.exists():
            result = read_json(manifest)
            require(result["engine_sha256"] == self.asset["engine_sha256"] and result["trial_index"] == trial
                    and result["level"] == level and result["master_seed"] == self.master_seed,
                    "Host resume identity mismatch")
            for path, digest in result["evidence_sha256"].items():
                require(sha(Path(path)) == digest, f"Host trial evidence changed: {path}")
            return result
        wait_for_space(self.root)
        sram = self.sram_plan(level, trial)
        atomic_json(out / "sram.json", sram)
        dram = self.dram_plan(level, trial, out, sram["rates"])
        result = dict(model=self.model, level=level, trial_index=trial, master_seed=self.master_seed,
            engine_sha256=self.asset["engine_sha256"], host_dram_source_bits=len(dram),
            host_sram_source_transitions=sram["source_transitions"],
            host_sram_static_visible_bits=len(sram["visible_static_bits"]),
            evidence_sha256={str(out / "sram.json"): sha(out / "sram.json"),
                             str(out / "dram_audit.json"): sha(out / "dram_audit.json")})
        if sram["dynamic_bits"]:
            result.update(status="HOST_DYNAMIC_DELIVERY_REQUIRED", dynamic_bits=sram["dynamic_bits"])
        else:
            bits = dram ^ set(sram["visible_static_bits"])
            candidate = candidate_buffer(self.original, bits)
            result.update(status="HOST_CANDIDATE_VERIFIED",
                          candidate=str(self.root / "runtime/candidate.engine"),
                          candidate_delivery="on_demand_from_pristine_plus_joint_mask",
                          candidate_sha256=hashlib.sha256(candidate).hexdigest(), actual_hamming=len(bits),
                          joint_mask_bits=sorted(bits))
        atomic_json(manifest, result)
        return result
