import json
from pathlib import Path
import tempfile
import unittest

from model import Access, HEADER, LOAD, STORE
from prepare_sparse import compact_plan, launch_geometries, source_pool
from verify_sparse import verify_sparse


class SparseDeliveryTests(unittest.TestCase):
    def test_fit_and_weight_an_unwritten_sector(self):
        loads = [Access(10, 0x1000, 1, 0, 1, 0, 0, 4, LOAD),
                 Access(30, 0x1000, 1, 0, 1, 32, 0, 4, LOAD)]
        geometry = [(32, 64, 16)]
        candidates, prefix = source_pool(loads, [(0x1000, 0x1020)], [0.25], geometry)
        self.assertEqual([row[-1] for row in candidates], [2, 0])
        self.assertEqual(prefix[-1], 64)
        written = Access(31, 0x1004, 2, 1, 1, 40, 0, 4, STORE)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            source_pool([*loads, written], [(0x1000, 0x1020)], [0.25], geometry)

    def test_partition_controls_eligible_set_and_plan_geometry(self):
        fractions = [0.25, 0.25]
        geometries = launch_geometries(dict(native_fraction_by_launch=fractions,
                                           shared_memory_partition_bytes_by_launch=[102400, 65536]))
        self.assertEqual(geometries, [(32, 64, 14), (32, 64, 32)])
        base = 0x1000
        loads = [
            Access(tag + 10, base + tag * 2048, 1, 0, launch, tag, 0, 4, LOAD)
            for launch in (1, 2) for tag in range(15)
        ]
        loads = [row if row.launch == 1 else
                 Access(row.tick + 100, row.address, row.pc, row.sm, row.launch,
                        row.thread, row.ordinal, row.width, row.kind) for row in loads]
        exposure = {}
        candidates, prefix = source_pool(loads, [(base, base + 15 * 2048)],
                                         fractions, geometries, exposure=exposure)
        self.assertEqual({row[1] for row in candidates}, {2})
        self.assertEqual(exposure[1]["eligible_bits"], 0)
        self.assertEqual(exposure[2]["eligible_bits"], prefix[-1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.l1plan"
            compact_plan(path, dict(base=base, address=base, delay_ticks=1,
                                    sm=0, launch=2, bit=0, reference_readers=1), geometries[1])
            self.assertEqual(HEADER.unpack_from(path.read_bytes())[1:4], geometries[1])

    def test_unreached_and_invisible_sources_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            schedule = dict(source_bits=2, ber=1e-6, estimated_effective_bits=2000000,
                            sources=[dict(trial=0, image=i) for i in (1, 10)])
            (folder / "l1_schedule.json").write_text(json.dumps(schedule))
            lines = ["M2D_L1_DELIVERY_BEGIN trial=0 image=1",
                     "M2D_L1_REPLAY_VERIFIED changed_loads=0",
                     "GPU_M2D_EVENT,event=TRIAL_INJECTED_END,trial_index=0,evaluated=3"]
            s = verify_sparse(folder, lines, 1)
            self.assertEqual((s["scheduled_sources"], s["invisible_sources"], s["unreached_sources"]),
                             (2, 1, 1))
            with self.assertRaisesRegex(ValueError, "source identities"):
                verify_sparse(folder, lines[-1:], 1)


if __name__ == "__main__":
    unittest.main()
