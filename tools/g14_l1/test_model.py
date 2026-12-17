"""Offline checks of residency, load-value delivery and the binary work file."""
import tempfile
import unittest
from pathlib import Path

from model import (ASYNC_READ, Access, BYPASS, LOAD, LOOKUP_ONLY, STORE, GUARD, HEADER, RECORD,
                   plan, read_trace, replay, write_delivery, write_zero_delivery)

BASE = 0x1000
REGION = [(BASE, BASE + 4)]


def access(time, address=BASE, sm=0, launch=1, ordinal=0, kind=LOAD):
    return Access(time, address, 17, sm, launch, sm, ordinal, 4, kind)


class L1ModelTests(unittest.TestCase):
    def test_private_replicas_bypass_overwrite_and_kernel_end(self):
        records = [
            access(10), access(11, sm=1),
            access(20, ordinal=1, kind=BYPASS),
            access(30, ordinal=2), access(32, sm=1, ordinal=1),
            access(40, ordinal=3, kind=STORE), access(50, ordinal=4),
            access(70, launch=2), access(80, launch=2, ordinal=1),
        ]
        periods, ticks = replay(records, 32, 1, 1)
        self.assertEqual(ticks, 52)
        sm0 = [p for p in periods if p.sm == 0]
        self.assertEqual([(p.start, p.end) for p in sm0], [(10, 40), (50, 51), (70, 81)])
        self.assertEqual([a.tick for a in sm0[0].reads], [30])
        sm1 = [p for p in periods if p.sm == 1][0]
        self.assertEqual([a.tick for a in sm1.reads], [32])
        self.assertEqual(sm1.end, 33)

    def test_lru_and_ineligible_traffic(self):
        records = [access(10), access(11, BASE + 32, ordinal=1),
                   access(12, ordinal=2), access(13, BASE + 64, ordinal=3),
                   access(14, BASE + 32, ordinal=4)]
        periods, _ = replay(records, 32, 1, 2)
        conflict = [p for p in periods if p.base == BASE + 32]
        self.assertEqual([(p.start, p.end, len(p.reads)) for p in conflict], [(11, 13, 0), (14, 15, 0)])

    def test_exposure_callback_uses_same_lifetimes_without_consumer_metadata(self):
        records = [
            access(10), access(15, BASE + 32, ordinal=1, kind=LOOKUP_ONLY),
            access(20, ordinal=2, kind=LOOKUP_ONLY),
            access(25, ordinal=3), access(30, BASE + 64, ordinal=4)
        ]
        normal, duration = replay(records, 32, 1, 1)
        measured = []
        periods, measured_duration = replay(records, 32, 1, 1, on_close=measured.append)
        self.assertFalse(periods)
        self.assertEqual(duration, measured_duration)
        expected = [(BASE, 10, 30), (BASE + 64, 30, 31)]
        self.assertEqual([(p.base, p.start, p.end) for p in normal], expected)
        self.assertEqual([(p.base, p.start, p.end) for p in measured], expected)
        self.assertEqual(len(normal[0].reads), 1)
        self.assertFalse(measured[0].reads)

    def test_roundtrip_plan_masks_only_matching_reads(self):
        records = [access(10), access(10, sm=1),
                   access(35, ordinal=1), access(35, sm=1, ordinal=1),
                   access(50, ordinal=2, kind=STORE),
                   access(51, sm=1, ordinal=2, kind=STORE)]
        report, masks = plan(records, REGION, 0.5, 7, 32, 1, 1)
        self.assertEqual(report['duration_ticks'], 42)
        self.assertEqual(report['exposure_bit_ticks'], (40 + 41) * 32)
        self.assertGreater(report['read_visible_events'], 0)
        self.assertLess(report['read_visible_events'], report['planned_events'])
        self.assertEqual(set(masks), {(1, 0, 1), (1, 1, 1)})
        backing = 0xAA55
        # Independently accumulate all the SBU masks that can reach each consumer.
        for record in records:
            expected = 0
            if record.kind == LOAD and record.ordinal > 0:
                for event in report['events']:
                    if event['sm'] == record.sm and event['start'] < record.tick:
                        expected ^= 1 << (8 * (event['address'] - BASE) + event['bit'])
            key = (record.launch, record.thread, record.ordinal)
            self.assertEqual(masks.get(key, 0), expected)
            observed = backing ^ masks.get(key, 0)
            self.assertEqual(observed, 0xAA55 ^ expected)
            self.assertEqual(backing, 0xAA55)
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory, 'reference.bin')
            trace.write_bytes(b''.join(RECORD.pack(*vars(a).values()) for a in records))
            self.assertEqual(read_trace(trace), records)
            expected = Path(directory, 'expected-zero.l1plan')
            zero = Path(directory, 'streamed-zero.l1plan')
            write_delivery(expected, records, {})
            self.assertEqual(write_zero_delivery(zero, trace), {1})
            self.assertEqual(zero.read_bytes(), expected.read_bytes())
            output = Path(directory, 'trial_0.l1plan')
            with self.assertRaisesRegex(ValueError, 'guarded'):
                write_delivery(output, records, masks)
            write_delivery(output, records, masks, guards=[(BASE, 0, 1), (BASE, 1, 1)])
            blob = output.read_bytes()
            self.assertEqual(HEADER.unpack_from(blob), (b'M2DL1V5\0', 32, 1, 1, 2, 6, 0))
            self.assertEqual(GUARD.unpack_from(blob, HEADER.size), (BASE, 0, 1))
            self.assertEqual(GUARD.unpack_from(blob, HEADER.size + GUARD.size), (BASE, 1, 1))
            self.assertEqual(len(blob), HEADER.size + 2 * GUARD.size + len(records) * 64)

    def test_zero_and_same_tick_control(self):
        records = [access(10), access(10, ordinal=1), access(40, ordinal=2, kind=BYPASS)]
        report, masks = plan(records, REGION, 0, 1, 32, 1, 1)
        self.assertEqual(report['planned_events'], 0)
        self.assertFalse(masks)
        report, masks = plan(records, REGION, 0.5, 1, 32, 1, 1)
        self.assertGreater(report['planned_events'], 0)
        self.assertFalse(masks)
        self.assertEqual(report['read_visible_events'], 0)

    def test_bad_traces_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            replay([access(10), access(11)], 32, 1, 1)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            replay([access(10), access(20, ordinal=1),
                    access(15, sm=1, launch=2)], 32, 1, 1)

    def test_async_traffic_counts_toward_replacement_but_is_not_a_fault_target(self):
        records = [access(10), access(20, BASE + 32, ordinal=1, kind=ASYNC_READ),
                   access(30, BASE + 32, ordinal=2), access(40, ordinal=3)]
        periods, _ = replay(records, 32, 1, 1)
        self.assertEqual([p.end for p in periods if p.base == BASE], [20, 41])
        report, _ = plan(records, [(BASE, BASE + 64)], 0.25, 7, 32, 1, 1)
        self.assertEqual(report["exposure_bit_ticks"], 11 * 32 * 8)
        self.assertTrue(all(event["address"] < BASE + 32 for event in report["events"]))


if __name__ == '__main__':
    unittest.main()
