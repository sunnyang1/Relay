import unittest
from math import ceil, log

import numpy as np

from change import splits
from domain import Machine
from streamaudit import exact_alarm
from watch import first_crossing, questions, repair
from world import draw, mismatch

OLD = Machine(((1, 0), (2, 1), (3, 2), (0, 3)), (-1.0, -1.0, -1.0, 1.0))


class StreamChecks(unittest.TestCase):
    def test_stops_before_future(self):
        until = (ceil(log(30000) / log(1.9)) - 1) * 75 + 1
        for bit in (True, False):

            def observed(bit=bit):
                yield from [bit] * until
                raise AssertionError("read past alarm")

            self.assertEqual(first_crossing(observed(), 75), until)
            self.assertIsNone(first_crossing([bit] * (until - 1), 75))

    def test_exact_scan_including_late_changes(self):
        gen = np.random.default_rng(71)
        for k in (0, 500, 917, 1781, 4500):
            bits = gen.integers(2, size=4500, dtype=np.uint8)
            bits[k::75] = 1
            t = first_crossing(bits, 75)
            n = t or 4500
            self.assertEqual(exact_alarm(np.packbits(bits[:n]).tobytes().hex(), n), t)

    def test_noisy_null_cannot_force_revision(self):
        alert = questions(OLD)[0]
        for source, reason in (
            (OLD.output, "unconfirmed"),
            (lambda s: 0.0, "uncertain"),
        ):
            fixed, status, ev = repair(OLD, alert, source)
            self.assertEqual(fixed, OLD)
            self.assertEqual(status, reason)
            self.assertLessEqual(ev.used, 40)

    def test_unknown_graph_with_different_transitions(self):
        gen = np.random.default_rng(991)
        menu = questions(OLD)
        self.assertEqual(len(menu), 75)
        for truth in [*splits(OLD), *(draw(5, gen) for _ in range(24))]:
            alert = next(
                (q for q in menu if len(set(map(truth.output, q.pair()))) == 2), None
            )
            self.assertIsNotNone(alert)
            new, status, table = repair(OLD, alert, truth.output)
            self.assertEqual(status, "revised")
            self.assertEqual(len(new.levels), 5)
            self.assertIsNone(mismatch(new, truth))
            self.assertLessEqual(max(map(len, table.labels)), 8)
            self.assertLessEqual(table.used, 1800)
