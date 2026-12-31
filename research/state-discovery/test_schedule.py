import unittest
from math import ceil, log

import numpy as np

from risk import survival
from schedule import Selector, monitor, timing
from scheduleaudit import replay
from watch import first_crossing


class ScheduleChecks(unittest.TestCase):
    def test_switch_and_cap(self):
        p = Selector("active", 75)
        p.update(True)
        self.assertEqual(p.next, 0)
        p.update(False)
        self.assertEqual(p.next, 1)
        for _ in range(49):
            p.update(False)
        self.assertEqual(p.next, 1)
        p.update(False)
        self.assertEqual(p.next, 2)

    def test_original_order_matches_old_alarm(self):
        gen = np.random.default_rng(803)
        bits = gen.integers(0, 2, size=4500)
        bits[1110::75] = 1
        stream = iter(bits)
        t, trace = monitor("cycle", 75, lambda k: next(stream))
        self.assertEqual(t, first_crossing(bits, 75))
        self.assertEqual(t, replay(trace, "cycle"))

    def test_stop_before_next_query(self):
        expected = ceil(log(30000) / log(1.9))
        stream = iter([1] * expected)
        t, trace = monitor("active", 75, lambda i: next(stream))
        self.assertEqual(t, expected)
        self.assertEqual(replay(trace, "active"), expected)
        with self.assertRaises(ValueError):
            replay("03" + trace[2:], "active")

    def test_count_fair_paths(self):
        counts = survival(20)
        first = ceil(log(30000) / log(1.9))
        self.assertEqual(counts[first - 2], 2 ** (first - 1))
        self.assertEqual(counts[first - 1], 2**first - 2)
        self.assertEqual(counts[-1], 1048556)

    def test_charge_for_measurements(self):
        s = {
            "alarm": 105,
            "reads": {"A": [1, 1, 1]},
            "action": "revised",
            "exact": True,
        }
        self.assertEqual(timing(s, 100)["done"], 13)
        self.assertIsNone(timing(s, 105)["done"])
        self.assertIsNone(timing(dict(s, exact=False), 100)["done"])
