import unittest
from dataclasses import replace

import numpy as np

from analysis import compare, wilson
from catalog import Library
from domain import Machine, Read, encoded, word
from evidence import SINGLE, Evidence, ask, estimate, suffix_average
from induce import discover, ideal, witnesses
from world import Trial, conflict, minimal, mismatch, score

OFF = Machine(((0, 0),), (-1.0,))
PARITY = Machine(((1, 0), (0, 1)), (-1.0, 1.0))
THREE = Machine(((1, 0), (2, 1), (0, 2)), (-1.0, -1.0, 1.0))


class DeviceChecks(unittest.TestCase):
    def test_literal_commands(self):
        self.assertEqual(
            [word(i) for i in range(7)], ["", "A", "B", "AA", "AB", "BA", "BB"]
        )
        self.assertEqual(encoded("BA"), 5)
        self.assertEqual(THREE.output("ABBA"), 1)
        self.assertEqual(THREE.output("ABBAA"), -1)
        np.testing.assert_equal(THREE.values(2), [-1, -1, -1, 1, -1, -1, -1])

    def test_shortest_counterexample(self):
        self.assertEqual(mismatch(OFF, THREE), "AA")
        self.assertEqual(mismatch(OFF, Machine(((0, 0),), (0.1,))), "")
        duplicate = Machine(((1, 0), (0, 0)), (-1.0, -0.1))
        self.assertIsNone(mismatch(OFF, duplicate))
        self.assertFalse(minimal(duplicate))
        self.assertTrue(minimal(THREE))
        self.assertFalse(minimal(Machine(((0, 0), (1, 1)), (-1.0, 1.0))))

    def test_score_tie_and_decision(self):
        truth = PARITY.values(11)
        self.assertEqual(score(truth, truth), {"mse": 0, "regret": 0})
        self.assertEqual(score(truth, -truth), {"mse": 4, "regret": 2})
        self.assertEqual(score(truth, truth * 0), {"mse": 1, "regret": 1})
        self.assertIsNone(conflict(truth))
        left, right = conflict(THREE.values(11))
        self.assertEqual(left[-6:], right[-6:])
        self.assertEqual(THREE.output(left), THREE.output(right))
        self.assertTrue(
            all(
                min(THREE.output(left + x), THREE.output(right + x)) < 0
                for x in ("AA", "AB", "BA", "BB")
            )
        )

    def test_sensor_and_probe_isolation(self):
        origin = Trial.sample(117, "n3", 0)
        blind = replace(origin, truth=OFF, noise=np.zeros_like(origin.noise))
        log = blind.collect(lambda previous: 0)
        self.assertEqual(len(log), 381)
        self.assertEqual({r.index for r in log[:127]}, set(range(127)))
        self.assertEqual(set(log[127:]), {Read(0, -1)})
        self.assertRaises(ValueError, blind.collect, lambda previous: 127)
        self.assertRaises(ValueError, Read, 0, np.nan)
        self.assertEqual(origin.collect(), Trial.sample(117, "n3", 0).collect())


class EvidenceChecks(unittest.TestCase):
    def test_gaussian_update(self):
        data = Evidence.from_log((Read(0, 1), Read(1, 0), Read(0, 1.5)))
        self.assertAlmostEqual(data.means()[0], 2.5 / 2.7225)
        _, model = estimate(SINGLE, data)
        self.assertAlmostEqual(model.output("BAA"), 2.5 / 3.7225)
        self.assertAlmostEqual(
            data.log_factor()[0],
            0.5 * (6.25 / (0.7225 * 2.7225) - np.log(2.7225 / 0.7225)),
        )
        self.assertEqual(
            ask(tuple(Read(i, 0.001 if i == 9 else -1) for i in range(127))), 9
        )

    def test_suffix_pooling(self):
        data = Evidence.from_log(tuple(Read(i, 1 if i % 2 else -1) for i in range(127)))
        y = suffix_average(data)
        self.assertEqual(y.shape, (4095,))
        self.assertGreater(y[encoded("BBBBBBBBA")], 0.9)
        self.assertLess(y[encoded("AAAAAAAAB")], -0.9)
        self.assertEqual(y[encoded("AAAAAAAAB")], y[encoded("BBBAAAAAB")])
        np.testing.assert_equal(suffix_average(Evidence.from_log(())), 0)


class ConstructionChecks(unittest.TestCase):
    def test_create_delayed_distinction(self):
        records = tuple(Read(i, float(y)) for i, y in enumerate(THREE.values(6)))
        result = discover(records)
        self.assertEqual(result.model.edges, ((1, 0), (2, 1), (0, 2)))
        self.assertEqual(len(result.model.levels), 3)
        self.assertIsNone(mismatch(THREE, result.model))
        self.assertIn({"left": "", "right": "A", "suffix": "A"}, witnesses(result))
        self.assertIsNotNone(mismatch(THREE, discover(records, 0).model))
        self.assertRaises(ValueError, discover, records[:-1])

    def test_sign_recovery(self):
        tab = bytes(int(y > 0) for y in THREE.values(6))
        self.assertEqual(ideal(tab), THREE)
        flat = tuple(Read(i, -0.8) for i in range(127))
        result = discover(flat)
        self.assertEqual(result.model.edges, ((0, 0),))
        self.assertEqual(witnesses(result), [])

    def test_no_information_beyond_menu(self):
        delayed = Machine(
            tuple((min(i + 1, 7), 0) for i in range(8)), (-1.0,) * 7 + (1.0,)
        )
        self.assertEqual(mismatch(OFF, delayed), "AAAAAAA")
        a = replace(Trial.sample(117, "flat", 0), truth=OFF)
        b = replace(a, truth=delayed)
        shared = a.collect(ask)
        self.assertEqual(shared, b.collect(ask))
        self.assertEqual(discover(shared), discover(b.collect(ask)))


class ReferenceChecks(unittest.TestCase):
    def test_same_marginal_and_exact_average(self):
        catalog = Library(3)
        self.assertEqual(len(catalog.topologies), 229)
        data = Evidence.from_log(
            tuple(Read(i, float(y)) for i, y in enumerate(THREE.values(6)))
        )
        scores, levels = catalog.posterior(data)
        slow = [estimate(graph, data) for graph in catalog.topologies]
        np.testing.assert_allclose(scores, [s for s, _ in slow], rtol=1e-13, atol=1e-12)
        self.assertIsNone(mismatch(THREE, catalog.best(scores, levels)))
        expected = np.average(
            [a.values(11) for _, a in slow],
            axis=0,
            weights=np.exp([s for s, _ in slow]),
        )
        np.testing.assert_allclose(
            catalog.average(scores, levels), expected, rtol=1e-13, atol=1e-12
        )


class StatisticalChecks(unittest.TestCase):
    def test_negative_control_cutoff(self):
        self.assertAlmostEqual(wilson(0, 96)["high"], 0.03847558785767571)
        self.assertGreater(wilson(3, 96)["high"], 0.08)
        self.assertLess(wilson(2, 96)["high"], 0.08)

    def test_paired_difference_and_five_opportunities(self):
        observed = []
        for group in ("n2", "n3", "n4"):
            snapshots = {}
            for t in ("127", "191", "254", "318", "381"):
                stats = {}
                for key in (
                    "single",
                    "immediate",
                    "suffix",
                    "grown",
                    "balanced",
                    "fixed",
                    "average",
                ):
                    value = 0 if key == "grown" else int(t == "381")
                    stats[key] = {"mse": value, "regret": value}
                snapshots[t] = {"metrics": stats}
            observed.append({"group": group, "snapshots": snapshots})
        table = compare(observed, ("n2", "n3", "n4"), 8)
        self.assertEqual(sum(row["pass"] is True for row in table), 12)
        for row in table:
            self.assertAlmostEqual(row["gain"], 1 if row["when"] == "381" else 0.2)
            self.assertEqual((row["losses"], row["wins"]), (0, 3))
            self.assertAlmostEqual(row["ci95"][1] - row["ci95"][0], 0)
