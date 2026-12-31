import unittest
from math import comb

import numpy as np

from change import Question, probe, questions, splits
from domain import Machine, word
from world import minimal, mismatch


class ReviewChecks(unittest.TestCase):
    def test_null_sign_tail(self):
        yes = [[3, 2]]
        no = [[0, 1]]
        test = Question(1, 0, True)
        self.assertTrue(test.confirm(yes * 14 + no * 2)["accept"])
        self.assertFalse(test.confirm(yes * 13 + no * 3)["accept"])
        self.assertFalse(Question(1, 0, False).confirm(yes * 16)["accept"])
        self.assertRaises(ValueError, test.confirm, yes * 15)
        self.assertEqual(
            sum(
                comb(16, n)
                for n in range(17)
                if test.confirm(yes * n + no * (16 - n))["accept"]
            ),
            137,
        )

    def test_deliberate_counterexample(self):
        prior = Machine(((0, 0),), (-1.0,))
        proposal = Machine(((1, 0), (0, 1)), (-2.0, 1.0))
        direct, random = questions(prior, proposal, np.random.default_rng(17))
        self.assertEqual((word(direct.high), word(direct.low)), ("A", ""))
        self.assertTrue(direct.eligible)
        result, extra = probe(direct, proposal.values(6), np.zeros((16, 2)))
        self.assertTrue(result["accept"])
        self.assertEqual(len(extra), 32)
        self.assertEqual((extra[0].y, extra[1].y), (1.0, -2.0))
        self.assertFalse(questions(prior, prior, np.random.default_rng(17))[0].eligible)
        self.assertEqual(
            prior.output(word(random.high)), prior.output(word(random.low))
        )

    def test_copy_preserves_initial_output(self):
        old = Machine(((1, 0), (2, 1), (3, 2), (0, 3)), (-1.0, -1.0, -1.0, 1.0))
        self.assertTrue(minimal(old))
        valid = list(splits(old))
        self.assertGreater(len(valid), 0)
        for changed in valid:
            self.assertEqual(len(changed.edges), 5)
            self.assertTrue(minimal(changed))
            self.assertGreaterEqual(len(mismatch(old, changed)), 2)
            for w in ["", "A", "B"]:
                self.assertEqual(old.output(w), changed.output(w))
