"""Offline protocol checks. These tests never fetch data or open the live evaluation."""

import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pytest

from adl_lite.experience import ExperienceLedger
from adl_lite.experience.records import fingerprint
from experiments.rsi import archive, audit, editor, judge, m4, source


def episodes(n=5):
    return tuple(m4.Episode("test", i, tuple(f"M{i}_{j}" for j in range(24))) for i in range(n))


def sample(seed=26):
    rng = np.random.default_rng(seed)
    arrays = [rng.uniform(1, 40, (5, 24, 3)) for _ in range(4)]
    values = m4.losses(*arrays)
    return values[:, :, :8, :], values[:, :, 8:, :]


def test_every_id_has_exactly_one_role():
    groups, leftover = m4.split(
        {"x": [f"M{i}" for i in range(99)], "y": [f"MY{i}" for i in range(33)]}
    )
    assert leftover == {"x": 3, "y": 9}
    ids = []
    for phase in range(4):
        for group in m4.phases(groups, phase):
            assert len(group.ids(True)) == 8
            assert len(group.ids(False)) == 16
            ids.extend(group.ids(True))
            ids.extend(group.ids(False))
    assert len(set(ids)) == len(ids) == 120
    with pytest.raises(ValueError):
        m4.split({"a": ["M1"], "b": ["M1"]})


def test_only_requested_series_are_parsed():
    raw = b"id,F1,F2\nX,hidden,hidden\nA,1,2\nB,3,4\n"
    assert m4.read_rows(raw, ("B", "A"), 2).tolist() == [[3, 4], [1, 2]]
    for contents in (raw + b"A,1,2\n", raw.replace(b"1,2", b"nan,3"), raw.replace(b"B,3", b"C,3")):
        with pytest.raises(ValueError):
            m4.read_rows(contents, ("A", "B"), 2)
    with pytest.raises(ValueError):
        source.checked("M4-info.csv", raw)


def test_forecast_geometry_and_zero_denominators():
    truth = np.array([[[0.0, 30.0]]])
    raw = m4.losses(truth, truth, 3 * truth, 2 * truth)
    assert raw.shape == (1, 3, 1, 7)
    assert raw[0, 0, 0, 0] == 0
    assert raw[0, 1, 0, 0] == 50
    assert raw[0, 0, 0, 3] == pytest.approx(100 / 3)
    assert raw[0, 2, 0, 4] == raw[0, 2, 0, 0]
    assert raw[0, 0, 0, 5] == raw[0, 2, 0, 4]
    assert raw[0, 0, 0, 6] == 20
    with pytest.raises(ValueError):
        m4.smape(truth, np.full_like(truth, float("inf")))


def test_editor_matches_independent_paired_calculation():
    observed, _ = sample()
    prior = np.array([0.0, 2.0, -2.0, 3.0, -0.2, 0.2, 0.6])
    for rule in editor.GRID:
        values = observed[0, 2]
        expected = []
        for col in range(7):
            diffs = [float(r[0] - r[col]) for r in values]
            recent = mean(diffs) - rule.penalty * stdev(diffs) / math.sqrt(8)
            expected.append(round((1 - rule.prior) * recent + rule.prior * prior[col], 8))
        assert np.allclose(rule.scores(values, prior, 0), expected, rtol=0, atol=1e-8)
        assert int(rule.choose(values, prior)) == expected.index(max(expected))


def test_keep_first_on_ties_and_reject_incomplete_history():
    raw = np.ones((8, 7))
    prior = np.zeros(7)
    assert int(editor.G0.choose(raw, prior, 6)) == 6
    raw[:, 1:3] = 0
    assert int(editor.G0.choose(raw, prior, 6)) == 1
    with pytest.raises(ValueError):
        editor.G0.choose(raw, np.ones(7))
    with pytest.raises(ValueError):
        editor.G0.choose(raw[:1], prior)
    raw[1, 3] = np.nan
    with pytest.raises(ValueError):
        editor.G0.choose(raw, prior)


def test_the_new_rule_really_controls_second_round_selection():
    first = np.full((24, len(editor.GRID)), 10.0)
    second = first.copy()
    first[:, 9] = 2
    second[:, 4] = 7
    assert editor.GRID[9].prior == 0.75
    ids = editor.evolution(first, second)
    assert ids == {"G0": 0, "G1": 9, "G2": 9, "fixed_selector": 4, "pooled": 9}
    # If the controlling editor is unchanged, the recursive contrast must be zero.
    same = editor.evolution(np.ones_like(first), second)
    assert same["G1"] == 0 and same["G2"] == same["fixed_selector"] == 4


def test_all_arms_see_the_same_parent_and_budget():
    obs, held = sample()
    book = archive.record_book(episodes(), obs, held)
    prior = archive.historical(episodes(), [book])
    expected = (
        np.concatenate([obs, held], axis=2)[..., :1] - np.concatenate([obs, held], axis=2)
    ).mean(axis=(0, 2))
    assert np.allclose(prior[0], expected)
    assert not archive.historical(episodes(), []).any()
    idx = {"G0": 0, "G1": 3, "G2": 3, "fixed_selector": 3, "pooled": 0}
    choices = audit.choose_all(obs, episodes(), idx, [book] * 3)
    assert all((choices["G1"] == choices[k]).all() for k in ("G2", "fixed_selector"))
    assert set(choices) == set(audit.ARMS)
    with pytest.raises(ValueError):
        audit.choose_all(held, episodes(), idx, [book] * 3)
    packed = audit.encode(choices)
    replay = audit.decode(packed, len(episodes()))
    report = judge.evaluate(episodes(), replay, held, True)
    assert report["primary"]["interval"]["high"] == report["primary"]["interval"]["low"] == 0
    assert not report["primary"]["prioritize_pilot"]
    assert report["G2_vs"]["fixed_selector"]["unchanged"] == 5 * 3 * 16
    del packed["G0"]
    with pytest.raises(ValueError):
        audit.decode(packed, len(episodes()))


def test_ledger_replays_revisions_and_rejects_missing_trials(tmp_path: Path):
    journal = ExperienceLedger(archive.SPEC)
    trials = {}
    books = []
    incumbent = 0
    obs, held = sample(1)
    books.append(archive.record_book(episodes(), obs, held))
    for actor, seed in (("A", 2), ("B", 3)):
        obs, held = sample(seed)
        plans = archive.stage_inputs(
            journal,
            trials,
            actor,
            episodes(),
            obs,
            archive.historical(episodes(), books),
            incumbent,
        )
        altered = (plans + 1) % 7
        with pytest.raises(ValueError, match="Proposal changed"):
            archive.stage_results(journal, trials, actor, altered, held, incumbent)
        archive.stage_results(journal, trials, actor, plans, held, incumbent)
        if actor == "A":
            scores = archive.reconstruct(journal, trials, "A")
            incumbent = int(editor.G0.choose(scores, np.zeros(len(editor.GRID))))
        books.append(archive.record_book(episodes(), obs, held))
    data = {"trials": trials, "books": books, "training": {}}
    lock = archive.freeze(journal, data)
    journal.write(tmp_path / "journal.json")
    archive.save(tmp_path / "development.json.gz", data)
    archive.save(tmp_path / "freeze.json", lock)
    assert archive.recover(tmp_path, fingerprint(lock)) == (lock, books)
    with pytest.raises(ValueError, match="Unexpected freeze"):
        archive.recover(tmp_path, "foreign")
    with pytest.raises(FileExistsError):
        archive.save(tmp_path / "freeze.json", lock)
    trials.pop("result/A/0")
    with pytest.raises(ValueError):
        archive.freeze(journal, data)


def test_case_level_loss_and_risk_are_both_reported():
    result = judge.difference(
        np.array([[[5.0, 1.0], [1.0, 1.0], [3.0, 5.0]]]),
        np.array([[[2.0, 3.0], [1.0, 1.0], [3.0, 5.0]]]),
    )
    assert result["mean_reduction"] == pytest.approx(1 / 6)
    assert result["double_loss"] == pytest.approx(-1 / 6)
    assert (result["improved"], result["worsened"], result["unchanged"]) == (1, 1, 4)


def test_context_budget_changes_only_eligible_editor_feedback():
    from experiments.rsi_context.configure import branch
    from experiments.rsi_context.paired import graded_plans, plans_for

    scores = np.full((7, len(editor.GRID)), 10.0)
    scores[:, 9] = 2
    switched = np.full_like(scores, 10.0)
    switched[:2, 4] = 7
    switched[2:, 1] = 1
    tiny = branch(scores, switched, "2")
    assert (
        tiny["B"] == 2 and tiny["selectors"]["G2"] == 9 and tiny["selectors"]["fixed_selector"] == 4
    )
    assert branch(scores, switched, "8") == branch(scores, switched, "all")
    assert branch(scores, switched, "all")["selectors"]["fixed_selector"] == 1
    observed, held = sample()
    table = graded_plans(observed, np.zeros((5, 3, 7)))
    acts = plans_for({"test": tiny}, episodes(), table)
    assert np.all(acts["G2"] == table[:, 9, :])
    assert np.all(acts["fixed_selector"] == table[:, 4, :])
    with pytest.raises(ValueError):
        graded_plans(held, np.zeros((5, 3, 7)))


def test_handoff_uses_evidence_without_executor_name_or_future_labels():
    from experiments.rsi_transfer.transfer import propose

    obs, held = sample()
    old = archive.record_book(episodes(), obs, held)
    book_a = {"test": {"cases": 12, "sums": [[0.0] * 7 for _ in range(3)]}}
    book_b = {"test": {"cases": 12, "sums": [[0.0] * 7 for _ in range(3)]}}
    book_b["test"]["sums"][0][2] = 24.0
    # A's gap is zero. B's gap is two. A tie must select A.
    probe = np.full_like(obs, 20.0)
    probe[:, 0, :, 0] += np.array([0.0, 1.0, 2.0, 4.0, -4.0])[:, None]
    selected, versions = propose(probe, episodes(), [book_a, book_a, book_b])
    assert versions.tolist() == [False, False, True, True, False]
    assert np.all(selected["profile"][versions] == selected["latest"][versions])
    assert np.all(selected["profile"][~versions] == selected["old"][~versions])
    assert (selected["equal"] == 4).all() and (selected["Com"] == 2).all()
    with pytest.raises(ValueError):
        propose(held, episodes(), [old, old, old])
    with pytest.raises(ValueError):
        propose(probe, episodes(), [old, old, {}])
