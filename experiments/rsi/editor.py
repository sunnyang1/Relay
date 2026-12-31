"""The same finite decision rule chooses a task revision and its own successor.

This module has no access to a file, model, judge or answer key. Sample and
alternative are the two trailing axes. All earlier axes are independent panels.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Editor:
    prior: float
    penalty: float

    def __post_init__(self) -> None:
        if not 0 <= self.prior <= 1 or not 0 <= self.penalty <= 1:
            raise ValueError("Invalid editor parameters")

    @property
    def name(self) -> str:
        return f"a{self.prior:g}-z{self.penalty:g}"

    def scores(self, losses: np.ndarray, history: np.ndarray, incumbent: int) -> np.ndarray:
        """Compute paired advantages, including the option of making no change.

        History is already expressed as gains w.r.t. this exact incumbent.
        Uncertainty is estimated on paired changes, never on independent arms.
        """
        current = np.asarray(losses, dtype=np.float64)
        prior = np.asarray(history, dtype=np.float64)
        if (
            current.ndim < 2
            or current.shape[-2] < 2
            or not 0 <= incumbent < current.shape[-1]
            or prior.shape != current.shape[:-2] + (current.shape[-1],)
            or not np.isfinite(current).all()
            or not np.isfinite(prior).all()
            or (current < 0).any()
            or (current > 200).any()
            or (np.abs(prior) > 200).any()
            or (prior[..., incumbent] != 0).any()
        ):
            raise ValueError("Incomplete or inconsistent evidence")
        gain = current[..., incumbent, None] - current
        uncertainty = np.std(gain, ddof=1, axis=-2) / np.sqrt(gain.shape[-2])
        recent = gain.mean(axis=-2) - self.penalty * uncertainty
        return np.asarray(np.round((1 - self.prior) * recent + self.prior * prior, 8))

    def choose(self, losses: np.ndarray, history: np.ndarray, incumbent: int = 0) -> np.ndarray:
        scores = self.scores(losses, history, incumbent)
        return np.where(
            scores[..., incumbent] == scores.max(axis=-1),
            incumbent,
            scores.argmax(axis=-1),
        )


GRID = tuple(Editor(a, z) for a, z in product((0, 0.25, 0.5, 0.75, 0.9), (0, 0.5, 1)))
G0 = GRID[0]
HALF = Editor(0.5, 0)
HISTORICAL = Editor(1, 0)


def evolution(first: np.ndarray, second: np.ndarray) -> dict[str, int]:
    """Compare recursive and fixed choices on copies of the *same* G1.

    Inputs are held-out development losses per complete episode and editor.
    The same previous paired gains are supplied to both second-round selectors.
    """
    if any(x.ndim != 2 or x.shape[1] != len(GRID) for x in (first, second)):
        raise ValueError("Every editor must have a matched trial")
    one = int(G0.choose(first, np.zeros(len(GRID))))
    history = (first[:, one, None] - first).mean(axis=0)
    two = int(GRID[one].choose(second, history, one))
    flat = int(G0.choose(second, history, one))
    pooled = int(np.argmin(np.round(np.concatenate((first, second)).mean(axis=0), 8)))
    return {"G0": 0, "G1": one, "G2": two, "fixed_selector": flat, "pooled": pooled}
