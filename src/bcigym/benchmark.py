"""The benchmark: reference decoders against every drift scenario.

A decoder enters as a *recipe*: a function ``recipe(env) -> Decoder`` that may run any
blocks it likes on a stable environment of the subject (calibration, closed-loop refits)
and returns a decoder ready for use. The decoder is then used for ``minutes`` in each
scenario, and scored on the last part of the session, when the drift has had time to act.
With the same seeds every decoder meets the same targets and the same drift.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .adaptive import BaselineTracker, RetrospectiveRecalibration
from .decoders import Decoder, KalmanDecoder, Oracle, PopulationVector, RidgeDecoder
from .envs import CursorBCIEnv
from .metrics import summarize
from .neural import SCENARIOS
from .session import run
from .training import calibrate, refit

__all__ = ["RECIPES", "evaluate", "leaderboard", "format_table"]

Recipe = Callable[[CursorBCIEnv], Decoder]


def _refit_kalman(env: CursorBCIEnv) -> Decoder:
    return refit(env, calibrate(env, KalmanDecoder(), seed=1001), seed=1002)


#: The reference decoders. Add your own recipe to compare against them.
RECIPES: dict[str, Recipe] = {
    "population vector": lambda env: calibrate(env, PopulationVector(), seed=1001),
    "Kalman": lambda env: calibrate(env, KalmanDecoder(), seed=1001),
    "ReFIT Kalman": _refit_kalman,
    "linear": lambda env: calibrate(env, RidgeDecoder(), seed=1001),
    "linear + baseline tracking": lambda env: calibrate(
        env, BaselineTracker(RidgeDecoder()), seed=1001
    ),
    "linear + self-recalibration": lambda env: calibrate(
        env, RetrospectiveRecalibration(RidgeDecoder()), seed=1001
    ),
    "oracle (upper bound)": lambda env: Oracle(),
}


def evaluate(
    recipe: Recipe,
    scenario: str = "stable",
    *,
    subjects: int = 4,
    minutes: float = 5.0,
    score_last_minutes: float = 2.0,
    n_units: int = 96,
    seed: int = 0,
) -> dict[str, float]:
    """Score one recipe in one scenario, averaged over subjects.

    Returns the targets per minute, success rate and bit rate over the last
    ``score_last_minutes`` of the session, and the targets per minute over the whole of it.
    """
    rows = []
    for subject in range(subjects):
        decoder = recipe(CursorBCIEnv(subject=subject, n_units=n_units))
        env = CursorBCIEnv(subject=subject, n_units=n_units, scenario=scenario)
        block = run(env, decoder, duration_s=60.0 * minutes, seed=seed + subject)
        start = 60.0 * (minutes - score_last_minutes)
        late = [t for t in block.trials if t["end_s"] > start]
        late_stats = summarize(late, 60.0 * score_last_minutes)
        rows.append(
            {
                "targets_per_min": late_stats["targets_per_min"],
                "success_rate": late_stats["success_rate"] if late else 0.0,
                "bitrate_bps": late_stats["bitrate_bps"],
                "targets_per_min_whole": summarize(block.trials, block.duration_s)[
                    "targets_per_min"
                ],
            }
        )
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def leaderboard(
    recipes: dict[str, Recipe] | None = None,
    scenarios: list[str] | None = None,
    **kwargs,
) -> dict[str, dict[str, dict[str, float]]]:
    """``{decoder: {scenario: scores}}`` for every recipe and scenario."""
    recipes = RECIPES if recipes is None else recipes
    scenarios = list(SCENARIOS) if scenarios is None else scenarios
    return {
        name: {sc: evaluate(recipe, sc, **kwargs) for sc in scenarios}
        for name, recipe in recipes.items()
    }


def format_table(
    board: dict, key: str = "targets_per_min", markdown: bool = False, digits: int = 1
) -> str:
    """Render a leaderboard as text or as a Markdown table."""
    scenarios = list(next(iter(board.values())))
    width = max(len(n) for n in board)
    if markdown:
        lines = ["| decoder | " + " | ".join(s.replace("_", " ") for s in scenarios) + " |"]
        lines.append("|---|" + "---:|" * len(scenarios))
        for name, row in board.items():
            lines.append(
                f"| {name} | " + " | ".join(f"{row[s][key]:.{digits}f}" for s in scenarios) + " |"
            )
        return "\n".join(lines)
    lines = [" " * width + " " + " ".join(f"{s:>15s}" for s in scenarios)]
    for name, row in board.items():
        cells = " ".join(f"{row[s][key]:15.{digits}f}" for s in scenarios)
        lines.append(f"{name:<{width}s} {cells}")
    return "\n".join(lines)
