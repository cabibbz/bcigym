"""Performance measures for a block of trials."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["summarize", "index_of_difficulty"]


def index_of_difficulty(distance: float, width: float) -> float:
    """Fitts' index of difficulty in bits (Shannon form)."""
    return float(np.log2(distance / width + 1.0))


def summarize(trials: list[dict[str, Any]], duration_s: float | None = None) -> dict[str, float]:
    """Summarise trials as returned in ``env.trials`` or ``Session.trials``.

    ``bitrate_bps`` is the conservative one: the Fitts bits of every acquired target,
    divided by all the time that passed, dwell times and failed trials included.
    """
    if not trials:
        return {
            "n_trials": 0, "success_rate": float("nan"), "targets_per_min": 0.0,
            "movement_time_s": float("nan"), "bitrate_bps": 0.0,
            "path_efficiency": float("nan"),
        }
    if duration_s is None:
        duration_s = float(sum(t["time_s"] for t in trials))
    ok = [t for t in trials if t["success"]]
    bits = sum(index_of_difficulty(t["distance"], t["width"]) for t in ok)
    eff = [
        min(1.0, max(t["distance"] - t["width"] / 2.0, 0.0) / t["path_length"])
        for t in ok
        if t["path_length"] > 0
    ]
    return {
        "n_trials": len(trials),
        "success_rate": len(ok) / len(trials),
        "targets_per_min": 60.0 * len(ok) / duration_s,
        "movement_time_s": float(np.mean([t["movement_time_s"] for t in ok])) if ok else np.nan,
        "bitrate_bps": bits / duration_s,
        "path_efficiency": float(np.mean(eff)) if eff else float("nan"),
    }
