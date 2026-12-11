"""The usual two-stage recipe: open-loop calibration, then closed-loop refitting."""

from __future__ import annotations

import copy

from .decoders import Autopilot, Decoder
from .session import Session, run

__all__ = ["calibration_block", "calibrate", "refit"]


def calibration_block(env, n_trials: int = 48, seed: int | None = None) -> Session:
    """Record an open-loop block: the computer moves the cursor, the user intends along."""
    return run(env, Autopilot(dt=env.unwrapped.dt), n_trials=n_trials, seed=seed)


def calibrate(env, decoder: Decoder, n_trials: int = 48, seed: int | None = None) -> Decoder:
    """Fit ``decoder`` on an open-loop calibration block and return it."""
    return decoder.fit(calibration_block(env, n_trials, seed), labels="kinematics")


def refit(env, decoder: Decoder, n_trials: int = 48, seed: int | None = None) -> Decoder:
    """Closed-loop refit with intention estimation (the ReFIT recipe, Gilja et al. 2012).

    The user controls the cursor with ``decoder`` for a block. A copy of the decoder is then
    trained on that block's spikes, with every decoded velocity re-aimed at the target and
    set to zero on the target. Returns the new decoder; ``decoder`` is left as it was.
    """
    block = run(env, decoder, n_trials=n_trials, seed=seed)
    return copy.deepcopy(decoder).fit(block, labels="intention")
