"""Run a decoder in the loop and keep what happened."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .envs import EVENT_KEYS

__all__ = ["Session", "run"]


@dataclass
class Session:
    """A recorded block. Row ``t`` pairs the spikes seen with the velocity then applied."""

    spikes: np.ndarray  #: (T, n_units) spike counts
    cursor: np.ndarray  #: (T, 2) cursor position when the spikes were seen
    velocity: np.ndarray  #: (T, 2) cursor velocity applied next
    target: np.ndarray  #: (T, 2) target position (known to the task, not to the decoder)
    in_target: np.ndarray  #: (T,) whether the cursor was inside the target
    intent: np.ndarray  #: (T, 2) the user's true intended velocity, for analysis only
    dt: float
    trials: list[dict[str, Any]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.spikes) * self.dt

    def kinematic_labels(self) -> np.ndarray:
        """Training labels: the cursor velocity itself."""
        return self.velocity.copy()

    def intention_labels(self) -> np.ndarray:
        """Training labels after intention estimation (Gilja et al. 2012).

        The user is assumed to have wanted to go straight to the target: each velocity is
        rotated to point at the target, keeping its speed, and set to zero while the cursor
        is on the target.
        """
        to_target = self.target - self.cursor
        dist = np.linalg.norm(to_target, axis=1, keepdims=True)
        speed = np.linalg.norm(self.velocity, axis=1, keepdims=True)
        labels = np.where(dist > 1e-9, to_target / np.maximum(dist, 1e-9), 0.0) * speed
        labels[self.in_target] = 0.0
        return labels


def run(
    env,
    decoder,
    *,
    n_trials: int | None = None,
    duration_s: float | None = None,
    seed: int | None = None,
    keep_drift: bool = False,
    frames: bool = False,
    frames_after_s: float = 0.0,
) -> Session:
    """Run ``decoder`` in ``env`` for a number of trials or seconds and record the block.

    An ordinary decoder is given only the task events of :data:`bcigym.envs.EVENT_KEYS`; one
    with ``privileged = True`` (the autopilot, the oracle) gets the full ``info`` including
    the target. ``frames=True`` keeps a rendered picture of every step from
    ``frames_after_s`` on (the environment needs ``render_mode="rgb_array"``).
    """
    if (n_trials is None) == (duration_s is None):
        raise ValueError("give exactly one of n_trials and duration_s")
    base = env.unwrapped
    saved = base.episode_trials
    base.episode_trials = None
    try:
        obs, info = env.reset(seed=seed, options={"keep_drift": keep_drift})
        decoder.reset()
        rows: dict[str, list] = {k: [] for k in ("s", "c", "v", "t", "i", "u")}
        pictures: list[np.ndarray] = []
        privileged = getattr(decoder, "privileged", False)
        while True:
            events = info if privileged else {k: info[k] for k in EVENT_KEYS}
            v = np.asarray(decoder.step(obs["spikes"], obs["cursor"], events), dtype=float)
            v = np.clip(v, -base.max_speed, base.max_speed)
            rows["s"].append(obs["spikes"])
            rows["c"].append(obs["cursor"].astype(float))
            rows["v"].append(v)
            rows["t"].append(info["target"])
            rows["i"].append(info["in_target"])
            rows["u"].append(info["intent"])
            obs, _, _, _, info = env.step(v)
            if frames and info["time_s"] >= frames_after_s:
                pictures.append(env.render())
            if n_trials is not None and len(base.trials) >= n_trials:
                break
            if duration_s is not None and info["time_s"] >= duration_s - 1e-9:
                break
        return Session(
            spikes=np.asarray(rows["s"], dtype=float),
            cursor=np.asarray(rows["c"]),
            velocity=np.asarray(rows["v"]),
            target=np.asarray(rows["t"]),
            in_target=np.asarray(rows["i"], dtype=bool),
            intent=np.asarray(rows["u"]),
            dt=base.dt,
            trials=list(base.trials),
            frames=pictures,
        )
    finally:
        base.episode_trials = saved
