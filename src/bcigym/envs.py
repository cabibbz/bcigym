"""The closed-loop cursor task as a Gymnasium environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .neural import SCENARIOS, Drift, NeuralPopulation
from .user import SimulatedUser

__all__ = ["CursorBCIEnv", "EVENT_KEYS"]

#: Keys of ``info`` that a decoder could also know in a real system: task events, not the
#: user's mind. Everything else in ``info`` (target, intent) is ground truth for analysis and
#: for supervised calibration blocks.
EVENT_KEYS = ("acquired", "timed_out", "trial_ended", "selected_position", "time_s")


class CursorBCIEnv(gym.Env):
    """Move a cursor to targets by decoding a simulated user's neural activity.

    The agent is the **decoder**. Each step (one bin of ``dt`` seconds) it receives the spike
    counts of a neural population and outputs a cursor velocity. A simulated user watches the
    cursor and keeps re-aiming at the target, so the agent's own output changes the neural
    activity it sees next. That loop is what offline datasets cannot provide.

    Observation
        ``{"spikes": (n_units,), "cursor": (2,)}`` and, with ``observe_target=True``,
        ``"target": (2,)``. The workspace is the square from -1 to 1.
    Action
        Cursor velocity in workspace units per second, shape ``(2,)``.
    Reward
        ``"sparse"``: 1 for every target acquired. ``"dense"``: the same, minus the distance
        to the target integrated over time.
    Episode
        Ends (``truncated``) after ``episode_trials`` trials; never ``terminated``.
        ``episode_trials=None`` runs forever.

    A trial ends when the cursor has stayed inside the target for ``dwell_s`` (acquired) or
    after ``timeout_s`` (failed). ``info`` carries task events and, for analysis only, the
    true target and intention.

    Parameters
    ----------
    task:
        ``"center_out"`` (targets on a ring, alternating with the centre) or ``"random"``
        (targets anywhere).
    subject:
        Seed of the neural population's tuning. One subject keeps its tuning across resets,
        so a decoder calibrated once can be evaluated on many episodes.
    scenario, drift:
        How the population changes during use: a name from
        :data:`bcigym.neural.SCENARIOS` or a :class:`bcigym.neural.Drift`. ``reset``
        restores the original tuning unless ``options={"keep_drift": True}``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task: str = "center_out",
        n_units: int = 96,
        subject: int = 0,
        scenario: str = "stable",
        drift: Drift | None = None,
        dt: float = 0.02,
        target_radius: float = 0.12,
        reach: float = 0.7,
        n_targets: int = 8,
        dwell_s: float = 0.5,
        timeout_s: float = 8.0,
        episode_trials: int | None = 16,
        observe_target: bool = False,
        reward: str = "sparse",
        max_speed: float = 3.0,
        user: SimulatedUser | None = None,
        population: NeuralPopulation | None = None,
        render_mode: str | None = None,
    ) -> None:
        if task not in ("center_out", "random"):
            raise ValueError("task must be 'center_out' or 'random'")
        if reward not in ("sparse", "dense"):
            raise ValueError("reward must be 'sparse' or 'dense'")
        if drift is None:
            if scenario not in SCENARIOS:
                raise ValueError(f"unknown scenario {scenario!r}; choose from {list(SCENARIOS)}")
            drift = SCENARIOS[scenario]
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.task = task
        self.drift = drift
        self.dt = float(dt)
        self.target_radius = float(target_radius)
        self.reach = float(reach)
        self.n_targets = int(n_targets)
        self.dwell_s = float(dwell_s)
        self.timeout_s = float(timeout_s)
        self.episode_trials = episode_trials
        self.observe_target = bool(observe_target)
        self.reward_mode = reward
        self.max_speed = float(max_speed)
        self.render_mode = render_mode
        self.population = population or NeuralPopulation(n_units=n_units, seed=subject)
        self.user = user or SimulatedUser()

        n = self.population.n_units
        obs = {
            "spikes": spaces.Box(0.0, 1e4, (n,), np.float32),
            "cursor": spaces.Box(-1.0, 1.0, (2,), np.float32),
        }
        if self.observe_target:
            obs["target"] = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Dict(obs)
        self.action_space = spaces.Box(-self.max_speed, self.max_speed, (2,), np.float32)

        self.trials: list[dict[str, Any]] = []
        self._cursor = np.zeros(2)
        self._target = np.zeros(2)
        self._time = 0.0

    # -- task ----------------------------------------------------------------------------
    def _next_target(self) -> np.ndarray:
        rng = self._task_rng
        if self.task == "center_out":
            if self._at_centre:
                return self._next_target_outward(rng)
            if np.linalg.norm(self._cursor) > self.target_radius:
                self._at_centre = True
                return np.zeros(2)
            # The cursor is already on the centre (the outward trial failed there): a
            # centre trial would be acquired without any control, so go outward again.
            return self._next_target_outward(rng)
        lim = 1.0 - self.target_radius
        for _ in range(100):
            cand = rng.uniform(-lim, lim, 2)
            if np.linalg.norm(cand - self._cursor) > 3.0 * self.target_radius:
                break
        return cand

    def _next_target_outward(self, rng: np.random.Generator) -> np.ndarray:
        ang = 2.0 * np.pi * rng.integers(self.n_targets) / self.n_targets
        self._at_centre = False
        return self.reach * np.array([np.cos(ang), np.sin(ang)])

    def _start_trial(self) -> None:
        self._target = self._next_target()
        self._trial_time = 0.0
        self._hold = 0.0
        self._path = 0.0
        self._trial_start = self._cursor.copy()

    def _observe(self) -> dict[str, np.ndarray]:
        self._intent = self.user.step(self._cursor, self._target, self.np_random)
        counts = self.population.sample(self._intent, self.dt, self.np_random)
        obs = {
            "spikes": counts.astype(np.float32),
            "cursor": self._cursor.astype(np.float32),
        }
        if self.observe_target:
            obs["target"] = self._target.astype(np.float32)
        return obs

    def _info(self, **events: Any) -> dict[str, Any]:
        info = {
            "target": self._target.copy(),
            "intent": np.array(self._intent, dtype=float),
            "in_target": bool(
                np.linalg.norm(self._cursor - self._target) <= self.target_radius
            ),
            "acquired": False,
            "timed_out": False,
            "trial_ended": False,
            "selected_position": None,
            "time_s": self._time,
            "trial": len(self.trials),
        }
        info.update(events)
        return info

    # -- gymnasium API -------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if not options.get("keep_drift", False):
            self.population.restore()
        # Separate streams: with the same seed, every decoder meets the same sequence of
        # targets and the same drift, whatever it does. Only spikes and user noise differ.
        self._task_rng = np.random.default_rng(self.np_random.integers(2**63))
        self._drift_rng = np.random.default_rng(self.np_random.integers(2**63))
        self._cursor = np.zeros(2)
        self._time = 0.0
        self._episode_trials_done = 0
        self._at_centre = True
        self.trials = []
        self.user.reset(self.dt, self._cursor)
        self._start_trial()
        obs = self._observe()
        return obs, self._info()

    def step(self, action):
        v = np.clip(np.asarray(action, dtype=float).reshape(2), -self.max_speed, self.max_speed)
        new = np.clip(self._cursor + v * self.dt, -1.0, 1.0)
        self._path += float(np.linalg.norm(new - self._cursor))
        self._cursor = new
        self._time += self.dt
        self._trial_time += self.dt
        if not self.drift.is_stable:
            self.drift.apply(self.population, self.dt, self._drift_rng)

        dist = float(np.linalg.norm(self._cursor - self._target))
        inside = dist <= self.target_radius
        self._hold = self._hold + self.dt if inside else 0.0
        acquired = self._hold >= self.dwell_s - 1e-9
        timed_out = (not acquired) and self._trial_time >= self.timeout_s - 1e-9

        reward = 0.0
        if self.reward_mode == "dense":
            reward -= dist * self.dt
        events: dict[str, Any] = {}
        if acquired or timed_out:
            reward += 1.0 if acquired else 0.0
            start_dist = float(np.linalg.norm(self._target - self._trial_start))
            self.trials.append(
                {
                    "success": bool(acquired),
                    "time_s": self._trial_time,
                    "movement_time_s": self._trial_time - (self.dwell_s if acquired else 0.0),
                    "distance": start_dist,
                    "width": 2.0 * self.target_radius,
                    "path_length": self._path,
                    "end_s": self._time,
                    "target": self._target.copy(),
                }
            )
            events = {
                "acquired": bool(acquired),
                "timed_out": bool(timed_out),
                "trial_ended": True,
                "selected_position": self._cursor.copy() if acquired else None,
            }
            self._episode_trials_done += 1
            self._start_trial()

        truncated = (
            self.episode_trials is not None and self._episode_trials_done >= self.episode_trials
        )
        obs = self._observe()
        return obs, reward, False, bool(truncated), self._info(**events)

    # -- rendering -----------------------------------------------------------------------
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        size = 240
        img = np.full((size, size, 3), 250, dtype=np.uint8)
        yy, xx = np.mgrid[0:size, 0:size]

        def disc(centre, radius, colour):
            cx = (centre[0] + 1.0) / 2.0 * (size - 1)
            cy = (1.0 - (centre[1] + 1.0) / 2.0) * (size - 1)
            img[(xx - cx) ** 2 + (yy - cy) ** 2 <= (radius / 2.0 * size) ** 2] = colour

        disc(self._target, self.target_radius, (120, 200, 140))
        disc(self._cursor, 0.035, (40, 60, 160))
        return img
