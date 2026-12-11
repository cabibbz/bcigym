"""The simulated user: the part of a brain-computer interface that offline data leaves out."""

from __future__ import annotations

from collections import deque

import numpy as np

__all__ = ["SimulatedUser"]


class SimulatedUser:
    """A user who watches the cursor and keeps re-aiming at the target.

    At every step the user sees where the cursor was ``visual_delay_s`` ago and intends a
    velocity straight from there to the target: at full speed when far away, slowing down
    inside ``slow_radius``, and close to zero when on the target. The intention cannot jump
    (``intent_tau_s``) and is never perfectly steady (``intent_noise``).

    This feedback policy is the assumption behind intention-based decoder training (Gilja et
    al. 2012). It makes the user correct the decoder's errors, which is why a decoder's
    offline accuracy and its online performance differ. Real users also learn, tire, and
    change strategy; this one does not.

    Parameters
    ----------
    visual_delay_s:
        Time between a cursor movement and its effect on the user's intention.
    slow_radius:
        Distance from the target below which the intended speed falls off linearly.
    intent_tau_s:
        Time constant with which the intention follows the user's goal.
    intent_noise:
        Standard deviation of a slowly varying error on the intended velocity.
    prediction:
        0 to 1: how much of the visual delay the user compensates by extrapolating the
        cursor's seen motion (an internal model; Golub et al. 2015).
    engagement:
        Scale on the intended velocity. Set below 1 to model a user who only watches.
    """

    def __init__(
        self,
        visual_delay_s: float = 0.12,
        slow_radius: float = 0.35,
        intent_tau_s: float = 0.06,
        intent_noise: float = 0.08,
        noise_tau_s: float = 0.3,
        prediction: float = 0.0,
        engagement: float = 1.0,
    ) -> None:
        self.visual_delay_s = float(visual_delay_s)
        self.slow_radius = float(slow_radius)
        self.intent_tau_s = float(intent_tau_s)
        self.intent_noise = float(intent_noise)
        self.noise_tau_s = float(noise_tau_s)
        self.prediction = float(prediction)
        self.engagement = float(engagement)
        self.reset(0.02, np.zeros(2))

    def reset(self, dt: float, cursor: np.ndarray) -> None:
        self._dt = float(dt)
        n = max(int(round(self.visual_delay_s / dt)), 0)
        self._seen: deque[np.ndarray] = deque([np.array(cursor, dtype=float)] * (n + 1), n + 1)
        self._intent = np.zeros(2)
        self._noise = np.zeros(2)

    def goal(self, seen: np.ndarray, seen_velocity: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Velocity the user would like, from what they see (no lag, no noise)."""
        where = seen + self.prediction * self.visual_delay_s * seen_velocity
        err = np.asarray(target, dtype=float) - where
        dist = float(np.hypot(err[0], err[1]))
        if dist < 1e-9:
            return np.zeros(2)
        return err / dist * min(1.0, dist / self.slow_radius)

    def step(self, cursor: np.ndarray, target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Advance one time step and return the intended velocity (length 0 to about 1)."""
        dt = self._dt
        self._seen.append(np.array(cursor, dtype=float))
        seen = self._seen[0]
        seen_velocity = (self._seen[1] - self._seen[0]) / dt if len(self._seen) > 1 else 0.0
        goal = self.goal(seen, seen_velocity, target)
        self._intent += min(1.0, dt / max(self.intent_tau_s, dt)) * (goal - self._intent)
        if self.intent_noise > 0:
            a = dt / self.noise_tau_s
            self._noise += -a * self._noise + self.intent_noise * np.sqrt(2 * a) * (
                rng.standard_normal(2)
            )
        return self.engagement * (self._intent + self._noise)
