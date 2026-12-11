"""Reference decoders. All are plain NumPy and all share one small interface."""

from __future__ import annotations

import numpy as np

from .session import Session

__all__ = [
    "Decoder",
    "Autopilot",
    "Oracle",
    "PopulationVector",
    "RidgeDecoder",
    "KalmanDecoder",
]


class Decoder:
    """Interface of a decoder.

    ``step`` is called once per bin with the spike counts, the cursor position and a dict of
    task events (see :data:`bcigym.envs.EVENT_KEYS`), and returns a cursor velocity.
    ``fit_arrays`` trains from spike counts and velocity labels; ``fit`` does the same from a
    recorded :class:`~bcigym.session.Session`.
    """

    privileged = False  #: True if ``step`` needs the full ``info``, target included

    def fit(self, session: Session, labels: str | np.ndarray = "kinematics") -> Decoder:
        if isinstance(labels, str):
            if labels == "kinematics":
                labels = session.kinematic_labels()
            elif labels == "intention":
                labels = session.intention_labels()
            else:
                raise ValueError("labels must be 'kinematics', 'intention' or an array")
        return self.fit_arrays(session.spikes, np.asarray(labels, dtype=float), session.dt)

    def fit_arrays(self, spikes: np.ndarray, labels: np.ndarray, dt: float) -> Decoder:
        return self

    def reset(self) -> None:
        """Forget the running state (not the fitted parameters)."""

    def step(self, spikes: np.ndarray, cursor: np.ndarray, events: dict) -> np.ndarray:
        raise NotImplementedError


class Autopilot(Decoder):
    """The computer moves the cursor to each target: an open-loop calibration block.

    Each movement follows a smooth bell-shaped speed profile and then rests on the target.
    The user watches and intends along, so the recorded spikes can be paired with the cursor
    velocity to train a first decoder.
    """

    privileged = True

    def __init__(self, speed: float = 0.6, min_duration_s: float = 0.8, dt: float = 0.02):
        self.speed, self.min_duration_s, self.dt = float(speed), float(min_duration_s), float(dt)
        self.reset()

    def reset(self) -> None:
        self._goal = None

    def step(self, spikes, cursor, events):
        target = np.asarray(events["target"], dtype=float)
        cursor = np.asarray(cursor, dtype=float)
        if self._goal is None or not np.allclose(target, self._goal):
            self._goal, self._start, self._k = target.copy(), cursor.copy(), 0
            dist = float(np.linalg.norm(target - cursor))
            self._n = max(int(round(max(self.min_duration_s, dist / self.speed) / self.dt)), 2)
        if self._k >= self._n:
            return np.zeros(2)
        # Position follows s = (1 - cos(pi * k / n)) / 2, a bell-shaped speed.
        s0 = 0.5 * (1.0 - np.cos(np.pi * self._k / self._n))
        s1 = 0.5 * (1.0 - np.cos(np.pi * (self._k + 1) / self._n))
        self._k += 1
        return (self._goal - self._start) * (s1 - s0) / self.dt


class Oracle(Decoder):
    """Reads the user's intention directly: an upper bound, not a decoder."""

    privileged = True

    def __init__(self, gain: float = 0.6):
        self.gain = float(gain)

    def step(self, spikes, cursor, events):
        return self.gain * np.asarray(events["intent"], dtype=float)


class _Smoothed(Decoder):
    """Shared code of the decoders that exponentially smooth the spike counts."""

    def __init__(self, smooth_s: float) -> None:
        self.smooth_s = float(smooth_s)
        self.mean_ = None
        self._s = None

    def _alpha(self, dt: float) -> float:
        return 1.0 if self.smooth_s <= 0 else float(1.0 - np.exp(-dt / self.smooth_s))

    def _smooth(self, spikes: np.ndarray, dt: float) -> np.ndarray:
        a = self._alpha(dt)
        out = np.empty_like(spikes, dtype=float)
        s = spikes.mean(axis=0)
        for t in range(len(spikes)):
            s = s + a * (spikes[t] - s)
            out[t] = s
        return out

    def reset(self) -> None:
        self._s = None if self.mean_ is None else self.mean_.copy()

    def _update(self, spikes: np.ndarray) -> np.ndarray:
        if self._s is None:
            self._s = self.mean_.copy()
        self._s = self._s + self._a * (np.asarray(spikes, dtype=float) - self._s)
        return self._s


class RidgeDecoder(_Smoothed):
    """Linear map from smoothed spike counts to velocity (the optimal linear estimator).

    ``smooth_s`` is the time constant of the smoothing. Longer smoothing gives a better
    offline fit and, beyond a point, worse closed-loop control.
    """

    def __init__(self, smooth_s: float = 0.1, ridge: float = 1.0) -> None:
        super().__init__(smooth_s)
        self.ridge = float(ridge)

    def fit_arrays(self, spikes, labels, dt):
        spikes = np.asarray(spikes, dtype=float)
        self._a = self._alpha(dt)
        s = self._smooth(spikes, dt)
        self.mean_ = s.mean(axis=0)
        self.label_mean_ = labels.mean(axis=0)
        sc = s - self.mean_
        # Ridge scaled by the data so that one setting works for any bin size.
        lam = self.ridge * np.trace(sc.T @ sc) / sc.shape[1] * 1e-2
        self.weights_ = np.linalg.solve(
            sc.T @ sc + lam * np.eye(sc.shape[1]), sc.T @ (labels - self.label_mean_)
        )
        if self._s is None or len(self._s) != spikes.shape[1]:
            self._s = self.mean_.copy()
        return self

    def predict(self, spikes: np.ndarray, dt: float) -> np.ndarray:
        """Offline prediction for a whole block."""
        return (self._smooth(np.asarray(spikes, float), dt) - self.mean_) @ self.weights_ + (
            self.label_mean_
        )

    def step(self, spikes, cursor, events):
        return (self._update(spikes) - self.mean_) @ self.weights_ + self.label_mean_


class PopulationVector(_Smoothed):
    """The population vector (Georgopoulos et al. 1986).

    Each unit votes for its preferred direction in proportion to how far its rate is from
    baseline. Simple, and biased when preferred directions are not evenly spread.
    """

    def __init__(self, smooth_s: float = 0.25) -> None:
        super().__init__(smooth_s)

    def fit_arrays(self, spikes, labels, dt):
        spikes = np.asarray(spikes, dtype=float)
        self._a = self._alpha(dt)
        s = self._smooth(spikes, dt)
        self.mean_ = s.mean(axis=0)
        design = np.column_stack([labels, np.ones(len(labels))])
        coef, *_ = np.linalg.lstsq(design, s, rcond=None)
        slope = coef[:2].T  # (n_units, 2)
        depth = np.linalg.norm(slope, axis=1)
        self.baseline_ = coef[2]
        keep = depth > 0.25 * np.median(depth[depth > 0]) if np.any(depth > 0) else depth > 0
        self.pd_ = np.where(keep[:, None], slope / np.maximum(depth[:, None], 1e-12), 0.0)
        self.depth_ = np.where(keep, depth, np.inf)
        raw = ((s - self.baseline_) / self.depth_) @ self.pd_
        self.gain_ = float(np.sum(raw * labels) / max(np.sum(raw * raw), 1e-12))
        if self._s is None or len(self._s) != spikes.shape[1]:
            self._s = self.mean_.copy()
        return self

    def step(self, spikes, cursor, events):
        z = (self._update(spikes) - self.baseline_) / self.depth_
        return self.gain_ * (z @ self.pd_)


class KalmanDecoder(Decoder):
    """Steady-state velocity Kalman filter (Wu et al. 2006).

    State: the intended velocity. Observation: the spike counts of one bin, linear in the
    velocity with Gaussian noise. Trained on cursor kinematics it is the standard filter;
    trained on intention labels from a closed-loop block it is the ReFIT filter (Gilja et al.
    2012), see :func:`bcigym.training.refit`.
    """

    def __init__(self, shrinkage: float = 0.1) -> None:
        self.shrinkage = float(shrinkage)
        self.mean_ = None
        self._x = np.zeros(2)

    def fit_arrays(self, spikes, labels, dt):
        y = np.asarray(spikes, dtype=float)
        x = np.asarray(labels, dtype=float)
        self.mean_ = y.mean(axis=0)
        # State model x[t+1] = A x[t] + w.
        a, *_ = np.linalg.lstsq(x[:-1], x[1:], rcond=None)
        self.A_ = a.T
        resid = x[1:] - x[:-1] @ a
        self.W_ = resid.T @ resid / max(len(resid) - 1, 1) + 1e-9 * np.eye(2)
        # Observation model y = C x + c0 + q.
        design = np.column_stack([x, np.ones(len(x))])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.C_, self.c0_ = coef[:2].T, coef[2]
        q = y - design @ coef
        cov = q.T @ q / max(len(q) - 1, 1)
        diag = np.diag(np.maximum(np.diag(cov), 1e-6))
        cov = (1.0 - self.shrinkage) * cov + self.shrinkage * diag  # keeps it invertible
        ctqi = np.linalg.solve(cov, self.C_).T  # C' Q^-1, shape (2, n)
        info = ctqi @ self.C_
        p = self.W_.copy()
        for _ in range(500):
            pred = self.A_ @ p @ self.A_.T + self.W_
            new = np.linalg.inv(np.linalg.inv(pred) + info)
            if np.allclose(new, p, rtol=1e-10, atol=1e-14):
                p = new
                break
            p = new
        self.K_ = p @ ctqi
        return self

    def reset(self) -> None:
        self._x = np.zeros(2)

    def step(self, spikes, cursor, events):
        pred = self.A_ @ self._x
        innovation = np.asarray(spikes, dtype=float) - self.c0_ - self.C_ @ pred
        self._x = pred + self.K_ @ innovation
        return self._x.copy()
