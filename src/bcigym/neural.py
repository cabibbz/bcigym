"""A population of velocity-tuned spiking units, and the ways it changes over time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["NeuralPopulation", "Drift", "SCENARIOS"]


class NeuralPopulation:
    """Cosine-tuned Poisson units driven by the user's intended velocity.

    The firing rate of unit ``i`` for an intended velocity ``u`` (a 2-vector of length 0 to
    about 1) is::

        rate_i = gain * max(0, baseline_i + depth_i * (pd_i . u) + speed_i * |u|)

    where ``pd_i`` is the unit's preferred direction and ``gain`` is a slow fluctuation
    shared by all units (it makes spike counts over-dispersed and correlated, as recorded
    counts are). Spike counts in a bin are Poisson.

    This is the textbook encoding model of motor cortex (Georgopoulos et al. 1982; Moran &
    Schwartz 1999). It leaves out a great deal: neural dynamics, tuning to position and
    force, changes of tuning with context.

    Parameters
    ----------
    n_units:
        Number of recorded units.
    mean_rate_hz:
        Mean baseline rate; individual baselines are log-normal around it.
    tuned_fraction:
        Fraction of units with directional tuning. The rest only add noise.
    shared_noise:
        Standard deviation of the shared log-gain fluctuation (0 turns it off).
    seed:
        Seed for the tuning parameters: the "subject".
    """

    def __init__(
        self,
        n_units: int = 96,
        mean_rate_hz: float = 10.0,
        tuned_fraction: float = 0.8,
        shared_noise: float = 0.1,
        shared_noise_tau_s: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        if n_units < 1:
            raise ValueError("n_units must be at least 1")
        self.n_units = int(n_units)
        self.mean_rate_hz = float(mean_rate_hz)
        self.tuned_fraction = float(tuned_fraction)
        self.shared_noise = float(shared_noise)
        self.shared_noise_tau_s = float(shared_noise_tau_s)
        rng = np.random.default_rng(seed)
        self.baseline, self.depth, self.pd, self.speed = self._draw(self.n_units, rng)
        self.alive = np.ones(self.n_units, dtype=bool)
        self._log_gain = 0.0
        self._pristine = self._state()

    def _draw(self, n: int, rng: np.random.Generator):
        baseline = self.mean_rate_hz * np.exp(rng.normal(-0.125, 0.5, n))
        tuned = rng.random(n) < self.tuned_fraction
        depth = baseline * rng.uniform(0.2, 0.8, n) * tuned
        angle = rng.uniform(0.0, 2.0 * np.pi, n)
        pd = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        speed = baseline * rng.normal(0.0, 0.1, n) * tuned
        return baseline, depth, pd, speed

    # -- state ---------------------------------------------------------------------------
    def _state(self) -> tuple:
        return (
            self.baseline.copy(), self.depth.copy(), self.pd.copy(), self.speed.copy(),
            self.alive.copy(),
        )

    def restore(self) -> None:
        """Undo all drift: back to the tuning the population was created with."""
        self.baseline, self.depth, self.pd, self.speed, self.alive = (
            a.copy() for a in self._pristine
        )
        self._log_gain = 0.0

    # -- encoding ------------------------------------------------------------------------
    def rates(self, intent: np.ndarray) -> np.ndarray:
        """Firing rates in Hz for an intended velocity, without the shared fluctuation."""
        intent = np.asarray(intent, dtype=float)
        drive = self.baseline + self.depth * (self.pd @ intent)
        drive = drive + self.speed * float(np.hypot(intent[0], intent[1]))
        return np.maximum(drive, 0.0) * self.alive

    def sample(self, intent: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Spike counts in one bin of ``dt`` seconds."""
        if self.shared_noise > 0:
            a = dt / self.shared_noise_tau_s
            self._log_gain += -a * self._log_gain + self.shared_noise * np.sqrt(2 * a) * (
                rng.standard_normal()
            )
        return rng.poisson(self.rates(intent) * np.exp(self._log_gain) * dt)

    # -- nonstationarity -----------------------------------------------------------------
    def drift_baseline(self, sigma: float, rng: np.random.Generator) -> None:
        """Multiply every baseline rate by a log-normal factor of spread ``sigma``."""
        self.baseline = self.baseline * np.exp(rng.normal(0.0, sigma, self.n_units))

    def rotate_pds(self, sigma_rad: float, rng: np.random.Generator) -> None:
        """Rotate every preferred direction by an independent normal angle."""
        ang = rng.normal(0.0, sigma_rad, self.n_units)
        c, s = np.cos(ang), np.sin(ang)
        x, y = self.pd[:, 0].copy(), self.pd[:, 1].copy()
        self.pd = np.stack([c * x - s * y, s * x + c * y], axis=1)

    def drop_units(self, fraction: float, rng: np.random.Generator) -> int:
        """Silence each live unit with probability ``fraction``. Returns how many."""
        lost = self.alive & (rng.random(self.n_units) < fraction)
        self.alive = self.alive & ~lost
        return int(lost.sum())

    def replace_units(self, fraction: float, rng: np.random.Generator) -> int:
        """Give a random ``fraction`` of the units entirely new tuning (electrode moved)."""
        swap = rng.random(self.n_units) < fraction
        k = int(swap.sum())
        if k:
            b, d, p, s = self._draw(k, rng)
            self.baseline[swap], self.depth[swap], self.pd[swap], self.speed[swap] = b, d, p, s
            self.alive[swap] = True
        return k


@dataclass(frozen=True)
class Drift:
    """How fast the recorded population changes while the decoder is in use.

    The first two are random walks, given as the spread reached after one minute. The last
    two are rates: the expected fraction of units affected per minute.
    """

    baseline_per_min: float = 0.0  #: spread of log baseline rate after one minute
    tuning_deg_per_min: float = 0.0  #: spread of preferred direction after one minute
    loss_per_min: float = 0.0  #: fraction of units that fall silent per minute
    turnover_per_min: float = 0.0  #: fraction of units replaced by new ones per minute

    def apply(self, pop: NeuralPopulation, dt: float, rng: np.random.Generator) -> None:
        minutes = dt / 60.0
        if self.baseline_per_min:
            pop.drift_baseline(self.baseline_per_min * np.sqrt(minutes), rng)
        if self.tuning_deg_per_min:
            pop.rotate_pds(np.deg2rad(self.tuning_deg_per_min) * np.sqrt(minutes), rng)
        if self.loss_per_min:
            pop.drop_units(self.loss_per_min * minutes, rng)
        if self.turnover_per_min:
            pop.replace_units(self.turnover_per_min * minutes, rng)

    @property
    def is_stable(self) -> bool:
        return not (
            self.baseline_per_min or self.tuning_deg_per_min or self.loss_per_min
            or self.turnover_per_min
        )


#: Named drift scenarios. The rates are time-lapse: changes that take days or weeks with a
#: real implant are compressed into minutes, so that a five-minute session shows them.
SCENARIOS: dict[str, Drift] = {
    "stable": Drift(),
    "baseline_drift": Drift(baseline_per_min=0.2),
    "tuning_drift": Drift(tuning_deg_per_min=25.0),
    "unit_loss": Drift(loss_per_min=0.08),
    "turnover": Drift(turnover_per_min=0.08),
    "combined": Drift(
        baseline_per_min=0.12, tuning_deg_per_min=12.0, loss_per_min=0.03, turnover_per_min=0.03
    ),
}
