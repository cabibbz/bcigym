"""Decoders that keep themselves calibrated while in use, without being told the targets."""

from __future__ import annotations

import copy
from collections import deque

import numpy as np

from .decoders import Decoder

__all__ = ["BaselineTracker", "RetrospectiveRecalibration"]


class BaselineTracker(Decoder):
    """Follow each unit's mean rate and subtract its change before decoding.

    A running average of every unit's spike count is compared with the unit's mean in the
    training data, and the difference is removed from the decoder's input. This cancels
    slow changes of baseline rate, and it turns a unit that has fallen silent into a
    constant instead of a persistent pull on the cursor. It cannot follow changes of
    tuning. (Baseline re-estimation of this kind is part of most clinical systems, for
    example Jarosiewicz et al. 2015.)
    """

    def __init__(self, decoder: Decoder, tau_s: float = 20.0) -> None:
        self.decoder = decoder
        self.tau_s = float(tau_s)
        self._mu = None

    def fit_arrays(self, spikes, labels, dt):
        self.decoder.fit_arrays(spikes, labels, dt)
        self.reference_ = np.asarray(spikes, dtype=float).mean(axis=0)
        self._a = float(1.0 - np.exp(-dt / self.tau_s))
        if self._mu is None or len(self._mu) != len(self.reference_):
            self._mu = self.reference_.copy()
        return self

    def reset(self) -> None:
        self.decoder.reset()
        self._mu = self.reference_.copy()

    def step(self, spikes, cursor, events):
        spikes = np.asarray(spikes, dtype=float)
        self._mu = self._mu + self._a * (spikes - self._mu)
        return self.decoder.step(spikes - (self._mu - self.reference_), cursor, events)


class RetrospectiveRecalibration(Decoder):
    """Retrain on the user's own recent successes (retrospective target inference).

    When a target is acquired, the place where the cursor came to rest is taken as where the
    user wanted to go during that trial (Jarosiewicz et al. 2015). The trial's spikes are
    labelled with velocities pointing there, zero during the final dwell, and the wrapped
    decoder is refitted on the most recent ``window_s`` seconds of such trials. No target is
    ever given to the decoder: it learns only from selections the user completed. If control
    gets so poor that nothing is acquired, there is nothing to learn from.

    Each refit is followed by a gain correction. A regression trained on its own output
    predicts a little less speed than it was given, so without a correction the cursor
    slows down with every update (in this simulator, to less than half speed within five
    minutes), and the obvious corrections either still shrink or creep upwards. Here the
    refitted decoder is rescaled so that its mean speed on the recent data equals the mean
    speed the cursor had before the first update.
    """

    def __init__(
        self,
        decoder: Decoder,
        window_s: float = 90.0,
        min_s: float = 30.0,
        update_every: int = 4,
        dwell_s: float = 0.5,
    ) -> None:
        self.decoder = decoder
        self.window_s, self.min_s = float(window_s), float(min_s)
        self.update_every, self.dwell_s = int(update_every), float(dwell_s)
        self.updates = 0
        self.gain_ = 1.0
        self._reference_speed = None
        self._clear()

    def _clear(self) -> None:
        self._trial: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._buffer: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self._buffered = 0
        self._since = 0

    def fit_arrays(self, spikes, labels, dt):
        self.decoder.fit_arrays(spikes, labels, dt)
        self._dt = float(dt)
        return self

    def reset(self) -> None:
        self.decoder.reset()
        self._clear()

    def step(self, spikes, cursor, events):
        if events.get("trial_ended"):
            if events.get("acquired") and self._trial:
                self._learn(np.asarray(events["selected_position"], dtype=float))
            self._trial = []
        v = self.gain_ * np.asarray(self.decoder.step(spikes, cursor, events), dtype=float)
        self._trial.append((np.asarray(spikes, float), np.asarray(cursor, float), v))
        return v

    def _learn(self, selected: np.ndarray) -> None:
        y = np.stack([r[0] for r in self._trial])
        pos = np.stack([r[1] for r in self._trial])
        vel = np.stack([r[2] for r in self._trial])
        to = selected - pos
        dist = np.linalg.norm(to, axis=1, keepdims=True)
        labels = to / np.maximum(dist, 1e-9) * np.linalg.norm(vel, axis=1, keepdims=True)
        hold = max(int(round(self.dwell_s / self._dt)), 1)
        labels[-hold:] = 0.0
        if not np.any(labels):
            return  # the cursor never moved: nothing to learn from this trial
        self._buffer.append((y, labels))
        self._buffered += len(y)
        while self._buffered * self._dt > self.window_s and len(self._buffer) > 1:
            self._buffered -= len(self._buffer.popleft()[0])
        self._since += 1
        if self._since >= self.update_every and self._buffered * self._dt >= self.min_s:
            self._since = 0
            y = np.concatenate([b[0] for b in self._buffer])
            lab = np.concatenate([b[1] for b in self._buffer])
            moving = np.linalg.norm(lab, axis=1) > 1e-9
            if moving.sum() * self._dt < 0.25 * self.min_s:
                return  # too little movement in the buffer to fit directions from
            if self._reference_speed is None:
                # How fast the cursor moved under the decoder as first calibrated.
                self._reference_speed = float(np.linalg.norm(lab[moving], axis=1).mean())
            self.decoder.fit_arrays(y, lab, self._dt)  # keeps its running state
            self.gain_ = self._matched_gain(y, moving)
            self.updates += 1

    def _matched_gain(self, spikes: np.ndarray, moving: np.ndarray) -> float:
        """Scale that gives the refitted decoder the reference mean speed on recent data."""
        trial = copy.deepcopy(self.decoder)
        trial.reset()
        origin = np.zeros(2)
        pred = np.stack([np.asarray(trial.step(row, origin, {}), dtype=float) for row in spikes])
        speed = float(np.linalg.norm(pred[moving], axis=1).mean())
        if not np.isfinite(speed) or speed <= 0:
            return 1.0
        return float(np.clip(self._reference_speed / speed, 0.3, 3.0))
