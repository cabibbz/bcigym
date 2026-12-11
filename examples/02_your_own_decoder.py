"""Enter your own decoder in the benchmark.

A decoder needs ``fit_arrays``, ``reset`` and ``step``. This one is a linear decoder that
also normalises each unit by its variance. Run:  python examples/02_your_own_decoder.py
"""

import numpy as np

import bcigym as bg
from bcigym.benchmark import RECIPES, format_table, leaderboard


class NormalisedLinear(bg.Decoder):
    def __init__(self, smooth_s=0.1):
        self.smooth_s = smooth_s

    def fit_arrays(self, spikes, labels, dt):
        self.a = 1.0 - np.exp(-dt / self.smooth_s)
        self.mean = spikes.mean(axis=0)
        self.scale = spikes.std(axis=0) + 1e-3
        z = self._filter((spikes - self.mean) / self.scale)
        self.weights = np.linalg.solve(z.T @ z + 10.0 * np.eye(z.shape[1]), z.T @ labels)
        self.reset()
        return self

    def _filter(self, z):
        out, state = np.empty_like(z), np.zeros(z.shape[1])
        for t, row in enumerate(z):
            state = state + self.a * (row - state)
            out[t] = state
        return out

    def reset(self):
        self.state = np.zeros(len(self.mean))

    def step(self, spikes, cursor, events):
        self.state += self.a * ((spikes - self.mean) / self.scale - self.state)
        return self.state @ self.weights


recipes = {
    "linear": RECIPES["linear"],
    "mine": lambda env: bg.calibrate(env, NormalisedLinear(), seed=1001),
    "mine + self-recalibration": lambda env: bg.calibrate(
        env, bg.RetrospectiveRecalibration(NormalisedLinear()), seed=1001
    ),
}
board = leaderboard(recipes, ["stable", "unit_loss"], subjects=2, minutes=4.0)
print("targets per minute in the last two minutes")
print(format_table(board))
