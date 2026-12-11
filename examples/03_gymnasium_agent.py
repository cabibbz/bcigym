"""The environment through the plain Gymnasium API, as a learning agent would use it.

The agent here is not a neural network: it is a least-squares decoder trained online from
the dense reward's ingredients, to show the loop. Any Gymnasium-compatible library can take
its place. Run:  python examples/03_gymnasium_agent.py
"""

import gymnasium as gym
import numpy as np

import bcigym  # noqa: F401  (registers the environments)

env = gym.make("bcigym/CenterOut-v0", observe_target=True, reward="dense", episode_trials=8)
n_units = env.observation_space["spikes"].shape[0]

# Recursive least squares from smoothed spikes to "velocity that would reduce the error".
weights = np.zeros((n_units + 1, 2))
p = np.eye(n_units + 1) * 10.0
smooth = np.zeros(n_units)

for episode in range(12):
    obs, info = env.reset(seed=episode)
    total, done = 0.0, False
    while not done:
        smooth += 0.2 * (obs["spikes"] - smooth)
        x = np.append(smooth, 1.0)
        # Early on, explore by heading for the target (it is in the observation here).
        teacher = np.clip(2.0 * (obs["target"] - obs["cursor"]), -0.8, 0.8)
        action = x @ weights if episode >= 4 else teacher
        gain = p @ x / (1.0 + x @ p @ x)
        weights += np.outer(gain, teacher - x @ weights)
        p -= np.outer(gain, x @ p)
        obs, reward, terminated, truncated, info = env.step(action.astype(np.float32))
        total += reward
        done = terminated or truncated
    who = "decoding" if episode >= 4 else "teacher "
    print(f"episode {episode:2d} ({who}): return {total:6.2f}, "
          f"{info['time_s']:5.1f} s for 8 targets")
