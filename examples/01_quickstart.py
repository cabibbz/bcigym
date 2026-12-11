"""Calibrate a decoder, let the simulated user drive it, and score the session.

Run:  python examples/01_quickstart.py
"""

import bcigym as bg

env = bg.CursorBCIEnv(subject=0)  # 96 simulated units, centre-out task

# 1. Open-loop calibration: the computer moves the cursor, the user intends along.
calibration = bg.calibration_block(env, n_trials=48, seed=1)
decoder = bg.RidgeDecoder().fit(calibration)

# 2. Closed loop: the user sees the cursor the decoder moves, and corrects it.
session = bg.run(env, decoder, duration_s=120, seed=2)
stats = bg.summarize(session.trials, session.duration_s)
print(f"{stats['targets_per_min']:.0f} targets per minute, "
      f"{stats['movement_time_s']:.2f} s per target, {stats['bitrate_bps']:.2f} bits/s")

# 3. The same decoder after two minutes of electrode drift.
drifting = bg.CursorBCIEnv(subject=0, scenario="combined")
late = bg.run(drifting, decoder, duration_s=240, seed=2)
last = [t for t in late.trials if t["end_s"] > 120]
print(f"with drift, minutes 3 and 4: {bg.summarize(last, 120)['targets_per_min']:.0f} "
      "targets per minute")
