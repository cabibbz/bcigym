"""The numbers behind "What the simulator reproduces" in the README.

Run:  python benchmarks/phenomena.py      (a few minutes)
"""

from __future__ import annotations

import numpy as np

import bcigym as bg


def rate(env, decoder, key="targets_per_min", seeds=(10, 11), duration_s=120.0) -> float:
    blocks = [bg.run(env, decoder, duration_s=duration_s, seed=s) for s in seeds]
    return float(np.mean([bg.summarize(b.trials, b.duration_s)[key] for b in blocks]))


def refit_gain(subjects: int = 8) -> None:
    print("1. Closed-loop refit of the Kalman filter (targets per minute)")
    ratios = []
    for subject in range(subjects):
        env = bg.CursorBCIEnv(subject=subject)
        kalman = bg.calibrate(env, bg.KalmanDecoder(), seed=100 + subject)
        refitted = bg.refit(env, kalman, seed=200 + subject)
        a, b = rate(env, kalman), rate(env, refitted)
        ratios.append(b / a)
        gain = 100 * (b / a - 1)
        print(f"   subject {subject}: Kalman {a:5.1f}   ReFIT {b:5.1f}   {gain:+.0f} %")
    print(f"   better in {sum(r > 1 for r in ratios)} of {subjects}, "
          f"mean {100 * (np.mean(ratios) - 1):+.0f} %\n")


def offline_online(subjects: int = 4) -> None:
    print("2. Smoothing of the linear decoder: offline fit against online use")
    for smooth_s in (0.05, 0.1, 0.2, 0.4):
        r2, tpm = [], []
        for subject in range(subjects):
            env = bg.CursorBCIEnv(subject=subject)
            train = bg.calibration_block(env, seed=100 + subject)
            test = bg.calibration_block(env, seed=300 + subject)
            dec = bg.RidgeDecoder(smooth_s=smooth_s, ridge=30.0).fit(train)
            err = dec.predict(test.spikes, test.dt) - test.velocity
            r2.append(1 - (err**2).sum() / ((test.velocity - test.velocity.mean(0)) ** 2).sum())
            tpm.append(rate(env, dec))
        print(f"   {1000 * smooth_s:4.0f} ms: offline R2 {np.mean(r2):.2f}   "
              f"online {np.mean(tpm):5.1f} targets per minute")
    print()


def fitts() -> None:
    print("3. Fitts' law: movement time against index of difficulty, 12 conditions")
    env = bg.CursorBCIEnv(subject=0)
    decoders = {
        "linear": bg.calibrate(env, bg.RidgeDecoder(), seed=1001),
        "ReFIT Kalman": bg.refit(env, bg.calibrate(env, bg.KalmanDecoder(), seed=1001), seed=1002),
    }
    for name, dec in decoders.items():
        ids, times = [], []
        for reach in (0.3, 0.5, 0.8):
            for radius in (0.05, 0.08, 0.12, 0.18):
                cond = bg.CursorBCIEnv(subject=0, reach=reach, target_radius=radius)
                block = bg.run(cond, dec, duration_s=150, seed=5)
                ids.append(bg.index_of_difficulty(reach, 2 * radius))
                times.append(np.mean([t["movement_time_s"] for t in block.trials if t["success"]]))
        slope, intercept = np.polyfit(ids, times, 1)
        r2 = np.corrcoef(ids, times)[0, 1] ** 2
        print(f"   {name:12s}: time = {intercept:+.2f} s + {slope:.2f} s/bit x ID,  r2 = {r2:.2f}")
    print()


def units() -> None:
    print("4. Number of units (linear decoder, bits per second, 3 subjects)")
    for n_units in (8, 16, 32, 64, 128, 256):
        vals = []
        for subject in range(3):
            env = bg.CursorBCIEnv(subject=subject, n_units=n_units)
            vals.append(rate(env, bg.calibrate(env, bg.RidgeDecoder(), seed=1), "bitrate_bps"))
        print(f"   {n_units:4d} units: {np.mean(vals):.2f}")


def random_task(subjects: int = 3) -> None:
    print("\n5. Self-recalibration on the random-target task (targets per minute, minutes 3-4)")
    for scenario in ("stable", "unit_loss", "combined"):
        scores: dict[str, list[float]] = {"fixed": [], "self-recalibrating": []}
        for subject in range(subjects):
            calibration = bg.calibration_block(
                bg.CursorBCIEnv(subject=subject, task="random"), seed=1001
            )
            env = bg.CursorBCIEnv(subject=subject, task="random", scenario=scenario)
            decoders = {
                "fixed": bg.RidgeDecoder(),
                "self-recalibrating": bg.RetrospectiveRecalibration(bg.RidgeDecoder()),
            }
            for name, decoder in decoders.items():
                block = bg.run(env, decoder.fit(calibration), duration_s=240, seed=subject)
                late = [t for t in block.trials if t["end_s"] > 120]
                scores[name].append(60.0 * sum(t["success"] for t in late) / 120.0)
        print(f"   {scenario:10s}: fixed {np.mean(scores['fixed']):5.1f}   "
              f"self-recalibrating {np.mean(scores['self-recalibrating']):5.1f}")


if __name__ == "__main__":
    refit_gain()
    offline_online()
    fitts()
    units()
    random_task()
