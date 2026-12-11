import pytest

import bcigym as bg


@pytest.fixture(scope="session")
def subject0():
    """A stable environment, a calibration block and the reference decoders for one subject."""
    env = bg.CursorBCIEnv(subject=0)
    cal = bg.calibration_block(env, 48, seed=1001)
    kalman = bg.KalmanDecoder().fit(cal)
    return {
        "env": env,
        "cal": cal,
        "linear": bg.RidgeDecoder().fit(cal),
        "pva": bg.PopulationVector().fit(cal),
        "kalman": kalman,
        "refit": bg.refit(env, kalman, 48, seed=1002),
    }


def rate(env, decoder, seeds=(10, 11), duration_s=90.0, key="targets_per_min"):
    blocks = [bg.run(env, decoder, duration_s=duration_s, seed=s) for s in seeds]
    return sum(bg.summarize(b.trials, b.duration_s)[key] for b in blocks) / len(blocks)


@pytest.fixture(scope="session")
def score():
    return rate
