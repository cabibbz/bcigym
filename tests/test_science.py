"""The simulator has to reproduce the known phenomena of closed-loop BCI control."""

import numpy as np
import pytest

import bcigym as bg
from bcigym.benchmark import RECIPES, evaluate, format_table, leaderboard
from bcigym.cli import main


def test_fitts_law(subject0):
    ids, times = [], []
    for reach in (0.3, 0.8):
        for radius in (0.05, 0.1, 0.18):
            env = bg.CursorBCIEnv(subject=0, reach=reach, target_radius=radius)
            block = bg.run(env, subject0["linear"], duration_s=90, seed=5)
            outward = [t for t in block.trials if t["success"]]
            ids.append(bg.index_of_difficulty(reach, 2 * radius))
            times.append(np.mean([t["movement_time_s"] for t in outward]))
    slope, _ = np.polyfit(ids, times, 1)
    assert slope > 0.3  # seconds per bit
    assert np.corrcoef(ids, times)[0, 1] ** 2 > 0.8


def test_offline_accuracy_does_not_rank_decoders_online(score):
    """More smoothing fits recorded data better and controls worse."""
    offline, online = {}, {}
    for smooth_s in (0.05, 0.3):
        r2, tpm = [], []
        for subject in (0, 1):
            env = bg.CursorBCIEnv(subject=subject)
            train = bg.calibration_block(env, seed=100 + subject)
            test = bg.calibration_block(env, seed=300 + subject)
            dec = bg.RidgeDecoder(smooth_s=smooth_s, ridge=30.0).fit(train)
            err = dec.predict(test.spikes, test.dt) - test.velocity
            r2.append(1 - (err**2).sum() / ((test.velocity - test.velocity.mean(0)) ** 2).sum())
            tpm.append(score(env, dec))
        offline[smooth_s], online[smooth_s] = np.mean(r2), np.mean(tpm)
    assert offline[0.3] > offline[0.05] + 0.03
    assert online[0.05] > 1.15 * online[0.3]


def test_more_units_give_better_control(score):
    rates = []
    for n_units in (12, 48, 192):
        env = bg.CursorBCIEnv(subject=1, n_units=n_units)
        rates.append(score(env, bg.calibrate(env, bg.RidgeDecoder(), seed=1), key="bitrate_bps"))
    assert rates[0] < rates[1] < rates[2]


def test_the_user_corrects_a_rotated_decoder(subject0, score):
    """Closed loop forgives errors that would be fatal open loop."""

    class Rotated(bg.Decoder):
        def __init__(self, inner, degrees):
            a = np.deg2rad(degrees)
            self.inner, self.r = inner, np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

        def reset(self):
            self.inner.reset()

        def step(self, spikes, cursor, events):
            return self.r @ self.inner.step(spikes, cursor, events)

    env = subject0["env"]
    straight = score(env, subject0["linear"], seeds=(10,))
    assert score(env, Rotated(subject0["linear"], 30), seeds=(10,)) > 0.6 * straight
    assert score(env, Rotated(subject0["linear"], 120), seeds=(10,)) < 0.2 * straight


def test_delay_and_noise_in_the_user_cost_performance(subject0, score):
    dec = subject0["linear"]
    base = score(subject0["env"], dec, seeds=(10,))
    slow = bg.CursorBCIEnv(subject=0, user=bg.SimulatedUser(visual_delay_s=0.4))
    shaky = bg.CursorBCIEnv(subject=0, user=bg.SimulatedUser(intent_noise=0.5))
    assert score(slow, dec, seeds=(10,)) < 0.9 * base
    assert score(shaky, dec, seeds=(10,)) < 0.9 * base


@pytest.fixture(scope="module")
def drift_scores():
    recipes = {k: RECIPES[k] for k in ("linear", "linear + self-recalibration")}
    scenarios = ["stable", "unit_loss", "turnover", "baseline_drift"]
    return leaderboard(recipes, scenarios, subjects=2, minutes=4.0, score_last_minutes=1.5)


def test_a_fixed_decoder_degrades_under_drift(drift_scores):
    fixed = drift_scores["linear"]
    for scenario in ("unit_loss", "turnover", "baseline_drift"):
        assert fixed[scenario]["targets_per_min"] < 0.8 * fixed["stable"]["targets_per_min"]


def test_self_recalibration_recovers_most_of_the_loss(drift_scores):
    fixed, adaptive = drift_scores["linear"], drift_scores["linear + self-recalibration"]
    stable = fixed["stable"]["targets_per_min"]
    assert adaptive["stable"]["targets_per_min"] > 0.9 * stable  # costs little when stable
    for scenario in ("unit_loss", "turnover", "baseline_drift"):
        assert adaptive[scenario]["targets_per_min"] > 1.25 * fixed[scenario]["targets_per_min"]
        assert adaptive[scenario]["targets_per_min"] > 0.75 * stable


def test_benchmark_helpers_and_cli(capsys):
    row = evaluate(RECIPES["oracle (upper bound)"], "stable", subjects=1, minutes=0.5,
                   score_last_minutes=0.5)
    assert row["success_rate"] == 1.0 and row["targets_per_min"] > 25
    board = {"a": {"stable": row}, "bb": {"stable": row}}
    text = format_table(board)
    assert "stable" in text and text.count("\n") == 2
    assert format_table(board, markdown=True).startswith("| decoder | stable |")
    assert main(["demo", "--decoder", "oracle (upper bound)"]) == 0
    assert "targets per minute" in capsys.readouterr().out
    assert main(["benchmark", "--subjects", "1", "--minutes", "0.5", "--scenarios", "stable",
                 "--decoders", "linear", "--markdown", "--metric", "targets_per_min",
                 "success_rate"]) == 0
    out = capsys.readouterr().out
    assert out.count("| linear |") == 2 and "success_rate in the last" in out


def test_metrics_on_known_trials():
    trials = [
        {"success": True, "time_s": 1.5, "movement_time_s": 1.0, "distance": 0.7, "width": 0.2,
         "path_length": 0.8},
        {"success": False, "time_s": 8.0, "movement_time_s": 8.0, "distance": 0.7,
         "width": 0.2, "path_length": 3.0},
        {"success": True, "time_s": 2.5, "movement_time_s": 2.0, "distance": 0.7, "width": 0.2,
         "path_length": 0.6},
    ]
    s = bg.summarize(trials)
    bits = np.log2(0.7 / 0.2 + 1)
    assert bg.index_of_difficulty(0.7, 0.2) == pytest.approx(bits)
    assert s["n_trials"] == 3 and s["success_rate"] == pytest.approx(2 / 3)
    assert s["targets_per_min"] == pytest.approx(60 * 2 / 12.0)
    assert s["movement_time_s"] == pytest.approx(1.5)
    assert s["bitrate_bps"] == pytest.approx(2 * bits / 12.0)
    assert s["path_efficiency"] == pytest.approx((0.75 + 1.0) / 2)
    assert bg.summarize(trials, duration_s=24.0)["targets_per_min"] == pytest.approx(5.0)
    empty = bg.summarize([])
    assert empty["n_trials"] == 0 and empty["targets_per_min"] == 0.0
