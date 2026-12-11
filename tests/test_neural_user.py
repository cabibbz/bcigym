import numpy as np
import pytest

import bcigym as bg


def test_tuning_follows_the_cosine_model():
    pop = bg.NeuralPopulation(n_units=50, shared_noise=0.0, seed=3)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rates = np.stack([pop.rates(np.array([np.cos(a), np.sin(a)])) for a in angles])
    tuned = pop.depth > 0
    assert 0.6 < tuned.mean() < 0.95
    best = angles[np.argmax(rates[:, tuned], axis=0)]
    preferred = np.arctan2(pop.pd[tuned, 1], pop.pd[tuned, 0]) % (2 * np.pi)
    err = np.abs((best - preferred + np.pi) % (2 * np.pi) - np.pi)
    assert err.max() <= np.pi / 16 + 1e-9  # the peak is at the preferred direction
    assert np.allclose(rates[:, ~tuned], pop.baseline[~tuned])  # untuned units do not care
    assert (rates >= 0).all()
    assert np.allclose(pop.rates(np.zeros(2)), pop.baseline)


def test_spike_counts_are_poisson_without_shared_noise_and_overdispersed_with_it():
    rng = np.random.default_rng(0)
    quiet = bg.NeuralPopulation(n_units=40, shared_noise=0.0, seed=1)
    counts = np.stack([quiet.sample(np.zeros(2), 0.5, rng) for _ in range(4000)])
    fano = counts.var(axis=0) / counts.mean(axis=0)
    assert np.median(fano) == pytest.approx(1.0, abs=0.06)
    assert counts.mean(axis=0) == pytest.approx(quiet.baseline * 0.5, rel=0.15)

    noisy = bg.NeuralPopulation(n_units=40, shared_noise=0.3, shared_noise_tau_s=1.0, seed=1)
    counts = np.stack([noisy.sample(np.zeros(2), 0.5, rng) for _ in range(4000)])
    assert np.median(counts.var(axis=0) / counts.mean(axis=0)) > 1.2
    corr = np.corrcoef(counts.T)
    assert np.median(corr[np.triu_indices(40, 1)]) > 0.03  # shared gain correlates units


def test_drift_operations_and_restore():
    rng = np.random.default_rng(0)
    pop = bg.NeuralPopulation(n_units=400, seed=0)
    before = (pop.baseline.copy(), pop.pd.copy())

    pop.rotate_pds(np.deg2rad(20), rng)
    cos = np.sum(pop.pd * before[1], axis=1)
    assert np.allclose(np.linalg.norm(pop.pd, axis=1), 1.0)
    assert np.rad2deg(np.arccos(np.clip(cos, -1, 1))).std() == pytest.approx(12.0, abs=2.5)

    pop.drift_baseline(0.3, rng)
    assert np.log(pop.baseline / before[0]).std() == pytest.approx(0.3, rel=0.15)

    assert pop.drop_units(0.25, rng) == (~pop.alive).sum()
    assert 0.17 < (~pop.alive).mean() < 0.33
    assert np.all(pop.rates(np.array([1.0, 0.0]))[~pop.alive] == 0)
    assert np.all(pop.sample(np.array([1.0, 0.0]), 0.02, rng)[~pop.alive] == 0)

    swapped = pop.replace_units(0.5, rng)
    assert 150 < swapped < 250

    pop.restore()
    assert np.array_equal(pop.baseline, before[0]) and np.array_equal(pop.pd, before[1])
    assert pop.alive.all()


def test_drift_rates_are_per_minute_whatever_the_time_step():
    for dt in (0.02, 0.1):
        pop = bg.NeuralPopulation(n_units=300, seed=0)
        start = pop.baseline.copy(), pop.pd.copy()
        drift = bg.Drift(baseline_per_min=0.2, tuning_deg_per_min=15.0, loss_per_min=0.1)
        rng = np.random.default_rng(1)
        for _ in range(int(round(60.0 / dt))):
            drift.apply(pop, dt, rng)
        assert np.log(pop.baseline / start[0]).std() == pytest.approx(0.2, rel=0.2)
        ang = np.rad2deg(np.arccos(np.clip(np.sum(pop.pd * start[1], axis=1), -1, 1)))
        assert np.sqrt(np.mean(ang**2)) == pytest.approx(15.0, rel=0.2)
        assert (~pop.alive).mean() == pytest.approx(0.1, abs=0.05)
    assert bg.SCENARIOS["stable"].is_stable and not bg.SCENARIOS["combined"].is_stable


def test_same_subject_same_tuning_and_validation():
    a, b = bg.NeuralPopulation(seed=5), bg.NeuralPopulation(seed=5)
    assert np.array_equal(a.pd, b.pd) and np.array_equal(a.baseline, b.baseline)
    assert not np.array_equal(a.pd, bg.NeuralPopulation(seed=6).pd)
    with pytest.raises(ValueError):
        bg.NeuralPopulation(n_units=0)


def quiet_user(**kw):
    return bg.SimulatedUser(intent_noise=0.0, intent_tau_s=0.0, **kw)


def test_user_aims_at_the_target_and_slows_down_near_it():
    rng = np.random.default_rng(0)
    user = quiet_user(visual_delay_s=0.0, slow_radius=0.4)
    user.reset(0.02, np.zeros(2))
    far = user.step(np.zeros(2), np.array([0.6, 0.8]), rng)
    assert far == pytest.approx([0.6, 0.8])  # unit length, straight at the target
    near = user.step(np.array([0.6, 0.7]), np.array([0.6, 0.8]), rng)
    assert near == pytest.approx([0.0, 0.25])  # 0.1 away with slow_radius 0.4
    on = user.step(np.array([0.6, 0.8]), np.array([0.6, 0.8]), rng)
    assert np.allclose(on, 0.0)


def test_user_reacts_only_after_the_visual_delay():
    rng = np.random.default_rng(0)
    user = quiet_user(visual_delay_s=0.1)
    user.reset(0.02, np.zeros(2))
    target = np.array([0.0, 0.9])
    for _ in range(10):
        user.step(np.zeros(2), target, rng)
    jumped = np.array([0.9, 0.9])  # the cursor is suddenly to the right of the target
    seen = [user.step(jumped, target, rng) for _ in range(8)]
    assert all(s == pytest.approx([0.0, 1.0]) for s in seen[:4])  # still aiming up
    assert seen[5][0] < -0.9  # five steps of 20 ms later: aiming left


def test_user_noise_lag_and_engagement():
    rng = np.random.default_rng(0)
    target = np.array([1.0, 0.0])
    lagged = bg.SimulatedUser(intent_noise=0.0, intent_tau_s=0.1, visual_delay_s=0.0)
    lagged.reset(0.02, np.zeros(2))
    first = lagged.step(np.zeros(2), target, rng)
    assert 0.1 < first[0] < 0.3  # one step of a 100 ms lag
    noisy = bg.SimulatedUser(intent_noise=0.1, visual_delay_s=0.0)
    noisy.reset(0.02, np.zeros(2))
    xs = np.array([noisy.step(np.zeros(2), target, rng) for _ in range(20000)])
    assert xs[500:, 1].std() == pytest.approx(0.1, rel=0.2)
    assert xs[500:, 0].mean() == pytest.approx(1.0, abs=0.02)
    watching = quiet_user(visual_delay_s=0.0, engagement=0.5)
    watching.reset(0.02, np.zeros(2))
    assert watching.step(np.zeros(2), target, rng) == pytest.approx([0.5, 0.0])


def test_user_prediction_compensates_the_delay():
    rng = np.random.default_rng(0)
    target = np.array([0.0, 0.0])
    aims = {}
    for prediction in (0.0, 1.0):
        user = quiet_user(visual_delay_s=0.1, prediction=prediction, slow_radius=1.0)
        user.reset(0.02, np.array([-0.5, 0.0]))
        for k in range(20):
            cursor = np.array([-0.5 + 0.02 * k, 0.0])  # moving right at 1 unit per second
            aims[prediction] = user.step(cursor, target, rng)
    # Without prediction the user aims from where the cursor was 0.1 s ago (0.1 further).
    assert aims[0.0][0] - aims[1.0][0] == pytest.approx(0.1, abs=0.01)
