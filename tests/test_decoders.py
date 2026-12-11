import copy

import numpy as np
import pytest

import bcigym as bg


def synthetic(n_bins=6000, n_units=30, seed=0):
    """Spike-like data generated exactly by a linear-Gaussian model with smooth velocity."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_bins, 2))
    for t in range(1, n_bins):
        x[t] = 0.95 * x[t - 1] + rng.normal(0, 0.1, 2)
    c = rng.normal(0, 1.0, (n_units, 2))
    y = x @ c.T + 3.0 + rng.normal(0, 1.0, (n_bins, n_units))
    return x, y, c


def test_kalman_filter_recovers_a_linear_gaussian_system():
    x, y, c = synthetic()
    kf = bg.KalmanDecoder(shrinkage=0.0).fit_arrays(y[:4000], x[:4000], 0.02)
    assert kf.A_ == pytest.approx(0.95 * np.eye(2), abs=0.03)
    assert kf.C_ == pytest.approx(c, abs=0.15)
    assert kf.c0_ == pytest.approx(np.full(30, 3.0), abs=0.1)
    kf.reset()
    est = np.array([kf.step(row, None, {}) for row in y[4000:]])
    truth = x[4000:]
    assert np.corrcoef(est[:, 0], truth[:, 0])[0, 1] > 0.9

    # No filter can beat the one that knows the true parameters; ours comes close.
    a, w, q = 0.95 * np.eye(2), 0.01 * np.eye(2), np.eye(30)
    p = np.eye(2)
    for _ in range(300):
        pred = a @ p @ a.T + w
        gain = pred @ c.T @ np.linalg.inv(c @ pred @ c.T + q)
        p = (np.eye(2) - gain @ c) @ pred
    state, ideal = np.zeros(2), []
    for row in y[4000:]:
        state = a @ state
        state = state + gain @ (row - 3.0 - c @ state)
        ideal.append(state)
    best = np.mean((np.array(ideal) - truth) ** 2)
    assert best == pytest.approx(np.trace(p) / 2, rel=0.15)  # the theory holds
    assert np.mean((est - truth) ** 2) < 1.1 * best

    # The stored gain is the fixed point of the Kalman recursion.
    q = np.cov((y[:4000] - x[:4000] @ kf.C_.T - kf.c0_).T)
    p = np.eye(2)
    for _ in range(300):
        pred = kf.A_ @ p @ kf.A_.T + kf.W_
        gain = pred @ kf.C_.T @ np.linalg.inv(kf.C_ @ pred @ kf.C_.T + q)
        p = (np.eye(2) - gain @ kf.C_) @ pred
    assert kf.K_ == pytest.approx(gain, rel=1e-3, abs=1e-6)


def test_linear_decoder_recovers_a_known_map_and_predict_matches_step():
    x, y, _ = synthetic(seed=1)
    dec = bg.RidgeDecoder(smooth_s=0.0, ridge=1e-6).fit_arrays(y, x, 0.02)
    offline = dec.predict(y, 0.02)
    assert np.corrcoef(offline[:, 0], x[:, 0])[0, 1] > 0.75
    smooth = bg.RidgeDecoder(smooth_s=0.1).fit_arrays(y, x, 0.02)
    smooth.reset()
    online = np.array([smooth.step(row, None, {}) for row in y])
    assert online[200:] == pytest.approx(smooth.predict(y, 0.02)[200:], abs=1e-6)
    assert np.corrcoef(online[:, 0], x[:, 0])[0, 1] > np.corrcoef(offline[:, 0], x[:, 0])[0, 1]


def test_population_vector_points_the_right_way(subject0):
    env, cal = subject0["env"], subject0["cal"]
    pva = subject0["pva"]
    tuned = env.population.depth > 3.0
    cos = np.sum(pva.pd_[tuned] * env.population.pd[tuned], axis=1)
    assert np.median(cos) > 0.9  # estimated preferred directions match the true ones
    block = bg.run(env, pva, duration_s=30, seed=5)
    moving = np.linalg.norm(block.intent, axis=1) > 0.6
    agree = np.sum(block.velocity[moving] * block.intent[moving], axis=1)
    assert (agree > 0).mean() > 0.9
    assert len(cal.spikes) == len(cal.velocity)


def test_autopilot_reaches_every_target_with_a_bell_shaped_speed(subject0):
    cal = subject0["cal"]
    assert len(cal.trials) == 48 and all(t["success"] for t in cal.trials)
    speed = np.linalg.norm(cal.velocity, axis=1)
    assert 0.9 < speed.max() < 1.4 and (speed == 0).mean() > 0.1  # moves, then rests
    first = speed[: int(round(0.7 / 0.6 / cal.dt))]  # 0.7 units at a mean of 0.6 per second
    assert first[0] < 0.1 * first.max() and first[-1] < 0.1 * first.max()
    assert np.argmax(first) == pytest.approx(len(first) / 2, abs=2)  # fastest half-way
    # The cursor goes straight: path length equals distance.
    assert all(t["path_length"] == pytest.approx(0.7, abs=0.02) for t in cal.trials)


def test_intention_labels_point_at_the_target_and_vanish_on_it():
    block = bg.Session(
        spikes=np.zeros((3, 4)),
        cursor=np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.98]]),
        velocity=np.array([[0.0, 2.0], [0.3, 0.4], [1.0, 0.0]]),
        target=np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]),
        in_target=np.array([False, False, True]),
        intent=np.zeros((3, 2)),
        dt=0.02,
    )
    labels = block.intention_labels()
    assert labels == pytest.approx(np.array([[2.0, 0.0], [0.0, 0.5], [0.0, 0.0]]))
    assert np.array_equal(block.kinematic_labels(), block.velocity)
    assert block.duration_s == pytest.approx(0.06)
    with pytest.raises(ValueError):
        bg.RidgeDecoder().fit(block, labels="guesses")


def test_run_checks_its_arguments_and_hides_the_target_from_honest_decoders(subject0):
    env = subject0["env"]
    with pytest.raises(ValueError):
        bg.run(env, bg.Oracle())
    with pytest.raises(ValueError):
        bg.run(env, bg.Oracle(), n_trials=2, duration_s=5)

    class Nosy(bg.Decoder):
        seen: set = set()

        def step(self, spikes, cursor, events):
            Nosy.seen |= set(events)
            return np.zeros(2)

    block = bg.run(env, Nosy(), duration_s=1.0, seed=0)
    assert Nosy.seen == set(bg.EVENT_KEYS) and "target" not in Nosy.seen
    assert block.spikes.shape == (50, 96) and env.episode_trials == 16
    framed = bg.run(bg.CursorBCIEnv(render_mode="rgb_array"), bg.Oracle(), n_trials=1, seed=0,
                    frames=True)
    assert len(framed.frames) == len(framed.spikes)


def test_every_reference_decoder_gives_control(subject0, score):
    env = subject0["env"]
    rates = {k: score(env, subject0[k]) for k in ("pva", "kalman", "refit", "linear")}
    rates["oracle"] = score(env, bg.Oracle())
    for name, value in rates.items():
        assert value > 15.0, name  # targets per minute
    assert rates["oracle"] > max(v for k, v in rates.items() if k != "oracle")
    assert rates["linear"] > rates["pva"]


def test_closed_loop_refit_improves_the_kalman_filter(score):
    gains = []
    for subject in (0, 1, 2):
        env = bg.CursorBCIEnv(subject=subject)
        kalman = bg.calibrate(env, bg.KalmanDecoder(), seed=100 + subject)
        refitted = bg.refit(env, kalman, seed=200 + subject)
        assert refitted is not kalman and not np.allclose(refitted.K_, kalman.K_)
        gains.append(score(env, refitted) / score(env, kalman))
    assert min(gains) > 1.15  # in every subject, by at least 15 %


def test_baseline_tracker_cancels_an_offset_and_neutralises_a_dead_unit(subject0):
    cal = subject0["cal"]
    plain = bg.RidgeDecoder().fit(cal)
    tracked = bg.BaselineTracker(bg.RidgeDecoder(), tau_s=2.0).fit(cal)
    rng = np.random.default_rng(0)
    rest = rng.poisson(np.tile(tracked.reference_, (3000, 1))).astype(float)
    change = np.exp(rng.normal(0.0, 0.6, rest.shape[1]))  # each unit's rate has changed
    shifted = rng.poisson(np.tile(tracked.reference_ * change, (3000, 1))).astype(float)
    shifted[:, :5] = 0.0  # and five units have died

    def bias(decoder, data):
        decoder.reset()
        out = np.array([decoder.step(row, None, {}) for row in data])
        return np.linalg.norm(out[1500:].mean(axis=0))

    pushed = bias(plain, shifted)
    print("bias: plain/rest", bias(plain, rest), "plain/shifted", pushed, "tracked/shifted",
          bias(tracked, shifted), "tracked/rest", bias(tracked, rest))
    assert bias(plain, rest) < 0.02
    assert pushed > 0.08  # the plain decoder now pushes the cursor all the time
    assert bias(tracked, shifted) < 0.2 * pushed  # the tracker has cancelled it
    assert bias(tracked, rest) < 0.02
    tracked.reset()
    assert np.array_equal(tracked._mu, tracked.reference_)


def test_self_recalibration_learns_only_from_completed_selections(subject0):
    env, cal = subject0["env"], subject0["cal"]
    dec = bg.RetrospectiveRecalibration(bg.RidgeDecoder(), min_s=10.0, update_every=2).fit(cal)
    before = dec.decoder.weights_.copy()
    block = bg.run(env, dec, duration_s=60.0, seed=3)
    assert dec.updates >= 5 and not np.allclose(dec.decoder.weights_, before)
    assert 0.5 < dec.gain_ < 2.0
    assert bg.summarize(block.trials)["success_rate"] > 0.9

    # With a decoder that never reaches a target there is nothing to learn from.
    stuck = bg.RetrospectiveRecalibration(bg.RidgeDecoder(), min_s=1.0, update_every=1).fit(cal)
    stuck.decoder.weights_ *= 0.0
    stuck.decoder.label_mean_ *= 0.0
    block = bg.run(env, stuck, duration_s=20.0, seed=3)
    assert stuck.updates == 0 and stuck.gain_ == 1.0
    assert len(block.trials) == 2 and not any(t["success"] for t in block.trials)
    dec.reset()
    assert dec._buffered == 0


def test_self_recalibration_keeps_its_speed(subject0):
    env, cal = subject0["env"], subject0["cal"]
    dec = bg.RetrospectiveRecalibration(bg.RidgeDecoder()).fit(cal)
    block = bg.run(env, dec, duration_s=240.0, seed=7)
    speed = np.linalg.norm(block.velocity, axis=1)
    minute = int(60 / block.dt)
    first, last = speed[:minute].mean(), speed[-minute:].mean()
    assert dec.updates > 15
    assert last == pytest.approx(first, rel=0.2)  # no slow-down, no creep


def test_decoders_can_be_copied_and_refitted(subject0):
    twin = copy.deepcopy(subject0["linear"])
    spikes = subject0["cal"].spikes[100]
    twin.reset()
    subject0["linear"].reset()
    assert np.array_equal(twin.step(spikes, None, {}), subject0["linear"].step(spikes, None, {}))
    assert bg.Decoder().fit_arrays(None, None, 0.02) is not None
    with pytest.raises(NotImplementedError):
        bg.Decoder().step(None, None, {})
