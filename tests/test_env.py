import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import bcigym as bg


def steer(env, obs, info, gain=4.0):
    """Go straight to the target (the test knows where it is)."""
    return np.clip(gain * (info["target"] - obs["cursor"]), -env.max_speed, env.max_speed)


@pytest.mark.parametrize(
    "env_id", ["bcigym/CenterOut-v0", "bcigym/RandomTarget-v0", "bcigym/CenterOutDrift-v0"]
)
def test_registered_environments_pass_the_gymnasium_checker(env_id):
    env = gym.make(env_id)
    check_env(env.unwrapped, skip_render_check=True)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert set(bg.EVENT_KEYS) <= set(info)


def test_observation_and_action_spaces():
    env = bg.CursorBCIEnv(n_units=32, observe_target=True)
    obs, _ = env.reset(seed=0)
    assert obs["spikes"].shape == (32,) and obs["spikes"].dtype == np.float32
    assert set(obs) == {"spikes", "cursor", "target"}
    assert env.action_space.shape == (2,)
    assert set(bg.CursorBCIEnv().reset(seed=0)[0]) == {"spikes", "cursor"}


def test_seeding_is_reproducible():
    def rollout(seed, policy_seed=0):
        env = bg.CursorBCIEnv()
        rng = np.random.default_rng(policy_seed)
        obs, _ = env.reset(seed=seed)
        out = [obs["spikes"].copy()]
        for _ in range(200):
            obs, *_ = env.step(rng.uniform(-1, 1, 2))
            out.append(obs["spikes"].copy())
        return np.array(out)

    assert np.array_equal(rollout(3), rollout(3))
    assert not np.array_equal(rollout(3), rollout(4))


def test_same_seed_gives_every_policy_the_same_targets_and_drift():
    def targets_and_tuning(gain):
        env = bg.CursorBCIEnv(scenario="combined")
        obs, info = env.reset(seed=11)
        seen = [info["target"].copy()]
        for _ in range(1500):
            obs, _, _, _, info = env.step(steer(env, obs, info, gain))
            if info["trial_ended"]:
                seen.append(info["target"].copy())
        return np.array(seen[:8]), env.population.pd.copy(), env.population.alive.copy()

    fast, slow = targets_and_tuning(4.0), targets_and_tuning(1.5)
    assert np.array_equal(fast[0], slow[0])
    assert np.array_equal(fast[1], slow[1]) and np.array_equal(fast[2], slow[2])


def test_a_target_is_acquired_after_the_dwell_time():
    env = bg.CursorBCIEnv(dwell_s=0.4, target_radius=0.1)
    obs, info = env.reset(seed=0)
    target = info["target"].copy()
    total, step = 0.0, 0
    while not info["trial_ended"] and step < 400:
        obs, reward, terminated, truncated, info = env.step(steer(env, obs, info))
        total += reward
        step += 1
        assert not terminated
    assert info["acquired"] and not info["timed_out"] and total == 1.0
    trial = env.trials[0]
    assert trial["success"] and trial["distance"] == pytest.approx(0.7)
    assert trial["movement_time_s"] == pytest.approx(trial["time_s"] - 0.4)
    assert trial["time_s"] == pytest.approx(step * env.dt)
    assert np.linalg.norm(info["selected_position"] - target) <= 0.1
    assert trial["path_length"] == pytest.approx(0.7, abs=0.1)
    assert not np.array_equal(info["target"], target)  # the next trial has begun


def test_leaving_the_target_restarts_the_dwell_and_timeouts_fail():
    env = bg.CursorBCIEnv(dwell_s=0.5, timeout_s=2.0, target_radius=0.1)
    obs, info = env.reset(seed=0)
    ended = None
    for k in range(200):
        action = steer(env, obs, info)
        if info["in_target"] and k % 10 == 0:
            action = np.array([env.max_speed, env.max_speed])  # knock the cursor out
        obs, reward, _, _, info = env.step(action)
        if info["trial_ended"]:
            ended = info
            break
    assert ended is not None and ended["timed_out"] and not ended["acquired"]
    assert reward == 0.0 and ended["selected_position"] is None
    assert env.trials[0]["success"] is False
    assert env.trials[0]["time_s"] == pytest.approx(2.0)


def test_episode_length_and_centre_out_sequence():
    env = bg.CursorBCIEnv(episode_trials=4)
    obs, info = env.reset(seed=2)
    targets, truncated = [info["target"].copy()], False
    while not truncated:
        obs, _, _, truncated, info = env.step(steer(env, obs, info))
        if info["trial_ended"]:
            targets.append(info["target"].copy())
    assert len(env.trials) == 4
    radii = np.linalg.norm(targets[:4], axis=1)
    assert radii == pytest.approx([0.7, 0.0, 0.7, 0.0])  # out, back, out, back


def test_random_targets_stay_inside_and_away_from_the_cursor():
    env = bg.CursorBCIEnv(task="random")
    obs, info = env.reset(seed=0)
    for _ in range(3000):
        prev = obs["cursor"].copy()
        obs, _, _, _, info = env.step(steer(env, obs, info))
        if info["trial_ended"]:
            assert np.all(np.abs(info["target"]) <= 1 - env.target_radius)
            assert np.linalg.norm(info["target"] - prev) > 2.5 * env.target_radius
    assert len(env.trials) > 20 and all(t["success"] for t in env.trials)


def test_the_cursor_cannot_leave_the_workspace_and_actions_are_clipped():
    env = bg.CursorBCIEnv()
    env.reset(seed=0)
    obs, *_ = env.step(np.array([100.0, -100.0]))
    assert obs["cursor"] == pytest.approx([3.0 * 0.02, -3.0 * 0.02])
    for _ in range(100):
        obs, *_ = env.step(np.array([100.0, -100.0]))
    assert obs["cursor"] == pytest.approx([1.0, -1.0])


def test_drift_is_undone_by_reset_unless_asked_to_keep_it():
    env = bg.CursorBCIEnv(scenario="combined")
    pristine = env.population.pd.copy()
    env.reset(seed=0)
    for _ in range(500):
        env.step(np.zeros(2))
    drifted = env.population.pd.copy()
    assert not np.allclose(drifted, pristine)
    env.reset(seed=1, options={"keep_drift": True})
    assert np.array_equal(env.population.pd, drifted)
    env.reset(seed=1)
    assert np.array_equal(env.population.pd, pristine)
    stable = bg.CursorBCIEnv()
    stable.reset(seed=0)
    for _ in range(200):
        stable.step(np.zeros(2))
    assert np.array_equal(stable.population.pd, pristine)


def test_dense_reward_render_and_argument_checks():
    env = bg.CursorBCIEnv(reward="dense", render_mode="rgb_array")
    env.reset(seed=0)
    _, reward, *_ = env.step(np.zeros(2))
    assert reward == pytest.approx(-0.7 * 0.02)
    frame = env.render()
    assert frame.shape == (240, 240, 3) and frame.dtype == np.uint8
    assert len(np.unique(frame.reshape(-1, 3), axis=0)) == 3  # background, target, cursor
    assert bg.CursorBCIEnv().render() is None
    for bad in ({"task": "maze"}, {"reward": "big"}, {"scenario": "storm"},
                {"render_mode": "human"}):
        with pytest.raises(ValueError):
            bg.CursorBCIEnv(**bad)


def test_spikes_carry_the_intention():
    env = bg.CursorBCIEnv()
    obs, info = env.reset(seed=0)
    spikes, intents = [], []
    for _ in range(3000):
        spikes.append(obs["spikes"])
        intents.append(info["intent"])
        obs, _, _, _, info = env.step(steer(env, obs, info, gain=1.0))
    spikes, intents = np.array(spikes), np.array(intents)
    design = np.column_stack([intents, np.ones(len(intents))])
    coef, *_ = np.linalg.lstsq(design, spikes, rcond=None)
    slope = coef[:2].T / env.dt  # Hz per unit of intended velocity
    strong = env.population.depth > 4.0
    cos = np.sum(slope[strong] * env.population.pd[strong], axis=1) / np.linalg.norm(
        slope[strong], axis=1
    )
    assert np.median(cos) > 0.9  # regression recovers the preferred directions


def test_a_failed_outward_trial_is_not_followed_by_a_free_centre_target():
    env = bg.CursorBCIEnv(timeout_s=1.0)
    env.reset(seed=0)
    for _ in range(400):  # a decoder that never moves the cursor
        _, reward, _, _, info = env.step(np.zeros(2))
        assert reward == 0.0
    assert len(env.trials) == 8 and not any(t["success"] for t in env.trials)
    assert all(t["distance"] == pytest.approx(0.7) for t in env.trials)
