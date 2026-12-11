# bcigym

**A closed-loop brain-computer interface simulator for Gymnasium. The decoder is the agent; a simulated user closes the loop.**

Neural decoders are developed on recorded data and judged by how well they reconstruct it. Then they are put in front of a person, who sees the cursor, corrects for the decoder's errors, and produces neural activity no recording contained. Offline accuracy does not predict that. And the recording array keeps changing under the decoder: baselines wander, units drop out, tuning shifts.

`bcigym` simulates the whole loop, fast enough to run thousands of sessions on a laptop:

```
decoder (your agent) ── cursor velocity ──▶ cursor ── seen, 120 ms later ──▶ simulated user
        ▲                                                                        │
        └──────────── spike counts of 96 units ◀── intended velocity ◀───────────┘
```

![A fixed decoder and a self-recalibrating one after four minutes of unit loss](https://raw.githubusercontent.com/cabibbz/bcigym/main/docs/img/drift.gif)

*The same subject, the same targets, four minutes after units started dropping out (66 of 96 left). Left: a decoder calibrated once. Right: the same decoder retraining itself on the user's completed selections.*

```bash
git clone https://github.com/cabibbz/bcigym && cd bcigym
pip install .
bcigym demo
```

## Thirty seconds

```python
import bcigym as bg

env = bg.CursorBCIEnv(subject=0)                       # 96 units, centre-out task
decoder = bg.RidgeDecoder().fit(bg.calibration_block(env, seed=1))
session = bg.run(env, decoder, duration_s=120, seed=2)
print(bg.summarize(session.trials, session.duration_s))
# {'success_rate': 1.0, 'targets_per_min': 36.0, 'movement_time_s': 1.19, 'bitrate_bps': 1.17, ...}
```

Or as a plain Gymnasium environment, for a learning agent:

```python
import gymnasium as gym, bcigym

env = gym.make("bcigym/CenterOutDrift-v0")
obs, info = env.reset(seed=0)            # obs = {"spikes": (96,), "cursor": (2,)}
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## The benchmark

`bcigym benchmark` (add `--metric targets_per_min success_rate bitrate_bps` for all three scores) calibrates each reference decoder on a stable block, uses it for five minutes while the population drifts, and scores minutes 4 and 5. Every decoder meets the same targets and the same drift. Targets per minute, mean of four simulated subjects:

| decoder | stable | baseline drift | tuning drift | unit loss | turnover | combined |
|---|---:|---:|---:|---:|---:|---:|
| population vector | 23.9 | 10.5 | 17.2 | 9.2 | 5.8 | 9.0 |
| Kalman | 21.2 | 18.9 | 20.2 | 15.1 | 18.9 | 11.9 |
| ReFIT Kalman | 30.1 | 25.2 | 21.5 | 10.4 | 20.1 | 13.8 |
| linear | 36.0 | 26.9 | 26.4 | 14.2 | 21.8 | 13.6 |
| linear + baseline tracking | 36.5 | 26.0 | 25.1 | 15.4 | 21.4 | 13.1 |
| linear + self-recalibration | 34.5 | **33.0** | **33.2** | **31.1** | **32.4** | **32.1** |
| oracle (reads the intention) | 38.4 | 38.5 | 38.6 | 38.5 | 38.5 | 38.6 |

The drift is time-lapse: changes that take days or weeks with an implant are compressed into minutes (`bcigym.SCENARIOS` has the rates). What the table says, in this simulator:

- **Fixed decoders lose up to three quarters of their performance** within five minutes of drift. The best of them when stable, the linear decoder, loses 25 to 62 %. The open-loop Kalman filter is the least affected by baseline and tuning drift, and the slowest to begin with.
- **Retraining on the user's own completed selections recovers almost all of it**, in every scenario, for a cost of 4 % when nothing drifts. The decoder is never told a target: it assumes the user wanted to go where the cursor came to rest (retrospective target inference, Jarosiewicz et al. 2015). On the random-target task it recovers most of the loss, not all (unit loss: 16.5 fixed, 24.8 self-recalibrating, 28.0 when stable).
- **Tracking baseline rates alone does not help here**, not even against baseline drift. This was not expected. A unit test shows that the tracker does cancel the offset it is built for, so the loss under drift is more than an offset; why is an open question.
- **Closed-loop refitting (ReFIT) improves the Kalman filter by about 40 %**, the direction Gilja et al. (2012) reported, **but a linear decoder with 100 ms of smoothing beats both**. Most of the gain comes from the state model: a Kalman filter trained on the smooth calibration movement smooths too much. This agrees with the view that gain and smoothing decide closed-loop performance (Willett et al. 2017).

To enter a decoder, write `fit_arrays`, `reset` and `step` (30 lines in `examples/02_your_own_decoder.py`) and pass it to `bcigym.benchmark.leaderboard`.

## What the simulator reproduces

Each of these is a test in `tests/test_science.py` or `tests/test_decoders.py`, so it stays true. The numbers are from `python benchmarks/phenomena.py` (output in `benchmarks/phenomena.txt`).

| Known result | In the simulator |
|---|---|
| Movement time follows Fitts' law | linear in the index of difficulty over 12 conditions: r² = 0.93 (ReFIT Kalman, 0.95 s per bit) and 0.84 (linear, 1.17 s per bit) |
| Offline accuracy does not rank decoders online (Cunningham et al. 2011) | smoothing over 200 ms instead of 100 ms fits recorded data as well or better (R² 0.79 against 0.78) and gets 12 % fewer targets online; 400 ms and 50 ms fit about equally (0.61 and 0.66) and differ online by 40 % (19.8 against 32.2 targets per minute) |
| Closed-loop refitting improves the Kalman filter (Gilja et al. 2012) | in 8 of 8 subjects, by 44 % on average |
| The user corrects decoder errors | a decoder rotated by 30° keeps more than 60 % of its performance; rotated by 120° it is unusable |
| More units, better control | bit rate rises at every step from 8 to 256 units (0.45 to 1.30 bits/s, linear decoder) |
| Feedback delay and intention noise cost performance | both tested |

## What it does not do

A simulator earns trust by saying where it stops.

- **The user is a fixed policy.** They aim from where they saw the cursor to the target, slow down near it, and never learn, tire, give up or change strategy. Real users adapt to the decoder; co-adaptation is not modelled.
- **The neurons are cosine-tuned Poisson units** with a shared gain fluctuation. No neural dynamics, no tuning to position, no change of tuning between watching and doing (the `engagement` parameter of `SimulatedUser` is the one knob for that, and it is off by default).
- **The numbers are not predictions for any real system.** Bit rates here are of the order reported for intracortical cursor control, because the parameters were chosen in that range, not because anything was fitted to data.
- **Rankings can depend on these choices.** The benchmark tells you how a decoder behaves under stated assumptions, cheaply and reproducibly. It does not replace a closed-loop experiment; it helps decide which experiment is worth running.
- One paradigm so far: two-dimensional cursor control from spike counts. No EEG, no speech, no click decoding.

## Pieces

| | |
|---|---|
| `CursorBCIEnv` | the environment: centre-out or random targets, dwell to select, timeouts, sparse or dense reward |
| `NeuralPopulation`, `Drift`, `SCENARIOS` | the encoding model and the ways it changes |
| `SimulatedUser` | visual delay, intention lag and noise, optional delay compensation |
| `Autopilot`, `calibration_block`, `calibrate`, `refit` | open-loop calibration and closed-loop refitting |
| `PopulationVector`, `RidgeDecoder`, `KalmanDecoder`, `Oracle` | reference decoders, NumPy only |
| `BaselineTracker`, `RetrospectiveRecalibration` | wrappers that adapt during use |
| `run`, `Session`, `summarize` | run a block, keep everything, score it |
| `bcigym.benchmark` | the leaderboard |

Three registered environments: `bcigym/CenterOut-v0`, `bcigym/RandomTarget-v0`, `bcigym/CenterOutDrift-v0`. All pass Gymnasium's environment checker. About 10,000 steps (200 simulated seconds) per second on one core.

An honest decoder gets the spike counts, the cursor position and task events (`bcigym.EVENT_KEYS`: a target was selected, where the cursor was). The target and the user's intention are in `info` for analysis and for supervised calibration blocks; `run` does not pass them to a decoder unless it declares itself `privileged`.

## Tests

```bash
pip install -e ".[dev]"
pytest        # 45 tests, about a minute
```

## References

- Georgopoulos, Schwartz, Kettner (1986). Neuronal population coding of movement direction. *Science* 233.
- Wu, Gao, Bienenstock, Donoghue, Black (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Computation* 18.
- Cunningham, Nuyujukian, Gilja, Chestek, Ryu, Shenoy (2011). A closed-loop human simulator for investigating the role of feedback control in brain-machine interfaces. *J. Neurophysiology* 105.
- Gilja, Nuyujukian, Chestek, et al. (2012). A high-performance neural prosthesis enabled by control algorithm design. *Nature Neuroscience* 15.
- Jarosiewicz, Sarma, Bacher, et al. (2015). Virtual typing by people with tetraplegia using a self-calibrating intracortical brain-computer interface. *Science Translational Medicine* 7.
- Willett, Pandarinath, Jarosiewicz, et al. (2017). Feedback control policies employed by people using intracortical brain-computer interfaces. *J. Neural Engineering* 14.

MIT licensed. To cite the software, see `CITATION.cff`.
