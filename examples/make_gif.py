"""Render the README animation: a fixed decoder and a self-recalibrating one, side by side,
after four minutes of unit loss, facing the same sequence of targets.

Run:  python examples/make_gif.py     (needs pillow)
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import bcigym as bg

START_S, LENGTH_S = 240.0, 12.0
calib_env = bg.CursorBCIEnv(subject=0)
calibration = bg.calibration_block(calib_env, seed=1001)
decoders = {
    "fixed decoder": bg.RidgeDecoder().fit(calibration),
    "self-recalibrating": bg.RetrospectiveRecalibration(bg.RidgeDecoder()).fit(calibration),
}
clips, counts, alive = {}, {}, 0
for name, decoder in decoders.items():
    env = bg.CursorBCIEnv(subject=0, scenario="unit_loss", render_mode="rgb_array")
    block = bg.run(env, decoder, duration_s=START_S + LENGTH_S, seed=4, frames=True,
                   frames_after_s=START_S)
    clips[name] = block.frames[::2]  # 25 frames per second
    ends = np.array([t["end_s"] for t in block.trials if t["success"] and t["end_s"] > START_S])
    counts[name] = [int(np.sum(ends <= START_S + 0.04 * k)) for k in range(len(clips[name]))]
    alive = int(env.population.alive.sum())
    got = sum(t["success"] for t in block.trials if t["end_s"] > START_S)
    print(f"{name}: {got} targets in the last {LENGTH_S:g} s, {alive} of 96 units left")

frames = []
for k in range(min(len(c) for c in clips.values())):
    canvas = Image.new("RGB", (2 * 240 + 30, 240 + 34), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (name, clip) in enumerate(clips.items()):
        x = 10 + i * 250
        canvas.paste(Image.fromarray(clip[k]), (x, 28))
        draw.rectangle([x, 28, x + 239, 267], outline=(180, 180, 180))
        draw.text((x + 2, 8), f"{name}: {counts[name][k]} targets", fill=(30, 30, 30))
    frames.append(canvas.quantize(colors=16))

out = Path(__file__).resolve().parents[1] / "docs" / "img" / "drift.gif"
out.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=True)
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB, {len(frames)} frames; "
      f"{alive} of 96 units still alive)")
assert np.asarray(frames[0]).size > 0
