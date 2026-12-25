"""Dubstep and glitch hop. An arcade cabinet with a bass player trapped inside.

Everything moves in chunky blocks. The posts are mouths that open with the wobble, the
rails are an equaliser, and each snare swaps the colours over.
"""

import numpy as np

from cube_dance.listen import Listener
from cube_dance.program import Knob, Pad

API = 1
SWATCHES = {"hot": "#ff1a8c", "volt": "#00e5ff", "coin": "#ffe500", "night": "#3a0ca3"}
KNOBS = {
    "mouth": Knob(1.1, 0.4, 2),
    "bars": Knob(0.9, 0, 1.4),
    "chase": Knob(0.7, 0, 1),
    "blocks": Knob(11, 5, 19),
}
PADS = {"swap": Pad("fire", "hot"), "chomp": Pad("hold", "volt"), "coin": Pad("fire", "coin"),
        "glitch": Pad("hold", "night")}


def setup(cube):
    along = np.zeros(cube.n, np.float32)  # 0 to 1 along whichever edge a light is on
    edge = np.zeros(cube.n, np.int32)
    for i, path in enumerate(cube.paths):
        axis = int(np.argmax(np.ptp(cube.xyz[path], axis=0)))
        along[path], edge[path] = cube.xyz01[path, axis], i
    for i, idx in enumerate(cube.corner):
        edge[idx], along[idx] = 12 + i, cube.xyz01[idx, 1]
    rail = np.cumsum(np.bincount(edge[cube.rails], minlength=20) > 0) - 1
    return {"ear": Listener(gap=0.2), "along": along, "edge": edge, "rail": rail[edge],
            "side": np.where(cube.xyz[:, 0] < 0, 0, 1), "swapped": False, "held": 9.0, "coin": 0.0,
            "bite": 0.0, "bands": np.zeros((2, 8)), "tick": 0.0}


def render(f, rgb):
    s, k, c = f.state, f.knob, f.colour
    ear, cube = s["ear"].hear(f), f.cube
    s["held"] += f.dt
    # Hats set this off too, so a colour always stays for most of a bar
    if ear.snap and ear.drive > 0.3 and s["held"] > 0.9 or f.pad["swap"].pressed:
        s["swapped"], s["held"] = not s["swapped"], 0.0
    one, two = (c["volt"], c["hot"]) if s["swapped"] else (c["hot"], c["volt"])
    count = round(k["blocks"])
    block = np.minimum(np.floor(s["along"] * count), count - 1)
    inside = np.abs(s["along"] * count - block - 0.5) < 0.40  # a dark gap between blocks

    # The mouths: a jaw above and below, open as far as the bass pushes them
    if f.pad["chomp"].held:
        bite = 0.5 + 0.5 * np.sin(f.t * 22)
    else:
        # Quick to open and slow to shut, so the jaws chew rather than chatter
        wide = min(1.0, ear.rumble * k["mouth"])
        s["bite"] += (wide - s["bite"]) * (1 - np.exp(-f.dt / (0.04 if wide > s["bite"] else 0.35)))
        bite = s["bite"]
    centre = np.abs((block + 0.5) / count - 0.5) * 2
    reach = np.where(s["side"] == 0, *[bite * (0.85 + 0.15 * v) for v in
                                       (min(1, f.audio.bass_l * 1.4), min(1, f.audio.bass_r * 1.4))])
    lit = cube.posts & inside & (centre < reach)
    tip = lit & (centre > reach - 2.2 / count)
    rgb[lit] = one * (0.45 + 0.4 * s["bite"])
    rgb[tip] = c["coin"]

    # The equaliser: every rail block is one band, folded so left and right match
    if f.audio.buckets_l is not None and len(f.audio.buckets_l) >= 8:
        now = np.stack([f.audio.buckets_l[:8], f.audio.buckets_r[:8]])
    else:
        now = np.tile(np.linspace(f.audio.bass, f.audio.treble, 8), (2, 1))
    s["bands"] = np.maximum(now, s["bands"] * np.exp(-f.dt / 0.12))
    fold = np.abs(2 * (block + 0.5) / count - 1)
    band = np.minimum((fold * 8).astype(int), 7)
    level = s["bands"][s["side"], (band + s["rail"]) % 8]
    bars = cube.rails & inside
    hue = np.clip(level * 1.6 - 0.4, 0, 1)[:, None]
    bar = (c["night"] + (two - c["night"]) * hue) * (np.square(level) * k["bars"] * 1.1)[:, None]
    rgb[bars] = bar[bars]

    # Coins run round the rails, one block a tick, eight ticks a bar
    beat = 60 / f.audio.bpm if f.audio.bpm else 0.5
    s["tick"] += f.dt / beat * 2 * (1 + 3 * ear.lift**2) * (0 if f.freeze else -1 if f.reverse else 1)
    runner = np.mod(block + s["rail"] * 3 - np.floor(s["tick"]), count) < 1 + (f.size > 1)
    rgb[bars & runner] += c["coin"] * (k["chase"] * (0.15 + 0.85 * min(1, 2 * f.energy)) * (0.35 + 0.65 * max(ear.air, ear.lift)))

    # Corners: a two-colour badge that flips on the beat
    odd = (np.floor(s["along"][cube.corners] * 18) + ear.beats) % 2 == 0
    badge = np.where(odd[:, None], one, two)
    rgb[cube.corners] = badge * (0.06 + 0.75 * ear.thump * (0.4 + 0.6 * ear.drive) + 0.35 * ear.crack * ear.drive)

    # Quiet parts and builds: the cabinet's own glow, then the credits climb the posts
    rgb[cube.posts & inside] += c["night"] * ((1 - ear.drive) * (0.10 + 0.5 * ear.voice))
    if ear.lift > 0:
        rgb[cube.posts & inside & ((block + 1) / count <= ear.lift)] = c["coin"] * (0.25 + 0.6 * ear.lift)
    if f.pad["glitch"].held:
        shift = int(cube.rng.integers(30, 400))
        rgb[:] = np.where((block % 3 == 0)[:, None], np.roll(rgb, shift, axis=0), rgb[:, [2, 0, 1]])
    if f.pad["coin"].pressed or ear.drop:
        s["coin"] = 1.0
    s["coin"] *= np.exp(-f.dt / 0.5)
    if s["coin"] > 0.02:  # one bright row falls from top to bottom
        row = np.abs(cube.xyz01[:, 1] - s["coin"]) < 0.10
        rgb[row] += c["coin"] * min(1.0, 1.5 * s["coin"] + 0.2)
    f.light("swap", one, 0.3 + 0.7 * ear.crack)
    f.light("coin", c["coin"], 0.2 + 0.8 * s["coin"])
