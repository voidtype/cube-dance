"""Scrumpy with bits in. Lumpy chunks of apple, cream flesh inside a russet skin, tumble about in a cloudy pint the size of the cube, and
you see each one only where it bumps into the glass, which is the frame. Every fat note punches the next chunk, which
flares gold and flies. The pint is tipped left and right on the beat, so they all roll to the low side together, and
its hard bright lid tips the other way. The breakdown is a slow pour: cloud climbs the frame while the bits settle on the bottom.
The drop stirs it into a whirlpool. The cider hangs on the frame in two curved arms, dug out in the middle, the chunks are
dragged round after them, and pips are flung to the edges and race round the outside. Then one enormous apple rolls round
the cube. In the second drop the glass has gone over, and the whirlpool turns on its side the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Clumpy Cider (Original Mix)", "artist": "Opiuo", "bpm": 110, "seconds": 374}
SWATCHES = {"apricot": "#ff8a24", "russet": "#d81e08", "flesh": "#ffdf8c", "gold": "#ffc400", "leaf": "#9ee000"}
TAU = 2 * np.pi
BITS = 9


def setup(cube):
    rng, xyz = cube.rng, np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    cloud = (np.sin(3.1 * x + 1.7 * z) * np.sin(2.7 * y + 1.1) + 0.6 * np.sin(5.3 * z - 3.9 * y) + 0.5 * np.sin(6.1 * x + 4.3 * y))
    lump = 0.055 * (np.sin(9 * x + 1) + np.sin(8 * y + 2) + np.sin(10 * z)).astype(np.float32)
    up_a, up_r = np.arctan2(z, x) / TAU % 1, np.hypot(x, z)
    side_a, side_r = np.arctan2(y, z) / TAU % 1, np.hypot(y, z)
    return {"hero": Hero("bass", 45, 280), "score": Score(), "xyz": xyz, "cloud": cloud.astype(np.float32), "lump": lump,
            "grain": rng.random(cube.n).astype(np.float32),
            "whirl": ((up_a.astype(np.float32), up_r, y), (side_a.astype(np.float32), side_r, x)),
            "tier": np.linspace(-1.1, 1.1, BITS)[[4, 0, 7, 2, 5, 8, 1, 6, 3]],
            "at": rng.uniform(-1.1, 1.1, (BITS, 3)), "go": np.zeros((BITS, 3)), "r": np.linspace(0.52, 0.30, BITS),
            "flare": np.zeros(BITS), "next": 0, "tilt": 0.0, "tilt_v": 0.0, "side": 1.0, "spin": 0.0, "fill": 0.0,
            "pips": rng.random(8), "pace": rng.uniform(0.75, 1.3, 8), "pip_h": np.array([1, -1, 1, -1, 1, 0.1, -0.2, 0.3]), "roll": 0.0}


def render(f, rgb):
    s, c, h, rng = f.state, f.colour, f.state["hero"], f.cube.rng
    o = s["score"].follow(f, h)
    ear, beats, xyz = o.ear, min(f.dt / o.span, 0.25), s["xyz"]
    if f.discontinuity:
        s["go"][:] = 0
        s.update(flare=np.zeros(BITS), tilt=0.0, tilt_v=0.0)
    alive, storm = min(1.0, 3 * f.energy), o.storm
    calm = 1 - o.drive if storm < 0.5 else 0.0
    toppled = o.drops > 0 and o.drops % 2 == 0
    scene = o.scene % 4 if storm > 0.45 else -1
    stirred, giant = scene in (0, 3), scene == 2
    way = -1 if toppled else 1

    # --- tip the pint ----------------------------------------------------------------------------------
    if ear.beat and (o.drive > 0.5 or storm > 0.5):
        s["side"] = -s["side"]
    lean = s["side"] * (0.42 + 0.16 * storm) * (1 - calm) * (not stirred)
    s["tilt_v"] += beats * ((lean - s["tilt"]) * 26 - s["tilt_v"] * 6)
    s["tilt"] += beats * s["tilt_v"]
    if o.drop:
        s["spin"] = 0.0
    s["spin"] = (s["spin"] + way * beats * (0.20 + 0.16 * ear.rumble)) % 1
    s["fill"] += beats * (((1.0 if calm > 0.5 else 0.0) - s["fill"]) / (22 if calm > 0.5 else 3))

    # --- the bits: heavy, slow, and always falling to the low side ----------------------------------------
    s["flare"] *= np.exp(-beats / 0.5)
    shown = BITS if storm > 0.4 else int(np.clip(2 + o.opened // 14, 2, 7))
    if h.note:
        k = s["next"] = (s["next"] + 1) % shown
        s["flare"][k] = 1.0
        s["go"][k] += rng.uniform(-1.4, 1.4, 3) + np.array([0, 2.6, 0]) * (1 - 0.5 * calm)
    at, go = s["at"], s["go"]
    pull = np.array([np.sin(1.9 * s["tilt"]) * 9.0, -1.3 + 2.6 * np.abs(s["tilt"]), np.sin(1.3 * s["tilt"]) * 4.0]) * (1 - 0.65 * calm)
    go += beats * pull
    if stirred:
        i, j = (1, 2) if toppled else (0, 2)
        out = np.maximum(np.hypot(at[:, i], at[:, j]), 0.3)
        round_ = np.zeros_like(at)
        round_[:, i], round_[:, j] = -at[:, j] / out, at[:, i] / out
        out_ = np.zeros_like(at)
        out_[:, i], out_[:, j] = at[:, i] / out, at[:, j] / out
        axis = 0 if toppled else 1  # each bit rides at its own depth in the whirl
        go -= beats * pull
        go[:, axis] += beats * (s["tier"] - at[:, axis]) * 6
        go += beats * (round_ * 5.0 * way + out_ * 4.0)
    go *= np.exp(-beats * 1.5)
    at += beats * go
    wall = np.abs(at) > 1.12
    go[wall] *= -0.35
    np.clip(at, -1.12, 1.12, out=at)

    # --- the cider: cloud, and a hard lid ---------------------------------------------------------------------
    y = xyz[:, 1]
    murk = 0.55 + 0.25 * s["cloud"]
    if stirred:
        around, far, height = s["whirl"][1 if toppled else 0]
        arm = (2 * (around - s["spin"]) + way * 0.42 * height + 0.25 * far) % 1
        width = 0.34 + 0.10 * ear.thump
        dug = height * (1 if not toppled else np.sign(xyz[:, 1])) < 0.75 * far - 0.30  # hollow in the middle
        wet = (arm < width) & dug
        tail = 1 - arm / width
        rgb += np.multiply.outer(wet * (0.18 + 0.75 * tail * tail) * murk * storm * 1.8, c["apricot"])
        lip = (arm < 0.055) & dug
        rgb += np.multiply.outer(lip * 0.9 * storm, c["flesh"])
    else:
        level = (-0.95 + 1.85 * s["fill"] if calm > 0.3 else -0.55 + 0.25 * np.clip(o.opened / 64, 0, 1)) + 0.25 * storm
        over = y - (level - (0.62 * xyz[:, 0] + 0.25 * xyz[:, 2]) * np.tan(np.clip(s["tilt"], -0.8, 0.8)) + 0.05 * s["cloud"] * calm)
        # not solid: the cloud is full of holes, and thins towards the bottom
        holes = s["cloud"] + 0.7 * np.sin(TAU * s["spin"]) > 0.35
        rgb += np.multiply.outer((over < 0) * holes * np.exp(over * 1.3) * (0.13 + 0.22 * calm + 0.30 * storm) * alive, c["apricot"])
        rgb += np.multiply.outer((np.abs(over) < 0.055 + 0.05 * storm) * alive * (0.75 + 0.25 * storm), c["apricot"])
        fizz = (over > 0.05) & (over < 0.13) & (s["grain"] > 0.5)
        rgb += np.multiply.outer(fizz * alive * (0.3 + 0.5 * ear.air), c["flesh"])

    # --- pips, flung to the outside ------------------------------------------------------------------------
    if storm > 0.4 and scene != 1:
        s["pips"] = (s["pips"] + way * beats * 0.30 * s["pace"] * (1 + 0.8 * ear.thump)) % 1
        around, far, height = s["whirl"][1 if toppled else 0]
        fly = np.clip(o.since / 2, 0, 1)
        spots = np.zeros(len(y), bool)
        for a, tall in zip(s["pips"].astype(np.float32), s["pip_h"]):
            spots |= (np.abs((around - a + 0.5) % 1 - 0.5) < 0.014) & (np.abs(height - 1.2 * tall * fly ** 0.5) < 0.2)
        rgb[spots] = c["leaf"] * storm
    rgb *= o.light

    # --- the apple ------------------------------------------------------------------------------------------------
    glow = alive * o.hero_light
    if giant:
        s["roll"] += way * beats * (0.10 + 0.10 * h.level)
        a = TAU * s["roll"]
        bits = [(1.25 * np.cos(a), -0.55 + 0.75 * np.sin(a / 2), 1.25 * np.sin(a), 0.92 + 0.12 * s["flare"].max(), s["flare"].max())]
    else:
        bits = [(*at[k], s["r"][k] + 0.14 * s["flare"][k] + 0.14 * (scene == 1), s["flare"][k]) for k in range(shown)]
    for bx, by, bz, r, flare in bits:
        gap = np.sqrt(np.square(xyz[:, 0] - np.float32(bx)) + np.square(y - np.float32(by)) + np.square(xyz[:, 2] - np.float32(bz)))
        d = gap + s["lump"] * (2.2 if giant else 1.0) - r
        near = np.flatnonzero(d < 0)
        skin = (d[near] > -0.10)[:, None]
        meat = (c["flesh"] * (0.62 + 0.25 * h.level) * (1 - flare) + c["gold"] * 1.1 * flare) * glow
        rgb[near] = np.where(skin, c["russet"] * glow * (0.95 + 0.3 * flare), meat)
        if giant:  # a core with pips in it
            core = near[d[near] < -0.62]
            rgb[core] = c["leaf"] * glow
