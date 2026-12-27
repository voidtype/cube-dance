"""The dead letter office at three in the morning.

The frame is a wall of black pigeonholes with a hairline of steel between them, and pale letters in
some. A caged bulb hangs from the top rail and swings: what it shines on is warm and still, and the
letters stir only where it isn't looking. When the drums play, each kick shoots half the letters out
of their slots and the snare stamps them red.

The drop throws every slot wide open and the letters come out flat and fast, bone white with one
blood-red corner, in ranks that slide past each other. The bass drives them along. Every eight bars
they're sorted another way: sideways, down the chutes, tilted as big red ones marked return to sender,
and back into the slots. The second drop starts on the chutes and the third on the red ones.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Deadhouse - Insideinfo & Mefjus Remix", "artist": "Black Sun Empire/Jade/InsideInfo & Mefjus",
        "bpm": 174, "seconds": 341}
SWATCHES = {"bone": "#fff1d6", "blood": "#e00010", "steel": "#33465c", "bulb": "#ffb545", "cold": "#8fa3b8"}
SLOT = 0.4734  # metres, six to an edge


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    cell = np.clip(((xyz + 3 * SLOT) / SLOT).astype(int), 0, 5)
    along = xyz[np.arange(cube.n), np.abs(xyz).argmin(axis=1)]
    part = np.abs(((along + 3 * SLOT) / SLOT) % 1.0 - 0.5).astype(np.float32)  # 0 mid slot, 0.5 at its walls
    _, slot = np.unique(cell @ np.array([36, 6, 1]), return_inverse=True)
    slot = slot.ravel()
    count = slot.max() + 1
    size = np.bincount(slot, minlength=count)
    mid = np.stack([np.bincount(slot, xyz[:, k], count) / size for k in range(3)], 1)
    odd = np.bincount(slot, cell.sum(axis=1) % 2, count) / size > 0.5
    x, y, z = xyz.T
    red = (y > mid[slot, 1]) & (x > mid[slot, 0])
    return {"hero": Hero("bass"), "score": Score(), "slot": slot, "part": part, "mid": mid, "odd": odd,
            "wall": np.clip((part - 0.45) * 30, 0, 1), "red": red.astype(np.float32),
            "x": x, "y": y, "lean": x + 0.5 * z, "front": (0.55 + 0.45 * (z > -0.9)).astype(np.float32),
            "face": np.clip((z + 0.6) * 2, 0.08, 1).astype(np.float32),
            "hang": np.arctan2(x, 1.75 - y).astype(np.float32),
            "full": (cube.rng.random(count) < 0.5).astype(np.float32), "glow": np.zeros(count, np.float32),
            "swing": 0.0, "slide": 0.0, "side": 0, "loud": 0.0, "stamp": 0.0, "shot": 0.0}


def ranks(st, turn, wide, tall, slide, open_, stamp):
    """Letters in rows that slide past each other. Gives the paper and its red corner."""
    c, s = np.cos(turn), np.sin(turn)
    u, v = (c * st["lean"] + s * st["y"]) / wide, (c * st["y"] - s * st["lean"]) / tall + 0.5
    row = np.floor(v)
    way = np.where(row % 2 > 0, 1.0, -1.0).astype(np.float32)
    u = (u * way - slide + 0.37 * row) % 1.0
    v = v - row
    half = 0.29 + 0.21 * open_
    paper = np.clip((half - np.abs(u - 0.5)) * 25, 0, 1) * np.clip((half + 0.05 - np.abs(v - 0.5)) * 14, 0, 1)
    red = paper * ((u > 0.62 - 0.4 * stamp) & (v > 0.5 - 0.5 * stamp))
    return paper, red


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(loud=0.0, stamp=0.0, shot=0.0)
        st["glow"][:] = 0
    beating = s.drive > 0.5
    st["loud"] += (beating - st["loud"]) * (1 - np.exp(-beats / (0.8 if beating else 3.0)))
    if s.drop:
        st["loud"] = 1.0
    st["swing"] += beats / 8
    st["stamp"] = 1.0 if ear.snap and s.drive > 0.4 else st["stamp"] * np.exp(-beats / 0.45)
    st["shot"] = 1.0 if ear.kick else st["shot"] * np.exp(-beats / 0.55)
    st["slide"] += beats * (0.16 + 0.34 * h.level + 0.55 * st["shot"])
    if ear.kick:
        st["side"] ^= 1
    build = float(np.clip(s.togo / 8, 0, 1))  # the office shuts up before a drop
    burst = float(np.exp(-s.since / 1.6)) if s.since < 12 else 0.0
    loud, slot, rng = st["loud"], st["slot"], f.cube.rng
    scene = (0, 1, 3, 2)[(s.scene + max(0, s.drops - 1)) % 4] if s.drops else 2
    sorting = scene == 2 or loud < 0.5 and s.storm < 0.5

    # --- the bulb, and letters that stir where it isn't looking
    angle = 0.62 * np.sin(2 * np.pi * st["swing"])
    beam = np.clip((0.24 - np.abs(st["hang"] - angle)) * 14, 0, 1)
    if ear.beat or ear.snap or h.note:
        seen = np.abs(np.arctan2(st["mid"][:, 0], 1.75 - st["mid"][:, 1]) - angle) < 0.3
        have = np.flatnonzero((st["full"] > 0) & ~seen)
        none = np.flatnonzero((st["full"] == 0) & ~seen)
        k = min(len(have), len(none), 2 + int(6 * loud))
        if k:
            st["full"][rng.choice(have, k, replace=False)] = 0
            new = rng.choice(none, k, replace=False)
            st["full"][new] = 1
            st["glow"][new] = 1.0

    if sorting:
        st["glow"] *= np.exp(-beats / 1.2)
        letter = st["full"] * (0.24 + 0.5 * st["glow"])
        mine = st["odd"] == bool(st["side"])
        # On a kick every other slot shoots out, on a snare the rest are stamped
        letter = np.maximum(letter, mine * loud * st["shot"])
        reach = 0.27 + 0.12 * loud * st["shot"] * mine
        paper = np.clip((reach[slot] - st["part"]) * 25, 0, 1)
        power = letter[slot] * paper * (st["front"] if s.drops else st["face"]) * (0.3 + 0.7 * build)
        warm = beam * (1 - 0.8 * loud)
        stamped = np.clip(st["red"] * loud * bool(s.drops) + st["stamp"] * loud * ~mine[slot], 0, 1)
        rgb += (c["cold"] * (1 - loud) + c["bone"] * loud) * (power * (1 - stamped))[:, None]
        rgb += c["blood"] * (np.maximum(power, 0.85 * st["stamp"] * loud * paper * ~mine[slot] * build) * stamped)[:, None]
        rgb += c["bone"] * (warm * st["full"][slot] * paper * 0.75)[:, None]
        rgb += c["bulb"] * (warm * (0.22 + 0.10 * h.level))[:, None]
        rgb += c["steel"] * (st["wall"] * 0.45 * st["front"])[:, None]
    else:
        turn, wide, tall = ((0.0, 1.15, 0.70), (np.pi / 2, 1.15, 0.72), (0, 1, 1), (0.5, 1.7, 0.95))[scene]
        open_ = burst - 0.55 * (1 - build)
        paper, red = ranks(st, turn, wide, tall, st["slide"], open_, 0.9 * st["stamp"])
        power = st["front"] * (0.68 + 0.25 * st["shot"] + 0.20 * h.level + 0.3 * burst) * (0.25 + 0.75 * build)
        first, second = (c["blood"], c["bone"]) if scene == 3 else (c["bone"], c["blood"])
        rgb += first * ((paper - red) * power)[:, None]
        rgb += second * (red * power * 1.2)[:, None]
        rgb += c["steel"] * (st["wall"] * (1 - paper) * 0.45)[:, None]
    rgb *= s.light * min(1.0, 0.45 + 2 * f.energy)
