"""Holes punched in a curse. A thin sickly-white grid draws itself along the outside of the frame, and jet
black dots land on it in hard patterns, eating wider with every growl. The drop flips the print: the grid is
gone and only the dots are lit, acid lime balls on nothing, jumping from pattern to pattern with the break.
Then they open into rings and swing round as one, then the cube is torn in half, negative on one side and
positive on the other. The second drop is a cursed print: a violet ghost sits where the last dots were.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Negative Dots", "artist": "Disprove", "bpm": 172.0, "seconds": 246}
SWATCHES = {"sick": "#dfe8c0", "lime": "#a8ff00", "curse": "#7a00ff"}
KNOBS = {"dots": Knob(1.0, 0.5, 1.6), "grid": Knob(1.0, 0, 1.5)}
PADS = {"flip": Pad("hold", "lime"), "stamp": Pad("fire", "sick")}
E, N = 1.17, 8  # the middle of an edge's truss, and how many dots there are


def patterns():
    """Hard, symmetric prints of up to eight dots. Each row is x, y, z and how big."""
    s = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    odd = [q for q in s if q[0] * q[1] * q[2] > 0]
    even = [q for q in s if q[0] * q[1] * q[2] < 0]
    ring = ((-1, -1), (-1, 1), (1, 1), (1, -1))
    books = [
        [(*q, 1.25) for q in odd],                                              # every other corner
        [(a, 0, b, 1.15) for a, b in ring],                                     # the waist of each post
        [(*q, 1.25) for q in even],
        [(0, b, a, 1.0) for a, b in ring] + [(a, b, 0, 0.7) for a, b in ring],  # the middle of each rail
        [(a, d, b, 0.75) for a, b in ring for d in (-0.45, 0.45)],              # colons on the posts
        [(a * d, b, b, 0.75) for b in (-1, 1) for a in (-1, 1) for d in (0.33, 1)],
        [(1, 0, 1, 1.7), (-1, 0, -1, 1.7), (1, 1, -1, 1.0), (-1, -1, 1, 1.0)],  # two big ones on opposite posts, two small
        [(b, b, a * d, 0.75) for b in (-1, 1) for a in (-1, 1) for d in (0.33, 1)],
    ]
    out = np.zeros((len(books), N, 4), np.float32)
    for i, book in enumerate(books):
        out[i, :len(book)] = book
    out[..., :3] *= E
    return out


def setup(cube):
    p = cube.xyz.astype(np.float32)
    size = np.sort(np.abs(p), axis=1)
    line = size[:, 1] > 1.25                         # only the strips on the very outside
    along = np.take_along_axis(p, np.abs(p).argmin(axis=1)[:, None], 1)[:, 0]
    tick = np.abs((along / 0.325 + 0.5) % 1.0 - 0.5) < 0.09
    at = Place(cube)
    return {"hero": Hero("bass", 55, 330), "score": Score(), "p": p, "pp": np.square(p).sum(axis=1),
            "grid": np.where(line, 0.55 + 0.45 * tick, 0.15).astype(np.float32), "draw": ((at.edge + (along + 1.35) / 2.7) / 12).astype(np.float32),
            "books": patterns(), "now": 0, "last": 2, "age": 9.0, "left": 0.0, "turn": 0.0, "drawn": 0.0,
            "grow": 0.0, "ghost": 0.0}


def far(st, dots):
    """Metres from every light to the skin of the nearest dot, and which are switched off."""
    c, r = dots[:, :3], dots[:, 3]
    d = st["pp"][:, None] - 2 * (st["p"] @ c.T)
    d += np.square(c).sum(axis=1)
    np.maximum(d, 0, out=d)
    np.sqrt(d, out=d)
    d -= np.where(r > 0, r, -9.0)
    return d.min(axis=1)


def spun(dots, a):
    """Every dot rides round the square, the top ones one way and the bottom ones the other."""
    out = dots.copy()
    out[:, 1] = np.where(np.abs(dots[:, 1]) > 1, np.sign(dots[:, 1]), np.tile([1, -1], N // 2)) * E
    a = np.arctan2(dots[:, 2], dots[:, 0]) + a * np.sign(out[:, 1])
    way = np.stack((np.cos(a), np.sin(a)), 1)
    out[:, [0, 2]] = way * (E / np.abs(way).max(axis=1))[:, None]
    return out


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(age=9.0, left=0.0, ghost=0.0)
    alive = min(1.0, 3 * f.energy)
    flip = max(1.0 if s.drops and s.storm > 0.35 else 0.0, float(f.pad["flip"].held))
    scene = (s.scene + (s.drops > 1)) % 4 if flip else 0

    # --- when the next print lands: on the drums, on the growl if they're gone
    st["age"] += step
    st["left"] -= step
    hit = f.pad["stamp"].pressed or s.drop or st["left"] < 0 and (
        ear.kick or ear.snap or s.calm > 2 and h.note or s.drive < 0.3 and ear.beat and ear.beats % 4 == 0)
    if hit:
        st["left"] = 1.4 if flip or s.drive > 0.5 else 2.6
        many = 8 if flip else min(8, 2 + s.opened // 16)
        st["last"], st["now"] = st["now"], (st["now"] + 1 + int(f.cube.rng.integers(max(1, many - 1)))) % many
        if s.drop:
            st["now"] = 3 if s.drops % 2 else 1
        st["age"], st["ghost"] = 0.0, 1.0
    st["ghost"] *= np.exp(-step / 0.9)
    st["grow"] += (h.level * h.on - st["grow"]) * (1 - np.exp(-step / (0.12 if h.on else 0.4)))
    stamp = np.exp(-st["age"] / 0.4)
    size = 0.40 * k["dots"] * f.size
    # Black dots eat outwards. Lit ones slam down fat and hold.
    size *= (0.45 + 1.15 * st["grow"] + 0.25 * stamp) if not flip else (1.02 + 0.45 * st["grow"] + 0.45 * stamp + 0.5 * np.exp(-s.since / 4))
    dots = st["books"][st["now"]].copy()
    dots[:, 3] *= size * min(1.0, st["age"] / 0.06 + 0.4)
    st["turn"] += step * (0.30 + 0.45 * st["grow"]) * (-1 if f.reverse else 1) * (scene in (1, 3))
    if scene == 1 or scene == 3:
        dots = spun(dots, st["turn"] * np.pi / 2)
    d = far(st, dots)
    disc = np.clip(0.5 - d / 0.03, 0, 1)

    # --- the grid and the holes in it
    st["drawn"] = min(1.0, st["drawn"] + step / 24) if alive > 0.2 else st["drawn"]
    side = np.ones(len(d), np.float32) if not flip else np.zeros(len(d), np.float32)
    if scene == 2 and flip:  # torn down the middle, and the tear turns
        a = 0.25 * np.pi * (ear.beats // 8) + 0.4
        cut = st["p"][:, 0] * np.cos(a) + st["p"][:, 2] * np.sin(a) + 0.25 * st["p"][:, 1]
        side = (cut < 0).astype(np.float32)
    if side.any():
        lines = st["grid"] * (st["draw"] < st["drawn"] + 0.01) * side * (1 - disc) * k["grid"] * alive
        rgb += c["sick"] * (lines * (0.34 + 0.16 * stamp))[:, None]
        # a bitten edge, so you see the hole and not just a gap
        bite = (np.abs(d - 0.045) < 0.035) * side * alive
        rgb += c["sick"] * (bite * (0.35 + 0.65 * max(stamp, st["grow"])))[:, None]
        rgb *= s.light if not flip else 1.0
    # --- the lit dots
    if flip:
        lit = disc * (1 - side)
        if scene in (1, 3):  # opened into rings by the growl
            hole = 0.35 * size * (0.5 + st["grow"])
            lit = lit * np.where(d < -0.14 - 0.4 * hole, 0.05, 1.0)
        glow = 0.6 + 0.4 * max(stamp, st["grow"])
        if s.drops > 1:
            old = st["books"][st["last"]].copy()
            old[:, 3] *= 0.30 * k["dots"] * (1.5 - 0.5 * st["ghost"])
            ghost = (far(st, old) < 0) * (1 - disc) * (1 - side)
            rgb += c["curse"] * (ghost * st["ghost"] * 0.9)[:, None]
        rgb += c["lime"] * (lit * glow * 1.3 * max(alive, 0.2))[:, None]
        rgb += c["sick"] * (lit * stamp * (d < -0.10) * 0.45)[:, None]
    f.light("flip", c["lime"], 0.3 + 0.7 * flip)
    f.light("stamp", c["sick"], 0.3 + 0.7 * stamp)
