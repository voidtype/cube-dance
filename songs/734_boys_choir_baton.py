"""A boys' choir on the path home, and the conductor who won't let them go. Chalk-white dots stand
in rows up two far-apart posts and go up on tiptoe with each sung line, low rows first, under a
lamp-gold halo that opens with the voice. One lamp wanders the floor path below.

At the drop the baton takes over: one hard white stroke whips from corner to corner on every beat, in
the real four-beat pattern (down, in, out, up), leaving ink-blue where it's been. Every chorister
jumps to where it points and swells when they sing. In other scenes they line up along the edge it
just drew. The second drop has a second conductor mirroring the first in gold, so the choir splits.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "BENNETT - Vois sur ton chemin (Techno Mix) [16-44]", "artist": "", "bpm": 138.0, "seconds": 178}
SWATCHES = {"chalk": "#fff4e0", "lamp": "#ff9a1a", "ink": "#1420ff"}
KNOBS = {"baton": Knob(1.0, 0.2, 1.4), "choir": Knob(1.0, 0.2, 1.4), "halo": Knob(1.0, 0, 1.4)}
PADS = {"baton": Pad("fire", "chalk"), "sing": Pad("hold", "lamp")}
H = 1.3
BEAT = [7, 5, 1, 0, 2, 0, 4, 5]  # down, in, out, up, then the same from the far side and home
ROWS = 6


def setup(cube):
    p = np.asarray(cube.xyz, np.float32).copy()
    corners = np.asarray(cube.corner_xyz, np.float32)
    strokes = []
    for i in range(8):
        a, b = BEAT[i], BEAT[(i + 1) % 8]
        pair = []
        for flip in (0, 7):          # 7 is straight through the middle: the other conductor
            idx, along = cube.route(a ^ flip, b ^ flip)
            pair.append((idx, along.astype(np.float32)))
        strokes.append(pair)
    y = np.linspace(-1.12, 0.78, ROWS)
    rest = np.zeros((2 * ROWS, 3), np.float32)
    rest[:ROWS] = np.stack((np.full(ROWS, H), y, np.full(ROWS, H)), 1)
    rest[ROWS:] = np.stack((np.full(ROWS, -H), y, np.full(ROWS, -H)), 1)
    halo = (p[:, 1] > 1.05) * 1.0
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "p": p, "corners": corners, "strokes": strokes,
            "rest": rest, "at": rest.copy(), "wide": np.hypot(p[:, 0], p[:, 2]), "halo": halo.astype(np.float32),
            "floor": p[:, 1] < -1.05, "around": np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) % 1.0,
            "toes": np.zeros(ROWS, np.float32), "step": 0, "age": 9.0, "lamp": 0.12, "sung": 0.0, "stood": 0.0,
            "hold": 0.0}


def spots(p, at, size, along, level):
    """Each chorister is a short block right across the edge he stands on (its axis is `along`)."""
    # Keep each singer's pixels contiguous. Reuse a scratch row instead
    # of allocating a full pixels-by-choir matrix for every coordinate.
    width = np.broadcast_to(np.asarray(size, np.float32), (len(at),))
    amp = np.broadcast_to(level, (len(at),))
    gap = np.empty(len(p), np.float32)
    d = np.empty_like(gap)
    out = np.zeros_like(gap)
    for i, centre in enumerate(at):
        gap.fill(0)
        for k in range(3):
            np.subtract(p[:, k], centre[k], out=d)
            if along[i] != k:
                d *= .28
            np.square(d, out=d)
            gap += d
        np.sqrt(gap, out=gap)
        gap *= 2.4
        gap /= max(width[i], 1e-6)
        np.subtract(2.4, gap, out=gap)
        np.minimum(gap, 1, out=gap)
        gap *= amp[i]
        np.maximum(out, gap, out=out)
    return out


def gather(st, two, line):
    """Where each chorister should be, given where the baton has gone."""
    i = st["step"] % 8
    a, b = BEAT[i], BEAT[(i + 1) % 8]
    n = 2 * ROWS
    out, along = np.empty((n, 3), np.float32), np.empty(n, int)
    for k in range(n):
        flip = 7 if two and k % 2 else 0
        here, back = st["corners"][b ^ flip], st["corners"][a ^ flip]
        rank = k // 2 if two else k
        many = ROWS if two else n
        if line:
            out[k] = here + (back - here) * (rank + 0.5) / many
            along[k] = {4: 0, 2: 1, 1: 2}[a ^ b]
        else:                    # rows on the three edges that meet at the corner
            axis = (4, 2, 1)[rank % 3]
            there = st["corners"][b ^ flip ^ axis]
            out[k] = here + (there - here) * (0.10 + 0.17 * (rank // 3))
            along[k] = rank % 3
    return out, along


def render(f, rgb):
    st, k, c, p = f.state, f.knob, f.colour, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda rate: 1 - np.exp(-beats * rate)
    if f.discontinuity:
        st["at"][:] = st["rest"]
        st.update(step=0, age=9.0, stood=0.0)
    st["age"] += beats
    sing = 1.0 if f.pad["sing"].active else h.level * (0.4 + 0.6 * h.shine)
    st["sung"] += (sing - st["sung"]) * ease(6 if sing > st["sung"] else 2)
    storm = s.storm > 0.5 and s.drops > 0 and s.calm < 4
    poke = f.pad["baton"].pressed
    if s.drop:
        st["step"], st["age"] = 0, 0.0
    elif (storm and ear.beat and st["age"] > 0.4) or poke:
        st["step"] += 1
        st["age"] = 0.0
    two = s.drops >= 2
    line = s.scene % 2 == 1

    if storm or st["age"] < 1:
        # --- the baton -----------------------------------------------------------------
        n = st["step"]
        reach = 1.12 * np.clip(st["age"] / (0.45 - 0.25 * ear.thump), 0, 1) ** 0.7
        for back in range(3 if s.since < 900 else 1):     # newest first, then the ink it leaves
            if back > n:
                break
            old = st["age"] + back
            for one, (idx, along) in enumerate(st["strokes"][(n - back) % 8]):
                # The second voice answers the conductor on a backbeat.
                if one and not two and ear.crack < .15:
                    continue
                if back == 0:
                    if one:
                        drawn = (1 - along) < (reach if two else ear.crack)
                    else:
                        drawn = along < reach
                    tip = np.exp(-np.maximum(reach - along, 0) * 3)
                    v = drawn * (0.55 + 0.45 * tip) * (0.45 + 0.55 * np.exp(-old * 0.8)) * k["baton"]
                    rgb[idx] = np.maximum(rgb[idx], v[:, None] * (c["lamp"] if one else c["chalk"]))
                else:
                    v = np.full(len(idx), 1.0 * np.exp(-0.35 * (old - 1)) * k["baton"], np.float32)
                    # Cut the old ink into the rhythm of the hats. Lower
                    # voices pull the tail of the stroke back into view.
                    open_ = ((along * (4 + n // 8 % 2 * 3) + st["age"]) % 1) > .53 * ear.air
                    v *= open_ * (along < .42 + .6 * ear.rumble)
                    rgb[idx] = np.maximum(rgb[idx], v[:, None] * c["ink"])
    if storm:
        goal, along = gather(st, two, line)
        goal[:, 1] += 0.19 * ear.thump - 0.16 * ear.crack
        st["at"] += (goal - st["at"]) * ease(9)
        st["stood"] = 0.0
        size = 0.12 + 0.05 * st["sung"] + 0.03 * ear.thump
        level = 0.85 + 0.35 * st["sung"]
    else:
        # --- standing in rows, up on tiptoe ------------------------------------------------
        st["stood"] += beats
        for i in range(ROWS):       # the lift runs up the rows
            source = st["sung"] if i == 0 else st["toes"][i - 1]
            st["toes"][i] += (source - st["toes"][i]) * ease(9)
        goal, along = st["rest"].copy(), np.ones(2 * ROWS, int)
        goal[:, 1] += np.tile(st["toes"], 2) * (0.24 + 0.10 * h.pitch)
        st["at"] += (goal - st["at"]) * ease(10 if st["stood"] > 3 else 2)
        size = 0.105 + 0.04 * np.tile(st["toes"], 2)
        level = 0.22 + 0.60 * np.tile(st["toes"], 2)
        # --- the halo above them and the lamp on the path ---------------------------------------
        open_ = 1.36 + 0.42 * st["sung"]
        ring = st["halo"] * np.clip((open_ - st["wide"]) / 0.03, 0, 1)
        rgb += (ring * (0.08 + 0.30 * st["sung"]) * k["halo"])[:, None] * c["lamp"]
        st["lamp"] = (st["lamp"] + beats / 32) % 1
        off = np.abs((st["around"] - st["lamp"] + 0.5) % 1 - 0.5)
        walk = st["floor"] * (np.clip(2 - off / 0.02, 0, 1) + 0.25 * ((st["lamp"] - st["around"]) % 1 < 0.14))
        rgb += (np.minimum(walk, 1) * (0.45 + 0.35 * ear.thump))[:, None] * c["lamp"]
        near = 1 - st["score"].ear.lift       # the call before the drop: ink rises behind the rows
        if near < 0.98:
            post = (np.abs(p[:, 0]) > 1.02) & (np.abs(p[:, 2]) > 1.02) & (p[:, 0] * p[:, 2] < 0)
            rgb += (post * (p[:, 1] < -H + 2.6 * (1 - near)) * 0.40)[:, None] * c["ink"]
    rgb *= s.light
    lit = spots(p, st["at"], np.asarray(size) * f.size, along, level)
    v = lit * k["choir"] * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(v, 1))[:, None]
    rgb += v[:, None] * c["chalk"]
