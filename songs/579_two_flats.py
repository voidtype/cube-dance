"""Us: two halves of a stage flat being shoved together. A peach wall comes in from one side and
a navy one from the other, timber ribs behind each, jolting closer on every beat, with one
bright thread hanging in the gap that glows when the voice does. They meet at the drop and the
seam bursts: long peach and navy splinters shoot past each other and out the opposite sides.
Then the halves change places through each other, and come apart again. After the
breakdown it's front and back that meet, and after that floor and ceiling.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Us - Delta Heavy Remix", "artist": "Kaskade, CID, Delta Heavy", "bpm": 174.0, "seconds": 266}
SWATCHES = {"peach": "#ff7a45", "navy": "#0a2cff", "thread": "#fff1d6", "dusk": "#ff3a4a"}


def setup(cube):
    at = Place(cube)
    q = np.stack((at.x, at.z, at.y)).astype(np.float32)      # the way they push: across, through, down
    rng, runs = cube.rng, len(cube.runs)
    # Every strip gets its own splinters: half the strips fly each way
    way = np.where(np.arange(runs) % 2 == 0, 1.0, -1.0)
    lanes = {"way": way[at.run].astype(np.float32), "phase": rng.random(runs)[at.run].astype(np.float32) * 3,
             "long": (0.65 + 0.65 * rng.random(runs))[at.run].astype(np.float32),
             "pace": (0.8 + 0.5 * rng.random(runs))[at.run].astype(np.float32), "pick": rng.random(runs)[at.run]}
    # A little slant, so they keep going across the end frames too
    slant = [0.30 * (q[(k + 1) % 3] - q[(k + 2) % 3]) for k in range(3)]
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "q": q, "lanes": lanes, "slant": slant,
            "gap": 1.0, "push": 0.0, "jolt": 0.0, "fly": 0.0, "ring": 0.0, "swap": 1.0, "cross": 1.0}


def bar(d, half):
    """A hard-sided strip of light, d away from its middle."""
    return np.clip((half - np.abs(d)) * 22 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(gap=1.0, push=0.0, fly=0.0)
    party = bool(s.drops) and s.storm > 0.6
    axis = (max(1, s.drops) - 1 if party else s.drops) % 3
    x = st["q"][axis]
    sing = h.level * h.shine
    st["jolt"] = 1.0 if ear.beat else st["jolt"] * np.exp(-beats / 0.35)
    st["ring"] = 1.0 if h.note else st["ring"] * np.exp(-beats / 0.9)
    peach, navy = np.zeros(len(x), np.float32), np.zeros(len(x), np.float32)
    white = np.zeros(len(x), np.float32)

    if not party:
        # --- the shove ---------------------------------------------------------------
        st["fly"] = 0.0
        st["push"] += beats
        goal = 0.98 - 0.62 * min(1.0, st["push"] / 176)
        if s.togo < 48:
            goal = min(goal, 0.03 + 0.40 * s.togo / 48)
        st["gap"] += (goal - st["gap"]) * (1 - np.exp(-beats / 0.5))
        gap = max(0.02, st["gap"] + 0.05 * (1 - st["jolt"]) * s.drive)   # each beat knocks them in, then they give
        solid = 0.24 + 0.42 * st["jolt"] * s.drive
        for side, light in ((-1, peach), (1, navy)):
            back = x * side - gap                              # how far behind its front edge
            light += bar(back - 0.085, 0.085) * (solid + 0.12)
            ribs = (back - 0.17) / 0.30
            light += (back > 0.2) * bar((ribs % 1.0 - 0.5) * 0.30, 0.028) * solid * 0.75
        # the thread hangs in the middle; closer walls squeeze it brighter
        white += bar(x, 0.030 + 0.035 * sing) * (0.40 + 0.75 * sing + 0.3 * (1 - gap))
        # and each word runs along the gap from the thread to the walls
        if s.drive < 0.6 or sing > 0.2:
            run = 1 - st["ring"]
            white += bar(np.abs(x) - run * gap, 0.022) * (np.abs(x) < gap) * st["ring"] * 0.8
    else:
        st["push"], st["gap"] = 0.0, 1.0
        scene = int(s.scene) % 4
        lanes = st["lanes"]
        st["fly"] += beats * (0.62 + 0.75 * ear.thump + 0.4 * ear.crack)
        burst = max(0.0, 1 - s.since / 4)
        force = 0.85 + 0.40 * ear.thump
        if scene in (0, 2):
            # splinters past each other, every strip its own
            way = lanes["way"]
            w = x * way + st["slant"][axis] - st["fly"] * lanes["pace"]
            some = lanes["pick"] < (0.66 if scene == 0 else 0.48) + 0.35 * burst
            body = (-(w + lanes["phase"])) % 3.0
            long = lanes["long"] * (1.0 + 0.8 * burst)
            lit = np.clip((long - body) * 18, 0, 1) * some * (0.50 + 0.50 * np.clip(1.2 - body / long, 0, 1))
            if s.since < 1.6:                                  # all of them start at the seam
                lit = lit * np.clip((s.since * 2.2 + 0.40 - np.abs(x)) * 14, 0, 1)
            peach += lit * (way > 0) * force * 1.0
            navy += lit * (way < 0) * force * 1.15
            tip = np.clip((0.05 - body) * 40, 0, 1) * some
            white += tip * ear.crack * 0.9
            if s.since < 2:                                    # and the two walls thrown back where they came from
                peach += bar(x - 1.1 * s.since, 0.17) * 1.2
                navy += bar(x + 1.1 * s.since, 0.17) * 1.4
            if scene == 2:
                # the two front edges pull apart again, and get knocked back
                open_ = 0.22 + 0.45 * (1 - ear.thump)
                peach += bar(x + open_, 0.07) * 0.9
                navy += bar(x - open_, 0.07) * 1.1
        else:
            # the halves change places, straight through each other, every two bars
            if ear.beat and ear.beats % 8 == 0:
                st["swap"] = -st["swap"]
            st["cross"] += (st["swap"] - st["cross"]) * (1 - np.exp(-beats / 0.55))
            m = st["cross"] * 0.80
            other = st["q"][(axis + 1) % 3]
            for k in range(3):                                 # three boards in each half, one behind the other
                off = (k - 1) * 0.27
                peach += bar(x + m + off, 0.065) * force * (1.0 if k == 1 else 0.7)
                navy += bar(x - m + off, 0.065) * force * (1.25 if k == 1 else 0.8)
            if scene == 3:                                     # the same again, crossing them at right angles
                peach += bar(other - m, 0.045) * 0.8 * force
                navy += bar(other + m, 0.045) * 0.9 * force
            both = np.minimum(peach, navy)
            white += np.clip(both * 1.6, 0, 1)
        # the scar where they met answers the voice
        white += bar(x, 0.022 + 0.05 * sing) * (0.15 + 0.85 * sing + 0.9 * burst**2)

    rgb += c["peach"] * (np.minimum(peach, 1.15) * alive)[:, None]
    rgb += c["navy"] * (np.minimum(navy, 1.3) * alive)[:, None]
    rgb *= s.light
    seen = np.minimum(white, 1.0) * alive * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(seen, 1))[:, None]
    rgb += c["thread"] * seen[:, None]
