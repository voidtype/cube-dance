"""A telescope mirror made of spinning mercury.

A flat, heavy pool of liquid silver lies in a black dish at the bottom of the cube and shivers with
each kick. As the dish winds up, the rim climbs the posts while the middle sinks, until the floor
edges break apart and a deep smooth bowl is left. Each stab is a star: it flares with telescope spikes
in one top corner, falls down that post, hits the metal and is thrown back up as one hard point.
Bass slops the bowl, so its rim is never level for long.

Breakdown: the dish stands still, one star over it and its reflection under it. First drop: first
light, one corner bursts and a crown of metal leaps up the posts. Every eight bars the mirror changes:
a deep bowl, a bowl tipped on its side and wheeling, beads of metal running loose along the frame.
In the second half there are two mirrors face to face and the star is batted between them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, skin

API = 1
SONG = {"title": "Mercury", "artist": "Hi-lo, Space 92, Oliver Heldens", "bpm": 130.0, "seconds": 225}
SWATCHES = {"steel": "#c00814", "silver": "#ff7a64", "ice": "#ffe4dc", "violet": "#ff0a2a"}


def setup(cube):
    at = Place(cube)
    signs = np.sign(cube.corner_xyz)
    tops = [next(i for i, c in enumerate(signs) if c[1] > 0 and (c[0], c[2]) == p)
            for p in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    column = [(at.quarter == q) & (np.minimum(np.abs(at.x), np.abs(at.z)) > 0.86) for q in range(4)]
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "at": at, "tops": tops, "column": column,
            "far": ((at.x**2 + at.z**2) / 2).astype(np.float32), "beads": Walkers(cube, 9),
            "spin": 0.0, "turn": 0.0, "lean": np.zeros(2), "push": np.zeros(2), "wheel": 0.0,
            "stars": [], "place": 0, "gap": 9.0, "crown": 9.0, "ring": 9.0}


def render(f, rgb):
    st, c, h, g, dt = f.state, f.colour, f.state["hero"], f.state["at"], f.dt
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["stars"].clear()
        st["lean"][:] = st["push"][:] = 0
        st.update(crown=9.0, ring=9.0, spin=0.0)
    alive = min(1.0, 4 * f.energy)
    deck = f.track
    late = s.drops >= 3 or bool(deck and deck.elapsed and deck.duration and deck.elapsed > 0.5 * deck.duration)
    twin = late and s.drops >= 1 and s.storm > 0.3
    scene = s.scene % 3 if s.storm > 0.5 else 0

    # How fast the dish turns. It stands still in a breakdown and winds up towards a drop.
    calm = s.drive < 0.5
    goal = 0.02 + 0.85 * ear.lift**1.5 if calm else 0.34 + (0.62 if not twin else 0.40) * s.storm
    st["spin"] += (goal - st["spin"]) * (1 - np.exp(-beats / (1.0 if s.since < 4 else 4.0)))
    spin = st["spin"]
    st["turn"] = (st["turn"] + beats * (0.02 + 0.13 * spin)) % 1.0
    st["wheel"] = (st["wheel"] + beats / 16) % 1.0

    # The metal is heavy: kicks and bass shove it, and it swings back.
    if ear.kick and not calm:
        way = 2.4 * ear.beats
        st["push"] += np.array([np.cos(way), np.sin(way)]) * (0.65 + 0.62 * ear.rumble)
        st["ring"] = 0.0
    # A clap hits the opposite lip and the silver tips towards the crowd.
    if ear.snap and not calm:
        st["push"][0] += 1.25 if int(ear.beats // 8) % 2 else -1.25
        st["push"][1] += 0.88
    if s.drop:
        st["push"] += np.array([2.2, -1.6])
        st["crown"] = 0.0
    st["ring"] += beats
    st["crown"] += beats
    step = min(beats, 0.12)
    st["push"] += (-9.0 * st["lean"] - 1.5 * st["push"]) * step
    st["lean"] = np.clip(st["lean"] + st["push"] * step, -0.6, 0.6)
    lean = [float(v) for v in st["lean"]]
    if scene == 1:  # tipped over, and wheeling round
        lean = [lean[0] + 0.62 * float(np.cos(6.283 * st["wheel"])), lean[1] + 0.62 * float(np.sin(6.283 * st["wheel"]))]
    ripple = 0.09 * float(np.exp(-st["ring"] / 0.5)) * np.sin(16 * st["far"] - 9 * st["ring"])
    leap = 1.5 * max(0.0, st["crown"] * (1.6 - st["crown"])) if st["crown"] < 1.6 else 0.0
    shape = 3.0 * spin * (st["far"] - 0.75) + lean[0] * g.x + lean[1] * g.z + ripple
    depth = (0.42 if not twin else 0.26) + s.drive * (0.16 * ear.thump - 0.08 * ear.crack)

    # Chrome: hard bands of reflected sky that slide as the dish turns
    band = np.cos(12.566 * (g.around - st["turn"]) + 5.0 * g.y - 3.2 * shape)
    chrome = np.clip(3.0 * band + 0.1, 0, 1)
    level = -1 + depth + shape
    under = g.y < level
    rim = skin(g.y - level, 0.065 + 0.09 * ear.air)
    if twin:
        roof = 1 - depth - (3.0 * spin * (st["far"] - 0.75) - lean[0] * g.x - lean[1] * g.z + ripple)
        under = under | (g.y > roof)
        rim = np.maximum(rim, skin(g.y - roof, 0.10))
    body = alive * (0.55 + 0.45 * ear.rumble) * (0.6 if calm else 1.0)
    loose = scene == 2 and not twin
    if loose:
        body *= 0.55
    rgb += c["steel"] * (under * (0.75 * body))[:, None]
    rgb += c["silver"] * (under * chrome * (0.85 * body))[:, None]
    rgb += c["ice"] * (rim * alive * (0.75 + 0.25 * ear.thump))[:, None]
    if leap > 0:  # the crown thrown up by first light
        jet = (g.y > level) & (g.y < level + leap) & (g.arm < 0.25 + 0.75 * g.post)
        rgb += c["silver"] * (jet * (0.35 + 0.65 * chrome))[:, None]

    # Beads of metal that got away
    if loose:
        st["beads"].move(beats * 0.5)
        bead = st["beads"].light(0.20 + 0.10 * ear.thump).max(axis=1)
        rgb += c["ice"] * (np.clip(bead * 2, 0, 1) * s.storm)[:, None]

    if calm:  # a still sky: one star, and the same star lying in the pool
        q = st["place"] % 4
        near = g.gaps[:, st["tops"][q]]
        glow = 0.6 + 0.4 * h.level
        rgb += c["ice"] * (np.clip((0.16 + 0.10 * h.level - near) * 14, 0, 1) * glow * alive)[:, None]
        under_it = st["column"][q] & (np.abs(g.y + 0.55 + 0.05 * np.sin(6.283 * f.t / (4 * s.span))) < 0.08)
        rgb += c["violet"] * (under_it * glow * alive)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # The star
    st["gap"] += beats
    if s.drop or h.note and st["gap"] > 0.70:
        st["gap"] = 0.0
        st["place"] += 1
        st["stars"] = st["stars"][-2:] + [[0.0, st["place"] % 4, 1.0 if s.drop else 0.42 + 0.14 * s.storm]]
    for star in st["stars"]:
        star[0] += beats
    st["stars"] = [x for x in st["stars"] if x[0] < 2.4]
    for age, q, size in st["stars"]:
        top, col = st["tops"][q], st["column"][q]
        bowl = float(np.clip(-1 + depth + 0.75 * spin + lean[0] * (1, -1, -1, 1)[q] + lean[1] * (1, 1, -1, -1)[q], -0.9, 0.7))
        slow = 2.2 if size == 1.0 else 1.0
        flare = np.clip(1 - age / (0.55 * slow), 0, 1)
        if flare > 0:  # telescope spikes: three hard edges out of one corner
            reach = size * (0.35 + 0.65 * flare)
            rgb += c["ice"] * (np.clip((reach - g.gaps[:, top]) * 30, 0, 1) * flare**0.6 * 1.2 * s.hero_light)[:, None]
        if age < 0.45:  # falling
            where, tail = 1 - (1 - bowl) * (age / 0.45) ** 1.5, 0.45
        else:  # thrown back to the focus, where it hangs
            rise = min(1.0, (age - 0.45) / 0.35)
            where, tail = bowl + (0.62 - bowl) * (1 - (1 - rise) ** 2), 0.0
            if twin:  # batted from mirror to mirror
                where = bowl + (0.95 - 2 * abs((age * 1.0) % 1.0 - 0.5)) * (-2 * bowl)
        half = 0.11 + 0.16 * ear.rumble * (age > 0.45) * s.storm
        fade = np.clip((2.4 - age) / 1.2, 0, 1)
        dot = col & (g.y > where - half) & (g.y < where + half + tail)
        rgb[dot] = c["ice"] * (1.25 * fade * s.hero_light) + rgb[dot] * (1 - fade)
