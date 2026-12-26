"""Film quicksand. A tan pool stands level with his knees and a man in a brown hat fights it.

Every note throws an arm up out of the sand, a brown streak up one post with a pale hand at the
end, over the top rail if it reaches. Every kick jerks the sand line higher and lets it sag back
not quite as far: knees, waist, chest, chin. Then the beat sticks and the same moment plays over
and over, and he stops fighting. At the drop he goes under, and beneath it is wide open violet
water: a net of light drifts on the frame, each kick sends a ring down from him, and he floats on
his back, one long warm shape turning slowly on the top of the cube. Later his arms spread, then
he has a reflection turning the other way, and after the next drop he floats down by the floor.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Let It Happen - Soulwax Remix", "artist": "Tame Impala, Soulwax", "bpm": 124.99, "seconds": 556}
SWATCHES = {"sand": "#e0a860", "hat": "#c25a14", "hand": "#ffe2b8", "violet": "#5a18ff", "lilac": "#c79bff"}

MARKS = (-0.52, -0.08, 0.34, 0.74)  # knees, waist, chest, chin


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = np.minimum(1, np.abs(p[np.arange(cube.n), axis]))
    # An arm goes up a post and then along the top rails. Bottom rails are out of reach.
    reach = np.where(axis == 1, at.y, np.where(at.y > 0, 2 - along, -9)).astype(np.float32)
    xyz = cube.xyz.astype(np.float32)
    x, up, z = xyz.T
    return {
        "swell": 3 * at.x + 2 * at.z, "sunk": at.grain < 0.24, "loose": at.grain * 50 % 1 < 0.5,
        "net": (2.6 * x + 1.4 * up, 2.9 * z - 1.7 * up, 2.2 * up + 1.6 * x - 1.9 * z),
        "hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "reach": reach, "limb": at.quarter,
        "xyz": xyz, "deep": np.sqrt(xyz[:, 0] ** 2 + (xyz[:, 1] - 1.3) ** 2 + xyz[:, 2] ** 2),
        "deep2": np.sqrt(xyz[:, 0] ** 2 + (xyz[:, 1] + 1.3) ** 2 + xyz[:, 2] ** 2),
        "under": False, "wet": 0.0, "level": MARKS[0], "jerk": 0.0, "kicks": 0, "arms": [], "last": 0,
        "rings": [], "turn": 0.12, "drift": 0.0, "pos": 0.0, "spread": 0.0, "twin": 0.0,
    }


def _body(xyz, yaw, half):
    """How much each light is in a long shape lying through the middle of the cube."""
    off = np.abs(xyz[:, 0] * float(np.sin(yaw)) - xyz[:, 2] * float(np.cos(yaw)))
    return np.clip((half - off) / 0.03, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, g, xyz = s.ear, st["at"], st["xyz"]
    if f.discontinuity:
        st["arms"], st["rings"], st["under"], st["kicks"] = [], [], False, 0
    beats = f.dt / s.span
    st["pos"] += beats
    if ear.beat:
        st["pos"] += (round(st["pos"]) - st["pos"]) * 0.7

    # Over or under the sand
    if s.drop or not st["under"] and s.storm > 0.85 and s.since > 900:
        st["under"], st["arms"], st["rings"] = True, [], [[0.0]]
    elif st["under"] and s.since > 12 and (s.calm > 8 or s.togo < 33 and s.storm < 0.7):
        st["under"], st["kicks"], st["level"] = False, 0, 1.0
    st["wet"] += (st["under"] - st["wet"]) * (1 - np.exp(-beats / (0.08 if st["under"] else 0.7)))
    wet = st["wet"] = float(st["wet"])
    heard = 0.4 + 0.6 * min(1.0, 2 * f.energy)
    y = g.y

    # --- the sand ---------------------------------------------------------------------------
    if wet < 0.97:
        dry = (1 - wet) * heard
        if ear.beat:
            st["kicks"] += 1
            st["jerk"] = 1.0
        st["jerk"] = float(st["jerk"] * np.exp(-beats / 0.35))
        mark = min(3, st["kicks"] // 48)
        if s.togo < 33:
            mark = max(mark, int(np.clip(4 - np.ceil(s.togo / 8), 0, 3)))
        stuck = s.togo < 12
        creep = min(1.0, st["kicks"] % 48 / 48) * 0.22 if mark < 3 else 0.0
        st["level"] += (MARKS[mark] + creep - st["level"]) * float(1 - np.exp(-beats / 0.5))
        lift = 0.10 * st["jerk"]
        if stuck:  # the same second again and again, with a hard skip back
            lift = 0.16 * (st["pos"] % 1.0)
        line = st["level"] + lift + 0.025 * np.sin(st["swell"] + 0.5 * st["pos"])
        gap = line - y
        top = np.clip(1.5 - np.abs(gap - 0.045) / 0.045, 0, 1)
        grains = (st["sunk"] & (gap > 0.09)) * (0.32 + 0.30 * st["jerk"] * st["loose"])
        rgb += c["sand"] * ((top * (0.75 + 0.25 * st["jerk"]) + grains) * dry)[:, None]

        # --- his arms: each note throws one up. He tires as the sand gets higher ---------------
        tired = 1.15 - 0.22 * mark
        if h.note and not stuck and (not st["arms"] or st["arms"][-1][0] > 0.22):
            st["last"] = (st["last"] + int(f.cube.rng.integers(1, 4))) % 4
            st["arms"] = st["arms"][-3:] + [[0.0, st["last"], tired * (0.75 + 0.5 * h.pitch)]]
        rgb *= s.light
        moves = st["arms"]
        if stuck:  # one arm, stuck on one move, lower every bar
            moves = [[(st["pos"] % 1.0) * 0.6, 0, 0.22 + 0.05 * s.togo]]
        else:
            for arm in moves:
                arm[0] += beats
        sand = st["level"] + lift
        for age, limb, far in moves:
            up = np.sin(np.pi * min(1.0, 0.18 + age / 1.9)) if age < 1.6 else 0.0
            if up <= 0.02:
                continue
            tip = sand + far * up
            who = st["limb"] == limb
            sleeve = who & (st["reach"] > sand + 0.05) & (st["reach"] < tip)
            rgb[sleeve] = c["hat"] * (1.0 * dry * s.hero_light)
            hand = who & (np.abs(st["reach"] - tip) < 0.06)
            rgb[hand] = c["hand"] * (dry * s.hero_light)

    # --- under it: open water ------------------------------------------------------------------
    if wet > 0.03:
        scene = s.scene % 3
        low = s.drops > 0 and s.drops % 2 == 0  # he drifts down to the floor in every other drop
        st["drift"] += beats
        st["turn"] += beats * np.pi / 16
        ease = float(1 - np.exp(-beats / 3))
        st["spread"] += ((scene == 1) - st["spread"]) * ease
        st["twin"] += ((scene == 2) - st["twin"]) * ease
        t = 0.22 * st["drift"]
        one, two, three = st["net"]
        # A net of light, the kind on the floor of a pool, thin and always moving
        net = np.sin(one + t) + np.sin(two - 1.3 * t) + np.sin(three + 0.7 * t)
        net = np.clip(1.6 - np.abs(net) / 0.24, 0, 1)
        water = net * (0.66 + 0.30 * ear.rumble)
        shown = np.ones(len(y), np.float32)
        if s.since < 3:  # it opens from the top down
            front = 1.1 - 1.5 * s.since
            shown = (y > front).astype(np.float32)
            edge = np.clip(1.6 - np.abs(y - front) / 0.10, 0, 1)
            rgb += c["lilac"] * (edge * wet)[:, None]
            water = water + 0.55 * float(np.exp(-s.since / 0.8))
        rgb += c["violet"] * (water * shown * wet)[:, None]
        # Every kick is felt as a ring going out from him
        if ear.kick and (not st["rings"] or st["rings"][-1][0] > 0.7):
            st["rings"] = st["rings"][-3:] + [[0.0]]
        deep = st["deep2"] if low else st["deep"]
        for ring in st["rings"]:
            ring[0] += beats
            age = ring[0]
            if age < 3:
                wave = np.clip(1.5 - np.abs(deep - 0.9 - 1.1 * age) / 0.07, 0, 1)
                rgb += c["lilac"] * (wave * (0.85 * float(np.exp(-age / 1.3)) * wet))[:, None]
        rgb *= s.light

        # --- him, on his back, held up by nothing ------------------------------------------------
        glow = float(wet * s.hero_light * (0.72 + 0.28 * h.level))
        shine = float(np.exp(-h.since / 0.25))
        home = y < -0.72 if low else y > 0.72
        bodies = [(st["turn"], home, 1.0, 0.42)]
        if st["spread"] > 0.05:
            bodies.append((st["turn"] + np.pi / 2, home, 1.0, 0.16 * st["spread"]))
        if st["twin"] > 0.05:
            bodies.append((-st["turn"], y > 0.72 if low else y < -0.72, 0.6 * st["twin"], 0.42))
        for yaw, where, much, half in bodies:
            him = _body(xyz, yaw, half) * where * much
            rgb *= (1 - him)[:, None]
            rgb += (c["hat"] * (1 - 0.5 * shine) + c["hand"] * (0.10 + 0.6 * shine)) * (him * glow)[:, None]
    np.clip(rgb, 0, 1.4, out=rgb)
