"""The sun's last evening. A small yellow ball sits on the front floor rail and swells through the whole track into a
huge brick-red one, blotched with dark spots, that climbs the posts and reaches for the roof. Kicks heave its edge,
snares throw flares off it, and three planets, one blue, one white, one ochre, circle the front face with long tails
and jump ahead on the melody. Each drop swells the sun over one of them, and the planet's colour washes through it.
The last drop is the end: the red collapses to one hard white point, every edge freezes in shards of ice that
only change on the beat, and a white hand ticks round the front like a stopped clock trying to go on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "End Of Time - Original Mix", "artist": "Break", "bpm": 174.0, "seconds": 333}
SWATCHES = {"young": "#ffc81e", "old": "#c81400", "hot": "#ff7814", "blue": "#0a46ff", "white": "#f4f8ff",
            "ochre": "#b85000", "ice": "#46aaff"}
PLANETS = ("blue", "white", "ochre")


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    side = np.where(-y >= np.abs(x), (x + 1) / 2, np.where(x >= np.abs(y), 1 + (y + 1) / 2,
                    np.where(y >= np.abs(x), 2 + (1 - x) / 2, 3 + (1 - y) / 2)))
    # The frame broken into hard shards, about a hand and a half long, the same on every strip beside each other
    long = np.stack((x, y, z), 1)[np.arange(cube.n), np.abs(np.stack((x, y, z), 1)).argmin(axis=1)]
    shard = g.edge * 9 + np.clip((long + 1) * 4.5, 0, 8).astype(int)
    return {"hero": Hero("lead", 400, 1300), "score": Score(), "x": x, "y": y, "z": z, "orbit": side.astype(np.float32),
            "front": z > 0.8, "far": np.sqrt(x**2 + (y + 1) ** 2 + (z - 1) ** 2).astype(np.float32),
            "turn": np.arctan2(y + 1.0, x).astype(np.float32), "shard": shard,
            "dim": np.where(z > 0.8, 1.0, np.where(z > -0.8, 0.85, 0.25)).astype(np.float32),
            "ice": cube.rng.random(108), "rng": cube.rng, "size": 0.4, "boil": 0.0, "storm": 0.0, "big": False,
            "where": np.array([0.4, 1.8, 3.1]), "jump": 0.0, "flares": [], "eaten": 9.0, "food": "blue", "end": 0.0,
            "over": False, "tick": 0, "beat": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["flares"].clear()
        st["big"] = st["over"] = False
        st["storm"], st["end"], st["eaten"] = 0.0, 0.0, 9.0
    live, drive = min(1.0, 4 * f.energy), s.drive
    song = f.track
    length = getattr(song, "duration", 0) or 0 if song else 0
    # How old the sun is: how far through the song we are, or how many beats have been heard
    age = float(np.clip(song.elapsed / length, 0, 1)) if length else min(1.0, s.opened / 800)

    if s.drop:
        st["big"], st["storm"], st["eaten"] = True, 1.0, 0.0
        st["over"] = s.drops >= 3 or bool(length) and age > 0.8
        st["food"] = PLANETS[min(s.drops, 3) - 1]
        st["end"] = 0.0
    elif s.togo < 32 or s.storm < 0.25:
        st["big"] = False
    elif s.storm > 0.7:
        st["big"] = True
    st["storm"] += (st["big"] - st["storm"]) * (1 - np.exp(-beats / 1.5))
    st["eaten"] += beats
    storm, far, dim = st["storm"], st["far"], st["dim"]
    if st["over"]:
        st["end"] += beats
    hold = min(1.0, 0.35 + 0.65 * s.togo / 8) if s.togo < 8 else 1.0

    if not st["over"]:
        # --- the sun
        goal = (0.42 + 0.95 * age + 0.22 * drive + 0.90 * storm) * hold
        st["size"] = float(st["size"] + (goal - st["size"]) * (1 - np.exp(-beats / (0.35 if s.since < 4 else 1.2))))
        st["boil"] += beats * (0.12 + 0.30 * drive + 0.25 * ear.rumble)
        b = float(st["boil"])
        heave = float((0.10 + 0.16 * storm) * ear.thump * drive + 0.45 * np.exp(-st["eaten"] / 1.2))
        limb = st["size"] + heave + (0.03 + 0.07 * drive) * np.sin(5 * st["turn"] + 2.2 * b)
        deep = limb - far
        ball = np.clip(deep * 25, 0, 1) * dim
        edge = np.clip(1.4 - np.abs(deep - 0.05) / 0.06, 0, 1) * dim
        churn = np.sin(3.1 * st["x"] + 1.7 * b) + np.sin(3.7 * st["y"] - 2.3 * b + 1.3 * st["x"]) + np.sin(2.9 * st["z"] + 1.9 * b)
        hot = np.clip((churn - 0.35) * 5, 0, 1)
        spot = np.clip((-0.35 - churn) * 5, 0, 1) * min(1.0, 0.4 + age + storm)
        skin = c["young"] + (c["old"] - c["young"]) * min(1.0, 1.7 * age + 0.35 * storm)
        glow = ball * (0.50 + 0.14 * storm + 0.33 * ear.thump * drive) * (1 - 0.86 * spot) * live
        rgb += skin * glow[:, None]
        rgb += c["hot"] * (ball * hot * (0.25 + 0.55 * ear.rumble * drive) * live)[:, None]
        rgb += c["young"] * (edge * (0.65 + 0.35 * ear.thump) * live)[:, None]
        if st["eaten"] < 5:  # the planet it just swallowed, washing out through it
            wash = np.clip(1.5 - np.abs(far - 0.75 * st["eaten"]) / 0.16, 0, 1) * ball
            rgb *= (1 - 0.8 * wash)[:, None]
            rgb += c[st["food"]] * (wash * live * (1 - st["eaten"] / 5))[:, None]

        # Snares throw a flare off the edge, up a post or at the roof
        if ear.snap and drive > 0.4 and len(st["flares"]) < 3:
            st["tick"] += 1
            st["flares"].append([0.0, (0.55, 2.59, 1.15, 1.99)[st["tick"] % 4]])
            if storm > 0.5:
                st["flares"].append([0.0, np.pi - st["flares"][-1][1]])
        for one in st["flares"]:
            one[0] += beats
            tip = st["size"] + 0.15 + 1.1 * one[0]
            tongue = (np.abs(st["turn"] - one[1]) < 0.30) * (far < tip) * (far > tip - 0.55) * (far > limb) * (st["z"] > 0.4)
            rgb += c["hot"] * (tongue * live * max(0.0, 1 - one[0] / 1.8))[:, None]
        st["flares"] = [one for one in st["flares"] if one[0] < 1.8]
        rgb *= s.light

        # --- the planets still alive, on the front face, over everything
        if h.note:
            st["jump"] = 1.0
        st["jump"] *= np.exp(-beats / 0.5)
        pace = 0.10 + 0.16 * drive + 0.55 * st["jump"]
        st["where"] = (st["where"] + beats * pace * np.array([1.0, 0.74, 0.55])) % 4.0
        for i in range(min(s.drops, 2) if s.drops < 9 else 2, 3):
            behind = (st["where"][i] - st["orbit"]) % 4.0
            head = (behind < 0.24) * st["front"]
            tail = (behind >= 0.24) * (behind < 1.0) * (1 - behind) ** 2 * st["front"]
            show = np.maximum(head * (0.8 + 0.4 * st["jump"]), tail * 0.7) * live * s.hero_light
            rgb *= (1 - 0.9 * np.maximum(head, tail))[:, None]
            rgb += c[PLANETS[i]] * show[:, None]
    else:
        # --- the end: a white point, and everything else frozen between beats
        end = st["end"]
        if ear.beat:
            st["beat"] += 1
            some = st["rng"].random(108) < (0.45 if st["beat"] % 4 else 0.9)  # some shards crack, the rest stay
            st["ice"] = np.where(some, st["rng"].random(108), st["ice"])
        fall = max(0.0, 2.6 * (1 - end / 1.5))  # the red falls in on itself in a beat and a half
        if fall > 0:
            rgb += c["old"] * ((far < fall) * dim * live * 0.8)[:, None]
            rgb += c["white"] * ((np.abs(far - fall) < 0.16) * live)[:, None]
        frozen = (far > fall) * dim
        value = st["ice"][st["shard"]]
        full = max(drive, 0.35)
        rgb += c["blue"] * (frozen * (value < 0.24) * (0.45 + 0.55 * ear.rumble) * full * live)[:, None]
        rgb += c["ice"] * (frozen * (value > 0.80) * (0.60 + 0.40 * ear.thump) * full * live)[:, None]
        rgb += c["white"] * (frozen * (value > 0.62) * (value < 0.74) * ear.crack * drive * live)[:, None]
        # The hand sticks, then ticks on: left to right over the front, a notch a beat
        at = np.pi * (1 - (st["beat"] % 9) / 8)
        hand = (np.abs(st["turn"] - at) < 0.17) * (st["z"] > 0.6) * (far > 0.3)
        rgb *= (1 - 0.9 * hand)[:, None]
        rgb += c["white"] * (hand * (0.45 + 0.50 * ear.thump) * live)[:, None]
        rgb *= s.light
        point = far < 0.17 + 0.09 * ear.thump + 0.05 * h.level
        moat = far < 0.36
        rgb *= (1 - moat)[:, None]
        rgb += c["white"] * (point * live)[:, None]
