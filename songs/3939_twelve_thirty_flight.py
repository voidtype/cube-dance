"""A bush airstrip waiting for the twelve-thirty flight.

Black night. Somebody walks down the strip with a lantern and lights two rows of small paraffin flames
along the floor, one by one. High up a pair of moonlit silver wings banks slowly across the top of the
frame, a red lamp on one tip and a green one on the other, and every note of the riff is a pearl of
moonlight set down on them. Hand drums dent the dark: a dull violet shell opens from a corner on each.

The chorus is the wheels touching down. The wings sink through the cube to the ground, the flames are
blown flat into long amber streaks, and the first fat blue rain comes in sideways behind the plane. Sung
notes are sheets of water dropping down one post at a time. Every eight bars the plane climbs away or
comes round again. In the second half the rain crosses from both sides, with a coral dawn behind it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
TURN = 1  # its best side faces the crowd
SONG = {"title": "Africa", "artist": "TOTO", "bpm": 92.62, "seconds": 295}
SWATCHES = {"flame": "#ff8a14", "wick": "#ffe2a0", "moon": "#dfe8ff", "rain": "#0a3cff", "drop": "#5cc8ff",
            "dusk": "#4a149c", "port": "#ff1020", "starboard": "#10ff70", "dawn": "#ff4f3a"}


def add(rgb, tone, amount, among=None):
    """Add a colour only where there's something to add. ``among`` is the lights ``amount`` is about."""
    on = np.flatnonzero(amount)
    rgb[on if among is None else among[on]] += np.multiply.outer(amount[on].astype(np.float32), np.asarray(tone, np.float32))


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    strip = (y < -0.86) & (np.abs(z) > 0.86)
    # How far along the walk each light is: down one row, then back up the other. A flame every unit.
    walk = np.where(z > 0, 2 * x + 2, 7 - 2 * x).astype(np.float32)
    foot = (np.abs(z) > 0.80) & (y < -0.55)
    flame = np.where(foot, np.abs(walk - np.round(walk)) * 0.5 + 0.35 * (y + 1), 9.0).astype(np.float32)
    lane = g.lane.astype(np.float32)
    feet, ground = np.flatnonzero(foot), np.flatnonzero(strip)
    return {"feet": feet, "foot_flame": flame[feet], "foot_which": np.round(walk[feet]).astype(int).clip(0, 9),
            "foot_walk": walk[feet], "ground": ground, "ground_x": (1.5 * x + 0.5 * (z > 0))[ground].astype(np.float32),
            "hero": Hero("lead", 330, 1000), "score": Score(fade=False), "at": g, "x": x, "y": y, "z": z,
            "strip": strip, "lane": lane, "top": (y > 0.80) & ~g.post,
            "shells": [np.linalg.norm(cube.xyz - p, axis=1).astype(np.float32) for p in cube.corner_xyz],
            "tips": np.abs(x) > 0.86, "starry": (11 * g.around + 0.4 * np.sin(12.566 * g.around)).astype(np.float32),
            "slant": (0.55 * y - 0.95 * x + 7 * lane).astype(np.float32),
            "cross": (0.55 * y - 0.95 * x * np.sign(z) + 7 * lane).astype(np.float32),
            "bow": (y + 0.5 * x * x).astype(np.float32), "back": z < -0.80,
            "posts": [(g.quarter == q) & (np.abs(x) > 0.80) & (np.abs(z) > 0.80) for q in range(4)], "blow": cube.rng.random(10), "lit": 0.0, "height": 0.8, "bank": 0.0,
            "run": 0.0, "fall": 0.0, "stars": 0.0, "pearls": [], "sheets": [], "dents": [], "post": 0, "gap": 9.0,
            "dawn": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c, h, g, dt = f.state, f.colour, f.state["hero"], f.state["at"], f.dt
    s = st["score"].follow(f, h)
    ear, beats, x, y = s.ear, dt / s.span, st["x"], st["y"]
    if f.discontinuity:
        for name in ("pearls", "sheets", "dents"):
            st[name].clear()
        st["lit"] = 0.0
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    storm = float(np.clip(1.6 * storm - 0.6, 0, 1))  # verses have a beat too, and stay dry
    deck = f.track
    late = s.drops >= 3 or bool(deck and deck.elapsed and deck.duration and deck.elapsed > 0.55 * deck.duration)
    st["clock"] = (st["clock"] + beats) % 960.0
    clock = st["clock"]

    # --- the plane ---
    low = storm > 0.4 and s.scene % 2 == 0
    goal, pace = (-0.80, 0.8) if low else (0.80, 5.0)
    st["height"] += (goal - st["height"]) * (1 - float(np.exp(-beats / pace)))
    st["bank"] = (0.10 if low else 0.34) * float(np.sin(6.2832 * clock / 32))
    off = np.abs(y - st["height"] - st["bank"] * x)
    wing = np.clip((0.085 - off) * 40, 0, 1)
    shine = 0.55 + 0.45 * np.clip(3 * np.sin(6 * x - 6.2832 * clock / 16), 0, 1)
    add(rgb, c["moon"], wing * shine * (alive * (0.5 if storm < 0.4 else 1.0)))
    blink = 0.45 + 0.55 * (clock % 2 < 0.35)
    tips = np.clip((0.20 - off) * 30, 0, 1) * st["tips"] * alive * blink
    add(rgb, c["port"], tips * (x < 0))
    add(rgb, c["starboard"], tips * (x > 0))
    # A few stars slide over the top of the frame
    st["stars"] = (st["stars"] + beats * 0.02) % 1.0
    sky = st["top"] & ((st["starry"] - st["stars"] * 11) % 1.0 < 0.07)
    add(rgb, c["moon"], sky * (0.5 * alive * (1 - storm)))

    # --- hand drums ---
    if (ear.kick or ear.snap) and (not st["dents"] or st["dents"][-1][0] > 0.45):
        st["dents"] = st["dents"][-1:] + [[0.0, int(f.cube.rng.integers(8))]]
    dark = np.ones(g.n, np.float32)
    for dent in st["dents"]:
        dent[0] += beats
        if dent[0] < 1.3:
            gap = st["shells"][dent[1]] - 1.7 * dent[0]
            fade = 1 - dent[0] / 1.3
            add(rgb, c["dusk"], (np.abs(gap) < 0.10) * (0.9 * fade * alive * (1 - 0.8 * storm)))
            dark -= (gap < 0) * (0.6 * fade)

    # --- the flames ---
    st["lit"] = min(10.5, st["lit"] + beats * (0.25 if f.energy > 0.05 else 0.0))
    st["run"] = (st["run"] + beats * 1.25) % 60.0
    burning = np.clip(st["lit"] - np.arange(10), 0, 1)
    flick = 0.75 + 0.25 * np.sin(6.2832 * (clock * (0.9 + 0.5 * st["blow"]) + st["blow"] * 9))
    size = (0.13 * burning * flick * (1 + 0.5 * ear.thump)).astype(np.float32)[st["foot_which"]]
    still, feet, ground = 1 - storm, st["feet"], st["ground"]
    if still > 0.02:
        near = st["foot_flame"]
        add(rgb, c["flame"], (near < size) * np.clip(dark[feet], 0.2, 1) * (still * alive), feet)
        add(rgb, c["wick"], (near < 0.4 * size) * (0.8 * still * alive), feet)
        if st["lit"] < 10:  # whoever is lighting them
            add(rgb, c["wick"], (np.abs(st["foot_walk"] - st["lit"] + 0.5) < 0.07) * (0.6 * alive), feet)
    if storm > 0.02:  # blown flat along the strip
        blown = (st["ground_x"] - st["run"]) % 1.0
        add(rgb, c["flame"], (blown > 0.45) * ((blown - 0.45) * 1.8 * storm), ground)
        add(rgb, c["wick"], (blown > 0.90) * storm, ground)

    # --- the rain ---
    st["dawn"] += ((storm if late else 0.0) - st["dawn"]) * (1 - float(np.exp(-beats / 2)))
    st["fall"] = (st["fall"] + beats * (0.9 + 0.3 * ear.rumble)) % 60.0
    if storm > 0.02:
        if s.drop:
            st["fall"] = 0.0
        came = -0.6 + 2.2 * s.since if s.since < 3 else 9.0  # it arrives behind the plane
        wet = ((st["cross"] if late else st["slant"]) + st["fall"]) % 1.0
        many = (st["lane"] < 0.62 + 0.15 * (s.scene % 2)) & (x < came) & ~st["strip"]
        fat = (wet < 0.40) & many
        add(rgb, c["rain"], fat * (storm * (0.75 + 0.25 * ear.thump)))
        add(rgb, c["drop"], (many & (wet < 0.15)) * storm)
    if st["dawn"] > 0.02:
        sun = np.clip((-0.80 + 0.95 * st["dawn"] - st["bow"]) * 12, 0, 1) * st["back"]
        add(rgb, c["dawn"], sun * st["dawn"])
    if s.since < 1.5:  # the wheels hit
        add(rgb, c["wick"], (y < -0.80 + 0.5 * s.since) * (1.3 * (1 - s.since / 1.5)))
    rgb *= 1 - 0.25 * h.shine

    # --- the tune ---
    st["gap"] += beats
    if h.note and st["gap"] > 0.22:
        st["gap"] = 0.0
        if storm > 0.4:
            if not st["sheets"] or st["sheets"][-1][0] > 0.9:
                st["post"] = (st["post"] + (1, 2, 3)[ear.beats % 3]) % 4
                st["sheets"] = st["sheets"][-2:] + [[0.0, st["post"]]]
        else:
            st["pearls"] = st["pearls"][-3:] + [[0.0, 1.7 * float(np.clip(h.pitch, 0, 1)) - 0.85]]
    for pearl in st["pearls"]:
        pearl[0] += beats
        fade = max(0.0, 1 - pearl[0] / 1.6)
        if fade:
            add(rgb, c["moon"], (st["top"] & (np.abs(x - pearl[1]) < 0.05 + 0.08 * fade)) * (1.2 * fade * alive))
    for sheet in st["sheets"]:
        sheet[0] += beats
        front = 1 - 2.6 * sheet[0]
        tail = front + 1.3
        if tail > -1:
            fall = st["posts"][sheet[1]]
            add(rgb, c["drop"], (fall & (y > front) & (y < tail)) * (1.3 - 0.8 * np.clip((y - front) / 1.3, 0, 1)))
