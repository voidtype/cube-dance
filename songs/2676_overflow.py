"""The round overflow in the middle of a reservoir. Petrol-green water stands dead level across the
front of the cube with a silver skin on it. Rain ticks it up a finger at a time; the kick rocks the
whole lake hard to one side and then the other, its
reflection rocking against it along the top edge, and each snare tips silver threads over the lip and
down the front posts. The growl of the bass is how brightly the water is lit from below.

Then the lake finds the hole. The front of the cube is the stone rim and the four edges running away
from it are the throat: the level is torn round into a whirl with black between its arms, twisting
as it goes back, and each snare drops a silver ring down the hole. Every eight bars it changes: the
whirl, then the surface itself tumbling over and over, then the rim shutting in jaws from all four
sides. After the second drop there are more arms and it turns the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sinkhole (Matrix Remix)", "artist": "Noisia", "bpm": 172.0, "seconds": 251}
SWATCHES = {"petrol": "#00594a", "glass": "#00d08c", "silver": "#e4f6f4", "oil": "#a6e000"}
INK = {name: i for i, name in enumerate(SWATCHES)}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.7
    rail = np.maximum(np.abs(x), np.abs(y)) > 0.7     # every light but those in the middle of a side
    throat = ~front & (np.abs(x) > 0.7) & (np.abs(y) > 0.7)
    # How far from the middle of its own edge of the rim, 0 to 1
    out = np.where(np.abs(x) > np.abs(y), np.abs(y), np.abs(x))
    return {"hero": Hero("bass", 45, 300), "score": Score(), "x": x, "y": y,
            "turn": (np.arctan2(y, x) / (2 * np.pi)).astype(np.float32), "deep": ((1 - z) / 2).astype(np.float32),
            "see": np.where(front, 1.0, np.where(throat, 0.75, 0.0)).astype(np.float32) * rail,
            "front": front.astype(np.float32), "out": out.astype(np.float32),
            "posts": (front & (np.abs(x) > 0.7)).astype(np.float32),
            "top": (front & (y > 0.75)).astype(np.float32), "x01": (x + 1) / 2,
            "ink": np.zeros((len(SWATCHES), cube.n), np.float32),
            "level": -0.25, "rock": 0.0, "side": 1.0, "spill": 9.0, "spills": 0, "rings": [], "spin": 0.0,
            "tumble": 0.0, "kick": 0.0, "drops": [], "fold": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front, see = st["hero"], st["x"], st["y"], st["front"], st["see"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear(), st["drops"].clear()
        st["level"], st["fold"] = -0.25, 9.0
    w = st["ink"]
    w.fill(0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    hole = float(np.clip((storm - 0.58) * 4, 0, 1))    # 1 when the lake is going down it
    build = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    if s.drop:
        st["fold"], st["kick"] = 0.0, 1.0
        st["rings"] = [0.0]
    st["fold"] = min(99.0, st["fold"] + beats)
    if ear.kick:
        st["kick"] = 1.0
        st["side"] = -st["side"]
    st["kick"] *= np.exp(-beats / 0.6)
    if ear.snap:
        st["spill"] = 0.0
        st["spills"] += 1
        st["rings"] = st["rings"][-3:] + [0.0]
    st["spill"] += beats
    growl = 0.30 + 0.70 * h.level

    # --- the lake ---
    if hole < 0.99:
        lake = (1 - hole) * alive
        rise = (s.opened % 64) / 64
        want = -0.35 + 0.75 * rise + 0.25 * (1 - drive) - 0.55 * build
        st["level"] += (want - st["level"]) * (1 - np.exp(-beats / 1.5))
        st["rock"] += (st["side"] * st["kick"] * 0.55 * drive - st["rock"]) * (1 - np.exp(-beats / 0.18))
        skin = y - st["level"] - st["rock"] * x        # above the surface or below it
        under = np.clip(-skin * 30, 0, 1) * front
        light = (0.20 + 0.55 * growl * drive + 0.25 * st["kick"] * drive) * (1 - 0.7 * build)
        shade = np.clip(1 + skin * 0.55, 0.25, 1)      # brightest just under the skin
        w[INK["petrol"]] += under * shade * (lake * light * 1.2)
        w[INK["glass"]] += under * shade * (lake * light * 0.55 * drive * growl)
        w[INK["silver"]] += np.clip(1.5 - np.abs(skin) / 0.055, 0, 1) * front * (lake * (0.65 + 0.4 * st["kick"]))
        # At full weight its reflection hangs from the top edge, rocking the other way, and the
        # bass drags it down the posts towards the water
        if s.opened >= 24 and drive > 0.3:
            hang = y - (0.86 - 0.62 * h.level) + 1.6 * st["rock"] * x
            above = np.clip(hang * 30, 0, 1) * front * (skin > 0.12)
            full = lake * drive * (1 - build)
            w[INK["glass"]] += above * (full * (0.30 + 0.45 * growl))
            w[INK["petrol"]] += above * (full * 0.5)
            w[INK["silver"]] += (np.abs(hang) < 0.06) * front * (skin > 0.12) * (full * 0.8)
        # Silver threads over the lip: one post, then the other, then both
        if st["spill"] < 2:
            head = st["level"] - st["spill"] * 2.6
            both = st["spills"] % 4 == 3
            one = (x > 0) == (st["spills"] % 2 == 0) if not both else True
            thread = (y < st["level"]) * (y > head) * (y < head + 1.1) * one * st["posts"]
            w[INK["silver"]] += thread * (lake * (0.3 + 0.7 * drive) * np.exp(-st["spill"] / 1.2))
            floor = (y < -0.75) * (np.abs(x) > 1.9 - st["spill"] * 1.3) * front * (head < -0.8)
            w[INK["silver"]] += floor * (lake * 0.6 * drive * np.exp(-st["spill"] / 0.9))
        # Rain: hard drops off the top edge
        if ear.air > 0.25 and len(st["drops"]) < 9 and f.cube.rng.random() < beats * (1.5 + 5 * ear.air):
            st["drops"].append([0.0, float(f.cube.rng.uniform(-1, 1))])
        st["drops"] = [d for d in st["drops"] if d[0] < 1]
        for d in st["drops"]:
            d[0] += beats * 0.9
            w[INK["silver"]] += (np.abs(x - d[1]) < 0.07) * st["top"] * (lake * (1 - d[0]) * 0.9)
            ring = np.clip(1.5 - np.abs(np.abs(x - d[1]) - d[0] * 0.5) / 0.05, 0, 1) * (y < -0.75) * front
            w[INK["glass"]] += ring * (lake * (1 - d[0]) * 0.5)

    # --- the hole ---
    if hole > 0.01:
        on = hole * alive
        second = s.drops > 1
        way = -1 if second else 1
        scene = (s.scene + second) % 3
        speed = (0.16 + 0.22 * h.level + 0.20 * st["kick"]) * max(0.35, drive)
        st["spin"] += beats * speed * way
        deep = st["deep"]
        fade = see * (1 - 0.45 * deep)
        if scene == 0:                                 # the whirl
            arms = 3 if second else 2
            wave = (st["turn"] * arms - st["spin"] * arms + 0.9 * deep * way) % 1.0
            wave = wave if way < 0 else 1 - wave       # the hard side always leads
            wide = 0.42 + 0.20 * h.level
            water = (wave < wide) * (1 - 0.65 * wave / wide)
            lip = wave < 0.07
        elif scene == 1:                               # the surface itself, over and over
            st["tumble"] += beats * way * (0.10 + 0.55 * st["kick"] + 0.15 * h.level)
            a = np.pi * (st["tumble"] + 0.35 * deep)
            skin = x * np.cos(a) + y * np.sin(a) + 0.15
            water = np.clip(-skin * 25, 0, 1) * np.clip(1 + 0.45 * skin, 0.3, 1)
            lip = np.abs(skin) < 0.10
        else:                                          # jaws: from the corners to the middle of each side
            shut = 1 - st["kick"] * 0.85
            water = (st["out"] > shut * 0.9 - 0.25 * h.level) * (0.55 + 0.45 * st["out"])
            lip = np.abs(st["out"] - shut * 0.9 + 0.25 * h.level) < 0.07
        power = on * (0.40 + 0.55 * growl + 0.35 * st["kick"])
        w[INK["glass"]] += water * fade * (power * (0.35 + 0.65 * h.level))
        w[INK["petrol"]] += water * fade * power
        w[INK["oil"]] += water * fade * (on * 0.45 * h.pitch * h.level)
        w[INK["silver"]] += lip * fade * (on * (0.75 + 0.4 * st["kick"]))
        # Each snare: the rim drops as a ring, away down the throat
        st["rings"] = [r + beats for r in st["rings"] if r < 1.6]
        for r in st["rings"]:
            ring = np.clip(1.6 - np.abs(deep - 0.02 - r * 0.75) / 0.09, 0, 1) * (see > 0)
            w[INK["silver"]] += ring * (on * 0.65 * np.exp(-r / 0.8))
    w *= s.light
    # --- the moment it goes: water folds in from the middles of all four sides to the corners ---
    if st["fold"] < 2:
        t = st["fold"]
        sheet = (st["out"] > t * 1.1 - 0.15) * front + (see > 0) * (1 - front) * (st["deep"] < t * 0.9)
        w[INK["glass"]] += sheet * (1.0 * np.exp(-t / 1.1))
        w[INK["silver"]] += (np.abs(st["out"] - t * 1.1) < 0.10) * front * np.exp(-t / 1.5)
    rgb += w.T @ np.array([c[name] for name in SWATCHES], np.float32)
