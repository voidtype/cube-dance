"""A slush headache. Ice-blue syrup is sucked up one striped straw, a gulp for every low note, and where it
lands in the top corner frost ferns grow out along the ceiling, one spiky crystal for every note of the tune.

The drop is the brain freeze: long glassy needles are driven down from the ceiling on the beat. Some fill a post;
the others go in through a top rail and come out through the floor. They melt from the tip in raspberry
drips that fall down the posts and pool at the bottom. Scenes: single needles, four straws gulping in
turn, needles in crossing pairs, and last the raspberry flood.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "FrainBreeze", "artist": "Pegboard Nerds", "bpm": 108, "seconds": 233}
SWATCHES = {"slush": "#0a7dff", "glass": "#7fe6ff", "frost": "#eefcff", "berry": "#ff0f58", "night": "#041a4a"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    ends = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)], np.float32)  # the straw is the first
    column = [np.flatnonzero((x * a > 0.84) & (z * b > 0.84)) for a, b in ends]
    walk = (np.abs(x - 1) + 1.7 * np.abs(y - 1) + np.abs(z - 1)) / 2  # edges from the straw's top corner, down is slow
    side = np.minimum(np.minimum(np.abs(np.abs(x) - 0.93), np.abs(np.abs(z) - 0.93)), 0.2)
    # Fern: solid by the corner, thinning to loose barbs, and each strip of lights ends somewhere else
    barb = (walk * 7 + 7 * side + 0.3 * at.lane) % 1.0
    fern = barb < np.clip(1.05 - 0.75 * walk, 0.3, 1)
    rag = walk * (1 + 0.9 * at.lane) + 0.03 * at.grain
    # Needles through the top and the floor, leaning a little
    rails = []
    for a, b in ((0.35, 1), (-0.45, 1), (1, 0.3), (1, -0.4), (-0.3, -1), (0.5, -1), (-1, -0.35), (-1, 0.45)):
        lean = 0.22 * (1 if abs(b) == 1 else -1)
        a2, b2 = (a + lean, b) if abs(b) == 1 else (a, b + lean)
        rails.append((np.flatnonzero((y > 0.8) & (np.abs(x - a) < 0.22) & (np.abs(z - b) < 0.22)),
                      np.flatnonzero((y < -0.8) & (np.abs(x - a2) < 0.15) & (np.abs(z - b2) < 0.22))))
    foot = [np.abs(x - a) + np.abs(z - b) + 4 * (y > -0.84) for a, b in ends]
    return {"hero": Hero("lead", 320, 1000), "score": Score(), "x": x, "y": y, "z": z, "column": column,
            "rag": rag.astype(np.float32), "fern": fern, "rails": rails, "foot": foot, "lane": at.lane.astype(np.float32),
            "grain": at.grain, "syrup": np.full(4, 0.05), "gulp": 0.0, "grow": 0.0, "goal": 0.0, "tip": 0.0,
            "post": np.full(4, 99.0), "rail": np.full(8, 99.0), "drips": [], "pool": np.zeros(4), "n": 0, "last": 0, "rise": 0.0, "full": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["drips"].clear()
        st["post"][:], st["rail"][:], st["pool"][:], st["goal"], st["grow"] = 99, 99, 0, 0, 0
    y = st["y"]
    # Half-time beats leave long gaps, so go by loudness as well as the kick
    if s.drop or s.drive > 0.55 or f.energy > 0.6:
        st["full"] = True
    elif s.drive < 0.4 and f.energy < 0.4 and s.since > 16:
        st["full"] = False
    cold = st["full"] and (s.drops > 0 or s.opened >= 24)
    scene = s.scene % 4 if cold else -1
    if s.scene != st["last"]:  # every eight bars the fern melts off and starts again
        st["last"], st["goal"] = s.scene, 0.12
    st["post"] += beats
    st["rail"] += beats

    # --- the straws ----------------------------------------------------------------
    straws = 4 if scene == 1 else 1
    if (ear.kick or ear.beat) and alive > 0.1:
        st["gulp"] = 1.0
    st["gulp"] *= np.exp(-beats / 0.45)
    st["rise"] += beats * (0.25 + 1.6 * st["gulp"])
    for k in range(4):
        to = (0.25 + 0.95 * max(ear.rumble, st["gulp"])) * alive if k < straws else 0.0
        if scene == 1:  # gulping in turn
            to = 1.1 * alive if ear.beats % 4 in (k, (k + 1) % 4) else 0.12
        st["syrup"][k] += (to - st["syrup"][k]) * (1 - np.exp(-beats / (0.22 if to > st["syrup"][k] else 0.8)))
        if st["syrup"][k] < 0.02 or scene in (0, 2, 3) and st["post"][k] < 4:
            continue
        idx = st["column"][k]
        up = (y[idx] + 1) / 2
        twist = (up * 3.2 + 0.25 * (st["x"][idx] - st["z"][idx]) * 6) % 1.0 < 0.3
        level = st["syrup"][k]
        wet = up < level
        bubble = (up * 5 - st["rise"] + st["lane"][idx]) % 1.0 < 0.16
        rgb[idx] += c["frost"] * (twist & ~wet)[:, None] * (0.10 * alive)
        rgb[idx] += (c["slush"] * 0.85)[None] * (wet * (0.55 + 0.45 * st["gulp"]))[:, None]
        rgb[idx] += c["glass"] * (wet & bubble)[:, None] * 0.6
        rgb[idx] += c["frost"] * (np.abs(up - level) < 0.035)[:, None] * 0.9

    # --- brain freeze ----------------------------------------------------------------
    if cold and ear.beat:
        n = st["n"] = st["n"] + 1
        if scene != 1:  # the straws have the posts to themselves
            st["post"][(0, 2, 1, 3)[n % 4]] = 0.0
        if scene == 2:
            st["post"][(2, 0, 3, 1)[n % 4]] = 0.0
        st["rail"][[(3 * n) % 8, (3 * n + 4) % 8]] = 0.0
    if s.drop:
        st["post"][:], st["rail"][:] = 0.0, 0.0
        st["goal"] = 1.0
    ice, drip = (c["berry"], c["glass"]) if scene == 3 else (c["glass"], c["berry"])
    for k in range(4):
        age = st["post"][k]
        if age - beats < 0.9 <= age:
            st["drips"].append([-0.9, k])
            st["drips"].append([0.0, k])
            st["drips"].append([-0.45, k])
        if age < 4:
            idx = st["column"][k]
            down = (1 - y[idx]) / 2
            long = 1.15 - 0.45 * st["lane"][idx]  # some strips reach further: a point
            reach = long * np.clip(age / 0.22, 0, 1) * np.clip((4 - age) / 2.9, 0, 1)
            on = down < reach
            edge = on & (down > reach - 0.05)
            glint = np.abs(down - (age * 0.55) % 1.3) < 0.05
            rgb[idx] = rgb[idx] * ~on[:, None] + ice * (on * (0.75 + 0.9 * np.exp(-age / 0.35)))[:, None]
            rgb[idx] += c["frost"] * ((edge | glint & on) * np.exp(-age / 1.5) * 0.9)[:, None]
    for k in range(8):
        age = st["rail"][k]
        if age < 3:
            top, low = st["rails"][k]
            rgb[top] += (ice * 1.0 + c["frost"] * 0.6 * np.exp(-age / 0.3)) * np.exp(-age / 1.8)
            if age > 0.2:
                # it comes out through the floor as ice, and what's left is raspberry
                rgb[low] += ((ice if age < 0.9 else drip) * 0.8 + c["frost"] * 0.9 * np.exp(-(age - 0.2) / 0.25)) * np.exp(-age / 1.8)

    # --- raspberry: drips fall faster and faster, then pool -------------------------------
    for one in st["drips"]:
        one[0] += beats
        if one[0] > 0:
            idx = st["column"][one[1]]
            place = 1.0 - 1.1 * one[0] ** 2
            over = y[idx] - place
            rgb[idx] = np.where(((over > -0.08) & (over < 0.14 + 0.45 * one[0]))[:, None], drip * 1.1, rgb[idx])
            if place < -1:
                st["pool"][one[1]] = min(1.0, st["pool"][one[1]] + 0.4)
                one[0] = -99
    st["drips"] = [one for one in st["drips"] if one[0] > -50][-14:]
    st["pool"] *= np.exp(-beats / (9 if scene == 3 else 4))
    for k in range(4):
        if st["pool"][k] > 0.05:
            wide = st["pool"][k] * (1.05 if scene == 3 else 0.7)
            gap = st["foot"][k]
            rgb += drip * ((gap < wide) * (0.60 + 0.5 * (gap > wide - 0.07)))[:, None]
    rgb *= s.light

    # --- the tune grows the fern -----------------------------------------------------------
    if h.note:
        st["goal"] = min(0.8 if cold else 1.9, st["goal"] + 0.13)
        st["tip"] = 1.0
    st["tip"] *= np.exp(-beats / 0.5)
    st["goal"] *= np.exp(-beats / 60)
    st["grow"] += (st["goal"] - st["grow"]) * (1 - np.exp(-beats / 0.25))
    behind = st["grow"] - st["rag"]
    grown = st["fern"] & (behind > 0)
    fresh = grown & (behind < 0.28)
    dim = 0.20 if cold else 0.50
    rgb += (c["glass"] * 0.6 + c["frost"] * 0.4) * (grown * dim * alive * (0.7 + 0.3 * st["grain"]) * s.hero_light)[:, None]
    rgb += c["frost"] * (fresh * (0.25 + 0.95 * max(st["tip"], 0.7 * h.level * h.on)) * alive * s.hero_light)[:, None]
