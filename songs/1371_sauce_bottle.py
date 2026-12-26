"""A glass sauce bottle held upside down, for a track called Saus.

A slumped tomato-red mass clings to the roof and hangs lowest at the crowd's side. Each kick is a slap:
the mass wobbles, goes nowhere, and lets go of one mean drip down a front post. The snare is the hand on
the glass, a cream flash along the top. In the build it even creeps back up. The drop is the whole lot at
once: a fat gulp slams to the floor, splats up the posts and lies there heaving with the bass. After that
every kick is another gulp and every snare a splat, and mustard joins in: first in gulps of its own, then
as a line squeezed round the front, then swirled through the red.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Saus", "artist": "June Miller, Mefjus", "bpm": 172.01, "seconds": 290}
SWATCHES = {"tomato": "#ff1206", "paste": "#8a0500", "mustard": "#ffb000", "cream": "#fff0d0"}

FEET = ((-1.17, 1.17), (1.17, 1.17), (1.17, -1.17), (-1.17, -1.17))  # front left, front right, then the back


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    at = Place(cube)
    away = [np.hypot(x - a, z - b).astype(np.float32) for a, b in FEET]
    post = (np.abs(x) > 0.92) & (np.abs(z) > 0.92)
    return {
        "hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z,
        "lane": at.lane.astype(np.float32), "away": away, "post": post,
        "posts": [post & (d < 0.6) for d in away], "floor": y < -0.93, "roof": y > 0.93,
        "clock": (np.arctan2(x * np.where(z > 0, 1, -1), y) / TAU % 1.0).astype(np.float32),
        "lumps": (0.16 * np.sin(3.1 * x + 1.7 * z) + 0.10 * np.sin(5.3 * x - 2.9 * z + 1.0)).astype(np.float32),
        "falls": [], "slap": 9.0, "turn": 1.0, "hand": 0.0, "splat": 9.0, "spilt": False, "count": 0,
        "ooze": 0.0, "pool": 0.0, "line": 0.0,
    }


def drop_shape(st, age, columns, size):
    """One fall of sauce: a slug down the posts, then a splat up them and a puddle round their feet."""
    y = st["y"]
    head = 1.36 - 2.7 * min(1.0, age / 0.65) ** 1.7
    tail = 1.36 - 2.7 * min(1.0, max(0.0, age - 0.45 * size) / 0.65) ** 1.7
    lit = np.zeros(len(y), bool)
    down = age - 0.65
    for k in columns:
        lit |= st["posts"][k] & (y > head) & (y < tail + 0.12)
        if down > 0:
            jump = (0.25 + 1.75 * st["lane"]) * size * min(1.0, down / 0.2) * np.exp(-down / 0.9)
            lit |= st["posts"][k] & (y < -1.3 + jump)
            wide = (0.30 + 0.9 * size * min(1.0, down / 0.5)) * min(1.0, max(0.0, 2.4 - age) / 0.8)
            lit |= st["floor"] & (st["away"][k] < wide)
    return lit


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["falls"], st["spilt"], st["slap"], st["splat"] = [], False, 9.0, 9.0
    drive = s.drive
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    hold = min(1.0, max(0.0, s.togo / 8)) if s.togo < 8 else 1.0
    scene = (s.scene + s.drops - 1) % 4 if s.drops else 0
    st["slap"] += beats
    st["splat"] += beats
    st["hand"] *= np.exp(-beats / 0.35)
    st["ooze"] += beats * (0.06 + 0.22 * drive)
    st["line"] += beats / 4
    st["pool"] += (h.level * drive - st["pool"]) * (1 - np.exp(-beats / 0.15))
    for one in st["falls"]:
        one[0] += beats
    st["falls"] = [one for one in st["falls"] if one[0] < 2.4]
    if s.drop:
        st["spilt"], st["falls"] = True, [[0.0, (0, 1, 2, 3), 1.6, False]]
    elif s.calm > 12:
        st["spilt"] = False
    if ear.snap and drive > 0.3:
        st["hand"], st["splat"] = 1.0, 0.0
    if ear.kick and drive > 0.3 and s.since > 0.5:
        st["slap"], st["turn"] = 0.0, -st["turn"]
        st["count"] = n = st["count"] + 1
        if st["spilt"]:
            yellow = s.since > 7 and (n % 2 == 0 if scene == 3 else n % 4 == 0)
            st["falls"] = st["falls"][-3:] + [[0.0, (n % 2, 2 + n % 2), 1.0, yellow]]
        elif hold > 0.6:
            st["falls"] = st["falls"][-2:] + [[0.0, (n % 2,), 0.32, False]]

    red, yellow = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
    if not st["spilt"]:
        # --- it won't come out ------------------------------------------------------------
        jelly = np.exp(-st["slap"] / 1.1) * np.sin(TAU * st["slap"] * 1.3)
        slow = 0.10 * np.sin(TAU * st["ooze"] / 2 + 1.4 * x)
        sag = 0.62 + 0.30 * ear.rumble * drive + 0.25 * (1 - drive) * ear.voice
        edge = 1.22 - sag * (z + 0.45) * (0.35 + 0.65 * hold) + st["lumps"] + slow
        edge = edge - 0.42 * jelly * (0.55 + 0.45 * st["turn"] * x) * hold
        deep = y - edge
        gloss = np.sin(4.2 * x + 2.5 * y - TAU * st["ooze"]) > 0.15
        red = np.where(deep > 0, 0.10 + 0.60 * gloss + 0.55 * np.clip(1 - deep / 0.22, 0, 1), 0)
        red *= 0.55 + 0.25 * drive + 0.35 * np.exp(-st["slap"] / 0.6)
    else:
        # --- the whole lot -------------------------------------------------------------------
        tide = -1.12 + 0.75 * st["pool"] + 0.14 * np.sin(2.2 * x + 1.6 * z + TAU * st["ooze"] * 2)
        ripple = np.sin(5.5 * (x + 0.6 * z) + TAU * st["ooze"] * 3) > 0.25
        red = (y < tide) * (0.07 + 0.68 * ripple) * (0.55 + 0.45 * st["pool"])
        if ear.drive > 0.3:  # the snare throws it up all four posts, unevenly
            t = st["splat"]
            top = -1.2 + (0.5 + 1.9 * st["lane"]) * np.sin(np.pi * min(1.0, t / 1.1))
            blob = st["post"] & (np.abs(y - top) < 0.22) & (t < 1.1)
            red = np.maximum(red, blob * 0.95)
        if scene == 1 or scene == 2 and s.drops > 1:  # a line squeezed round the front and back squares
            behind = (st["line"] - st["clock"]) % 1.0
            snake = (behind < 0.42) & (np.abs(z) > 0.92)
            yellow = snake * (0.45 + 0.55 * np.clip(1 - behind / 0.1, 0, 1))
        elif scene == 2:  # swirled together, sliding down
            swirl = np.sin(2.6 * y + 1.8 * np.sin(1.7 * x + 1.1 * z + st["ooze"] * TAU) + TAU * st["ooze"] * 1.6)
            red = np.maximum(red, (swirl > 0.62) * 0.75)
            yellow = (swirl < -0.72) * 0.8

    for age, columns, size, is_yellow in st["falls"]:
        lit = drop_shape(st, age, columns, size) * (1.0 if age < 1.6 else (2.4 - age) / 0.8)
        if is_yellow:
            yellow = np.maximum(yellow, lit)
        else:
            red = np.maximum(red, lit)
    if s.since < 1.2:  # the gulp leaves the roof
        left = 1.0 - s.since / 1.2
        red = np.maximum(red, st["roof"] * (np.abs(x) > 1.35 * (1 - left)) * (z > -0.9))

    red = red * (yellow < 0.05)
    hot = np.clip(red, 0, 1)
    rgb += (c["paste"] * (0.9 * hot * (1 - hot))[:, None] + c["tomato"] * (hot * (0.35 + 0.65 * hot))[:, None]) * alive
    rgb += c["mustard"] * (yellow * alive)[:, None]
    if st["hand"] > 0.05:  # the hand on the glass
        glass = (y > 1.24) & (np.abs(x) < 0.35 + 1.1 * (1 - st["hand"]))
        rgb += c["cream"] * (glass * st["hand"] * (0.9 if not st["spilt"] else 0.6) * hold)[:, None]
    rgb *= (0.4 + 0.6 * hold) * max(s.light, 0.35 * s.hero_light)
