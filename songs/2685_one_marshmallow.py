"""One marshmallow now, or two if you can sit still. A powder-pink pillow sits on a white table line, the bottom
edge in front. A pair of big brown eyes comes up the front posts, looks at the door, a warm crack of light on the
right that jumps on the snare, and looks at the pillow. A finger creeps in from the left, pokes it, it dents and
swells back, and the finger shoots home. The pillow gets bigger with every bar and the table fades away.

The drop is the bite. The pillow puffs up to fill the whole front, each snare takes a neat round bite with tooth
marks out of it, each kick puffs what's left, and after four it swells back whole. Icing sugar falls slowly
everywhere else. In every other scene the eyes are back, watching each bite. Later on it's been toasted.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Want It", "artist": "Pola & Bryson/IYAMAH", "bpm": 174.0, "seconds": 204}
SWATCHES = {"pink": "#ff5c9c", "sugar": "#fff2f4", "brown": "#6e2404", "finger": "#ff8a42", "door": "#ffc46a",
            "toast": "#e06a08", "goo": "#ffc2dc"}
BITES = [(1.15, 1.1), (-1.2, -0.2), (0.35, -1.2), (-0.7, 1.2), (1.2, -0.6), (-1.15, 1.1), (0.2, 1.2), (-1.1, -1.1)]


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    away = []  # how far each light is from each bite, teeth and all
    for bx, by in BITES:
        teeth = 0.05 * np.cos(12 * np.arctan2(y - by, x - bx))
        away.append((np.hypot(x - bx, y - by), 1 + teeth))
    return {"away": away, "hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "front": z > 0.9, "table": (y < -0.9) & (z > -0.3), "fall": at.lane * 7 + at.grain * 0.03,
            "wild": False, "size": 0.0, "puff": 0.0, "puffing": 0.0, "eyes": 0.0, "look": np.array([0.0, 0.0]),
            "crawl": 0.0, "dent": 0.0, "bites": [], "next": 0, "snow": 0.0, "blink": 0.0, "lick": 9.0, "door": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, front = st["x"], st["y"], st["front"]
    if f.discontinuity:
        st["bites"], st["wild"], st["size"], st["eyes"] = [], False, 0.0, 0.0
    wild = s.since < 20 or s.storm > (0.6 if st["wild"] else 0.75)
    if wild != st["wild"] or s.drop:
        st["wild"], st["bites"], st["crawl"] = wild, [], 0.0
        if not wild:
            st["size"], st["eyes"] = 0.15, 0.0
        else:
            st["bites"], st["lick"], st["next"] = [[0, 0.0]], 0.0, 1
    # A soft spring: every kick puffs it up
    if ear.kick:
        st["puffing"] += 1.6 * (0.4 + 0.6 * s.drive)
    st["puffing"] += (-9 * st["puff"] - 3.2 * st["puffing"]) * min(beats, 0.2)
    st["puff"] += st["puffing"] * min(beats, 0.2)
    puff = float(np.clip(st["puff"], -0.3, 0.6))
    st["snow"] += beats
    st["lick"] += beats
    st["dent"] *= np.exp(-beats / 0.5)
    st["door"] = 1.0 if ear.snap else st["door"] * np.exp(-beats / 0.8)
    st["blink"] = (st["blink"] + beats) % 13

    if not wild:
        st["size"] = min(1.0, st["size"] + beats / 72 * (0.4 + 0.6 * s.drive))
        st["eyes"] = min(1.0, st["eyes"] + beats / 14)
        size = st["size"]
        # The table, thinner and darker as the wanting grows
        dark = 1 - 0.75 * size
        rgb[st["table"]] += c["sugar"] * (0.34 * dark)
        # The door's crack of light on the right
        rgb[front & (x > 1.0 + 0.12 * (1 - st["door"])) & (np.abs(y) < 0.85)] += c["door"] * (0.16 + 0.6 * st["door"] * s.drive)
        wide = 0.42 + 0.95 * size + 0.35 * puff * (0.4 + size)
        tall = 0.45 + 1.9 * size + 0.8 * puff * (0.3 + size)
        left = wide - 0.4 * st["dent"]
        reach = np.where(x < 0, left, wide)
        dome = np.power(np.abs(x) / reach, 3) + np.power(np.clip(y + 1.3, 0, 3) / tall, 3)
        pillow = front * np.clip((1 - dome) * 9, 0, 1)
        shine = 0.62 + 0.25 * np.clip((y + 1.3) / tall, 0, 1) + 0.25 * h.level + 0.2 * ear.thump * s.drive
        # Its pink falls on the sides of the room, a ripple per kick
        blush = (np.sin(7 * st["z"] + 5 * st["snow"]) > 0.35) & ~front & (y < -0.9)
        rgb[blush] = c["pink"] * (0.15 + 0.5 * ear.thump * s.drive)
        blush = (np.sin(7 * st["z"] + 5 * st["snow"]) > 0.6) & ~front & (y > 0.9) & (st["z"] > -0.6)
        rgb[blush] += c["pink"] * (0.45 * size * ear.thump)
        # The finger: creeps for six beats, pokes, runs away
        was, st["crawl"] = st["crawl"], (st["crawl"] + beats) % 8
        t = st["crawl"]
        if was < 6 <= t:
            st["dent"] = 1.0
        inch = np.floor(t * 1.5) / 9 + 0.111 * min(1.0, (t * 1.5 % 1.0) * 3)
        way = min(1.0, inch) if t < 6 else 1 if t < 6.4 else max(0.0, 1 - (t - 6.4) * 3)
        edge = -left + 0.05
        if edge > -1.2:  # along the table
            tip = -1.35 + (edge + 1.35) * way
            finger = front & (y < -0.9) & (x < tip)
        else:  # it's too big now, so down the left post from the top
            top = -1.3 + tall * 0.75
            finger = front & (x < -0.9) & (y > 1.3 - (1.3 - top) * way) & (y < 0.8)
        rgb *= (1 - pillow)[:, None]
        rgb *= s.light
        rgb += (pillow * shine * s.hero_light)[:, None] * c["pink"]
        rgb[finger] = c["finger"] * (0.8 * s.light)
        goal = np.array([0.11, 0.02]) if t < 3 else np.array([0.0, -0.13])
        show, high = 1.0, -0.75 + 1.92 * st["eyes"] ** 0.6
    else:
        if ear.snap and st["lick"] > 0.4:
            if len(st["bites"]) < 4:
                st["next"] += 1
                st["bites"].append([st["next"] * (1 if s.drops % 2 else 3) % len(BITES), 0.0])
            else:  # all gone, so here comes the second one
                st["bites"], st["puffing"] = [], st["puffing"] + 2.5
            st["lick"] = 0.0
        whole = np.power(np.abs(x) / (1.5 + 0.25 * puff), 6) + np.power(np.abs(y) / (1.5 + 0.25 * puff), 6)
        body = front & (whole < 1)
        rim = np.full(len(x), 9.0, np.float32)
        for bite in st["bites"]:
            bite[1] += beats
            far, teeth = st["away"][bite[0]]
            r = (0.95 - 0.22 * puff) * min(1.0, 0.4 + bite[1] * 5)
            gap = far - r * teeth
            np.minimum(rim, gap, out=rim)
        body &= rim > 0
        soft = 0.55 + 0.22 * np.sin(2.2 * y + 1.4 * x - 1.6 * st["snow"]) + 0.35 * ear.thump
        toasted = s.drops > 2 or s.scene % 4 == 3
        rgb += (body * soft)[:, None] * c["pink"]
        if toasted:
            brown = body & (np.sin(5 * x + 2 * y) + np.sin(4 * y - 3 * x) > 0.5)
            rgb[brown] = c["toast"] * (0.65 + 0.35 * ear.thump)
        goo = body & (rim < 0.13)
        rgb[goo] = c["goo"] * (0.75 + 0.25 * np.exp(-st["lick"]))
        # Icing sugar, slow and guilty
        flake = ((y * 1.6 + st["snow"] * 0.45 + st["fall"]) % 1.0 < 0.13) & g.post
        settled = (np.sin(g.grain * 800 + st["snow"] * 0.6) > 0.72 - 0.25 * ear.air) & ~g.post
        rgb[(flake | settled) & ~body] = c["sugar"] * (0.6 + 0.3 * ear.crack)
        rgb *= s.light
        bx, by = BITES[st["bites"][-1][0]] if st["bites"] else (0, -1)
        goal = np.array([0.1 * np.sign(bx), 0.08 * np.sign(by)])
        show, high = float(s.scene % 2), 1.17
    # Two big brown eyes
    if show:
        st["look"] += (goal - st["look"]) * (1 - np.exp(-beats / 0.25))
        lid = 0.36 * (1 - np.exp(-np.square((st["blink"] - 12) / 0.3)))
        for side in (-1.17, 1.17):
            dx, dy = x - side, y - high
            eye = front & (np.hypot(dx, dy) < 0.36) & (np.abs(dy) < lid)
            iris = np.hypot(dx - st["look"][0], dy - st["look"][1]) < 0.215 + 0.03 * h.level
            rgb[eye] = c["sugar"] * (0.85 * s.hero_light)
            rgb[eye & iris] = c["brown"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
