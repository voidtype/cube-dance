"""Seven bridges and one Sunday walk that can't be done. Seven cream plank bridges cross slate-green water.
A tangerine dot sets off, and each bridge goes out behind it and lets the water in. Six crossed, the last one
winks at him from the wrong bank, all seven come back and he tries another way, quicker.

The drop is him giving up on walking and inventing a new maths: the water drains to black, the four islands in
front shrink to burning knots, and the bridges are elastic. On every kick some ping loose at one end, snap back
into a knot and fling out along another side, still twanging. In every other scene they all fire from one knot
at once, and the snare throws them somewhere else. The voice burns in the dot, then in the knots.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Problems - Whenuknow Remix", "artist": "Mat Zo, OLAN, Whenuknow", "bpm": 128.0, "seconds": 239}
SWATCHES = {"cream": "#ffe2a8", "tangerine": "#ff6a00", "slate": "#1a8272", "ember": "#ff3200", "chalk": "#fff4dc"}

# Corners: 4 is right, 2 is up, 1 is the crowd's side. Four of these meet an odd number of bridges, so it can't be walked.
BRIDGES = [(1, 3), (3, 7), (5, 7), (1, 5), (2, 3), (6, 7), (0, 2)]
WALKS = [(6, 7, 5, 1, 3, 2, 0), (0, 2, 3, 1, 5, 7, 3), (0, 2, 3, 7, 5, 1, 3)]
FRONT = (1, 3, 5, 7)


def setup(cube):
    at = Place(cube)
    which = {}
    for k, (a, b) in enumerate(BRIDGES):
        which[(a, b)] = which[(b, a)] = k
    ways = {(a, a ^ d): cube.route(a, a ^ d) for a in range(8) for d in (1, 2, 4)}
    owner = np.full(cube.n, -1)
    for k, (a, b) in enumerate(BRIDGES):
        i, p = ways[(a, b)]
        owner[i[(p > 0.13) & (p < 0.87)]] = k
    x, y, z = cube.xyz.T
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": at, "which": which, "ways": ways,
            "owner": owner, "rng": cube.rng, "up": np.ones(8), "walk": 0, "leg": 0.0, "tries": 0, "wild": False,
            "swell": (2.1 * x + 1.3 * z + 1.7 * y).astype(np.float32), "chop": (1.6 * z - 2.4 * x + 1.1 * y).astype(np.float32),
            "flow": 0.0, "home": np.array([1, 3, 7, 5, 3, 7, 1]), "far": np.array([3, 7, 5, 1, 2, 6, 5]),
            "was": np.array([3, 7, 5, 1, 2, 6, 5]), "old": np.array([1, 3, 7, 5, 3, 7, 1]),
            "ping": np.full(7, 9.0), "turn": 0, "knots": np.zeros(4),
            "knot": [np.clip(1.6 - at.gaps[:, c] / 0.11, 0, 1).astype(np.float32) for c in FRONT]}


def fling(st, who, home=None):
    """These elastics let go at one end and fly out along another side."""
    for i in who:
        st["old"][i], st["was"][i] = st["home"][i], st["far"][i]
        if home is None:
            a = int(st["far"][i])  # swap which end holds on
            if i < 5 and a not in FRONT:
                a = int(st["home"][i])
        else:
            a = home
        if i < 5:  # these stay on the crowd's side
            ways = [d for d in (2, 4) if a ^ d != st["home"][i]] or [2]
            b = a ^ (ways[int(st["rng"].integers(len(ways)))] if home is None else (2, 4)[i % 2])
        else:
            b = a ^ (1 if home is not None or a in FRONT else 2)
        # He's pulled from the end that stayed fixed
        st["was"][i], st["old"][i] = (st["old"][i], a) if a == st["was"][i] else (st["was"][i], st["old"][i])
        st["home"][i], st["far"][i], st["ping"][i] = a, b, 0.0
        if a in FRONT:
            st["knots"][FRONT.index(a)] = 1.0


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["leg"], st["wild"] = 0.0, False
        st["up"][:] = 1
    st["wild"] = wild = s.since < 20 or s.storm > (0.6 if st["wild"] else 0.75)
    st["ping"] += beats
    st["knots"] *= np.exp(-beats / 0.6)
    st["flow"] += beats * (0.5 + 0.8 * s.drive)

    if not wild:
        # The walk: six bridges, two beats stuck, two beats while they all come back
        loud = s.drive > 0.6
        st["leg"] += beats * (1.0 if loud else 0.5)
        if st["leg"] >= 8:
            st["leg"] %= 1.0
            st["walk"] = (st["walk"] + 1) % len(WALKS)
            st["tries"] += 1
        walk, leg = WALKS[st["walk"]], st["leg"]
        step, part = int(leg), leg % 1.0
        gone = {st["which"][(walk[i], walk[i + 1])] for i in range(min(step, 6))}
        goal = np.array([k not in gone or leg > 7 for k in range(7)] + [False], float)
        st["up"] += (goal - st["up"]) * (1 - np.exp(-beats / (0.10 if leg < 7 else 0.25)))
        there = st["up"][st["owner"]]
        water = np.sin(st["swell"] * 2 + st["flow"] * 1.7) + np.sin(st["chop"] * 2 - st["flow"] * 1.1)
        crest = np.clip((water - 0.45 + 0.7 * ear.thump * s.drive) * 5, 0, 1) * (1 - there)
        crest[g.gaps[:, 1::2].min(axis=1) < 0.13] = 0  # the islands are dark
        rgb += (crest * (0.7 + 0.3 * ear.thump))[:, None] * c["slate"]
        left = next(k for k in range(7) if k not in {st["which"][(walk[i], walk[i + 1])] for i in range(6)})
        for k, (a, b) in enumerate(BRIDGES):
            level = st["up"][k]
            if level < 0.02:
                continue
            i, p = st["ways"][(a, b)]
            plank = (p > 0.13) & (p < 0.87) & ((p * 14 - 0.4 * ear.thump * s.drive) % 1.0 > 0.32)
            if step < 6 and st["which"][(walk[step], walk[step + 1])] == k:
                plank &= (p > part) if walk[step] == a else (p < 1 - part)
            wink = 0.35 + 0.65 * (part < 0.5) if k == left and 6 <= leg < 7 else 1.0
            rgb[i] += (plank * level * wink * (0.42 + 0.4 * ear.thump * s.drive))[:, None] * c["cream"]
        rgb *= s.light
        # Him. The voice makes him bigger, and stuck he hops up and down on the bank.
        if step < 6:
            i, p = st["ways"][(walk[step], walk[step + 1])]
            stride = part + 0.02 * np.sin(part * 25)
        else:
            i, p = st["ways"][(walk[6], walk[6] ^ 4)]
            stride = 0.12 * abs(np.sin(part * 2 * np.pi)) if leg < 7 else 0.0
        big = 0.055 + 0.05 * h.level + 0.02 * ear.thump
        rgb[i] *= np.clip(np.abs(p - stride) / big - 1.1, 0, 1)[:, None]
        rgb[i] += (np.clip((1 - np.abs(p - stride) / big) * 4, 0, 1) * s.hero_light)[:, None] * c["tangerine"]
        return

    # A new maths
    if s.drop:
        fling(st, range(7), 1)
    elif s.scene % 2:  # all from one knot, somewhere else each hit
        if ear.kick or ear.snap and st["ping"].min() > 0.45:
            st["turn"] += 1
            fling(st, range(7), (1, 7, 3, 5)[st["turn"] % 4])
    elif ear.kick:
        st["turn"] += 1
        fling(st, [(st["turn"] * 2 + j) % 7 for j in range(4 if s.drops > 1 else 3)])
    elif ear.snap and st["ping"].min() > 0.3:
        fling(st, [(st["turn"] * 2 + 5) % 7, (st["turn"] * 2 + 3) % 7])
    for k in range(7):
        q = st["ping"][k]
        if q < 0.16:  # let go at the far end, snapping home
            i, p = st["ways"][(int(st["old"][k]), int(st["was"][k]))]
            on = (p < 1 - q / 0.16).astype(np.float32)
        else:  # flung out, a bit too far, then twanging
            i, p = st["ways"][(int(st["home"][k]), int(st["far"][k]))]
            q -= 0.16
            reach = 1 - np.exp(-7 * q) * np.cos(9 * q)
            twang = 0.5 + 0.5 * np.cos(2 * np.pi * (3 * p - 1.6 * q))
            on = np.clip((reach - p) * 25, 0, 1) * np.clip((twang - 0.55 * np.exp(-0.25 * q)) * 6, 0.06, 1)
        hot = float(np.exp(-st["ping"][k] / 0.45))
        tint = c["cream"] if k % 2 == 0 else c["tangerine"]
        rgb[i] += (on * (0.62 + 0.38 * hot))[:, None] * (tint + (c["chalk"] - tint) * 0.2 * hot)
    rgb *= s.light
    for j, ball in enumerate(st["knot"]):
        fire = max(0.45, st["knots"][j], h.level)
        rgb *= 1 - 0.8 * ball[:, None]
        rgb += (ball * fire * s.hero_light)[:, None] * (c["ember"] + (c["chalk"] - c["ember"]) * 0.75 * st["knots"][j])
    np.clip(rgb, 0, 1, out=rgb)
