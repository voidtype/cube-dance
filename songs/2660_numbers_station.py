"""A numbers station at midnight, read once and burnt. An amber needle creeps along the dial, the top edge in
front, through grey fuzz. When the voice is there it settles on her and the fuzz clears. She reads five figures:
each goes up as a stack of cold mint blocks, on the four posts and along the bottom in front, is held for a
breath, then written over by the next five, while a red pencil ticks in the bottom corners. Kicks send out radio rings from the needle.

The drop burns the page. A hard orange line eats through the stacks and every drum hit drives it further, with
sparks flying off five at a time and embers left behind it. When it's through, the far side flares, five new
figures slam up and it burns again from another side. The needle is left sweeping an empty dial. The second time
the paper burns with two fronts, one chasing the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Numbers", "artist": "John B", "bpm": 173.97, "seconds": 401}
SWATCHES = {"mint": "#66ffc8", "amber": "#ffa310", "fuzz": "#7d8a94", "pencil": "#ff1028", "fire": "#ff5200",
            "ember": "#d42000", "white": "#fff1cf"}
CODES = [(3, 9, 5, 4, 4), (7, 2, 8, 6, 5), (5, 5, 9, 1, 7), (8, 6, 3, 9, 2), (4, 7, 7, 3, 8), (9, 4, 6, 8, 5)]


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    up = (y / 2.6 + 0.5).astype(np.float32)
    stack = np.full(cube.n, 5)
    post = (np.abs(x) > 0.9) & (np.abs(z) > 0.9)
    for k, (right, near) in enumerate(((0, 1), (0, 0), (1, 0), (1, 1))):
        stack[post & ((x > 0) == right) & ((z > 0) == near)] = (0, 1, 3, 4)[k]
    stack[(y < -0.9) & (z > 0.9) & (np.abs(x) < 0.95)] = 2
    along = np.where(stack == 2, (x + 0.95) / 1.9, up) * 9
    ragged = 0.05 * np.sin(11 * at.lane * 6 + 9 * z) + 0.05 * (at.lane - 0.5)
    ways = [up, 0.5 * up + 0.5 * (x / 2.6 + 0.5), 1 - up, 0.5 * up + 0.5 * (0.5 - x / 2.6)]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "x": x, "up": up, "stack": stack, "row": np.floor(along), "block": along % 1.0 < 0.72,
            "dial": (y > 0.9) & (z > 0.9), "tick": (x * 5.2 % 1.0) < 0.16, "ways": [(w + ragged).astype(np.float32) for w in ways],
            "pencil": [(at.gaps[:, k] < 0.15) for k in (1, 5)], "scrawl": (at.grain * 7).astype(int),
            "shown": np.zeros(6), "code": 0, "count": 0, "wait": 0.0, "needle": -0.8, "drift": 0.0, "tuned": 0.0,
            "rings": [], "scratch": 0.0, "nib": 0, "wild": False, "line": 0.0, "goal": 0.0, "page": 0,
            "sparks": [], "flare": 9.0, "typed": 9.0, "hiss": 0.0, "sweep": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, up = s.ear, f.dt / s.span, st["up"]
    if f.discontinuity:
        st["rings"], st["sparks"], st["count"], st["wait"], st["wild"] = [], [], 0, 0.0, False
        st["shown"][:] = 0
    wild = s.since < 20 or s.storm > (0.6 if st["wild"] else 0.75)
    if wild != st["wild"] or s.drop:
        st["wild"], st["count"], st["wait"], st["line"], st["goal"] = wild, 0, 0.0, 0.0, 0.05
        st["shown"][:] = 0
        st["typed"], st["flare"], st["rings"], st["sparks"] = 0.0, 9.0, [], []
        st["code"] += 1
    code = np.array(CODES[st["code"] % len(CODES)] + (0,), float)
    st["scratch"] *= np.exp(-beats / 0.7)
    st["hiss"] += beats * 4
    st["wait"] += beats

    if not wild:
        # She reads: a figure for each word she's heard to say, or one every other beat
        n = st["count"]
        if n < 5 and (h.note and st["wait"] > 0.7 or ear.beat and st["wait"] > 1.7):
            st["count"], st["wait"], st["scratch"] = n + 1, 0.0, 1.0
            st["nib"] = n % 2
        elif n == 5 and st["wait"] > 4:
            st["count"], st["wait"], st["code"] = 0, 0.0, st["code"] + 1
        n = st["count"]
        code = np.array(CODES[st["code"] % len(CODES)] + (0,), float)
        last = np.array(CODES[(st["code"] - 1) % len(CODES)] + (0,), float)
        goal = np.where(np.arange(6) < n, code, last)  # each new figure is written over an old one
        st["shown"] += (goal - st["shown"]) * (1 - np.exp(-beats / 0.22))
        fill = st["row"] + 0.5 < st["shown"][st["stack"]]
        newest = st["stack"] == (n - 1 if n < 5 else 9)
        level = np.where(st["stack"] < n, 0.42 + 0.25 * ear.thump * s.drive, 0.115) + (0.35 if n == 5 else 0) + 0.45 * newest * np.exp(-st["wait"])
        rgb += (fill * st["block"] * level)[:, None] * c["mint"]
        # Radio rings from the needle on the kicks
        if ear.kick and s.drive > 0.3:
            st["rings"].append([st["needle"], 0.0])
        for ring in st["rings"]:
            ring[1] += beats
            gap = np.sqrt(np.square(st["xyz"] - np.array([ring[0] * 1.2, 1.2, 1.2], np.float32)).sum(axis=1))
            on = np.abs(gap - 1.9 * ring[1]) < 0.13
            rgb[on & ~fill] += c["fuzz"] * (0.85 * max(0, 1 - ring[1] / 2.2))
        st["rings"] = [r for r in st["rings"] if r[1] < 2.2][-4:]
        # The needle feels its way along and slips off her again
        st["drift"] += beats * 0.13
        found = h.held > 0.25 or h.level > 0.6
        st["tuned"] += (found - st["tuned"]) * (1 - np.exp(-beats / (0.5 if found else 2.0)))
        away = 0.85 * np.sin(st["drift"]) + 0.12 * np.sin(st["drift"] * 7.3)
        st["needle"] += (away * (1 - st["tuned"]) + 0.3 * st["tuned"] - st["needle"]) * (1 - np.exp(-beats / 0.8))
        noise = (np.sin(g.grain * 700 + st["hiss"] * (0.5 + g.lane)) > 0.35 + 0.6 * st["tuned"])
        rgb += (st["dial"] * noise * (0.28 + 0.4 * ear.air))[:, None] * c["fuzz"]
        halo = 0.10 + 0.32 * st["tuned"] * h.level
    else:
        hit = ear.kick or ear.snap
        if s.drop:
            hit = True
        if hit:
            st["goal"] = min(1.25, max(st["goal"], st["line"]) + 0.16)
            st["sparks"].append([st["line"], 0.0])
        st["goal"] += beats * 0.03
        st["line"] += (st["goal"] - st["line"]) * (1 - np.exp(-beats / 0.18))
        st["flare"] += beats
        st["typed"] += beats
        if st["line"] > 1.08:  # burnt through: a new page, lit from another side
            st["line"], st["goal"], st["flare"], st["typed"] = 0.0, 0.05, 0.0, 0.0
            st["page"] += 1
            st["code"] += 1
            st["sparks"] = []
            code = np.array(CODES[st["code"] % len(CODES)] + (0,), float)
        way = st["ways"][(st["page"] % 2 + s.scene) % 4]
        line = st["line"]
        fresh = float(np.exp(-st["typed"] / 0.7))
        ahead = way > line
        fill = st["row"] < np.minimum(code + 1, 9)[st["stack"]]
        fill &= st["stack"] < 5
        rgb += (ahead & fill & st["block"])[:, None] * (c["mint"] * 0.72 + (c["white"] - c["mint"] * 0.72) * 0.6 * fresh)
        behind = line - way
        crackle = np.sin(g.grain * 900 + st["hiss"] * 0.7) > 0.35
        rgb += ((behind > 0) * crackle * np.clip(1 - behind / 0.55, 0, 1) * (0.55 + 0.45 * ear.thump))[:, None] * c["ember"]
        for k, off in enumerate((0.0, 0.42) if s.drops > 1 else (0.0,)):
            edge = np.abs(behind - off) < 0.045 + 0.03 * ear.thump
            rgb[edge] = c["fire"] if not k else c["amber"] * 0.8
            rgb[np.abs(behind - off - 0.012) < 0.012] = c["white"]
        # Five sparks at a time, blown off up ahead of the fire
        for spark in st["sparks"]:
            spark[1] += beats
            k = way - spark[0] - 0.5 * spark[1] + 0.12 * g.lane
            on = (k > 0) & (k < 0.5) & (k * 10 % 1.0 < 0.3)
            rgb[on] = np.maximum(rgb[on], c["amber"] * max(0, 1 - spark[1] / 1.6))
        st["sparks"] = [v for v in st["sparks"] if v[1] < 1.6][-3:]
        flare = float(np.exp(-st["flare"] / 0.6))
        if flare > 0.05:
            last = st["ways"][((st["page"] - 1) % 2 + s.scene) % 4]
            rgb[last > 0.9] += c["fire"] * flare
        if ear.snap:
            st["scratch"], st["nib"] = 1.0, 1 - st["nib"]
        # An empty dial, end to end every two beats and shoved by the bass
        st["sweep"] += beats * 0.25
        st["needle"] = 0.95 * float(np.sin(2 * np.pi * st["sweep"]))
        rgb[st["dial"]] *= 0.35
        rgb[st["dial"] & st["tick"]] += c["amber"] * (0.3 + 0.4 * ear.rumble)
        halo = 0.13 + 0.12 * ear.thump
    if st["scratch"] > 0.05:
        nib = st["pencil"][st["nib"]] & ((st["scrawl"] + int(st["hiss"])) % 7 < 5)
        rgb[nib] = c["pencil"] * st["scratch"]
    rgb *= s.light
    near = np.abs(st["x"] / 1.3 - st["needle"])
    glow = st["dial"] * np.clip((halo - near) / 0.03, 0, 1)
    rgb *= (1 - glow)[:, None]
    rgb += (glow * s.hero_light * (0.75 + 0.25 * h.level))[:, None] * c["amber"]
    rgb[st["dial"] & (near < 0.03)] = c["white"] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
