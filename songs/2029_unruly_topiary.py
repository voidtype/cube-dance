"""Topiary that's had enough. A hedge clipped to a strict cube: dead-straight bottle-green outer edges that
bristle with leaves on the kick. On every piano stab and beat a lime clump pops out of line, mostly on the front, a pink
flower in the middle, and silver shears close on one with the snare and drop the clippings. As the song goes on the
bulges come fatter and faster and the shears start to miss.
At the drop the shears lose. The blades fly apart, the straight lines are gone, and the hedge does its thing: a big
behind that swings cheek against cheek, a peacock whose fan of feathers snaps open on the piano, a fat teapot that rocks
over and pours. The snare shakes loose leaves off all of them. The second time they're in full pink flower."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place, turned, ball, donut, inside, skin
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Do Your Thing", "artist": "Basement Jaxx", "bpm": 124.89, "seconds": 259}
SWATCHES = {"bottle": "#0c9a46", "lime": "#a4f51a", "silver": "#e2ecff", "bloom": "#ff1f8f", "peacock": "#00a8e0",
            "tea": "#ffa61a"}
KNOBS = {"wild": Knob(1.0, 0.4, 1.6), "clippings": Knob(1.0, 0, 1.5)}
PADS = {"behind": Pad("fire", "bloom"), "peacock": Pad("fire", "peacock"), "teapot": Pad("fire", "tea"),
        "snip": Pad("fire", "silver")}
SHAPES = ("behind", "peacock", "teapot")


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    a = np.sort(np.abs(p), axis=1)
    depth = np.hypot(1.34 - a[:, 1], 1.34 - a[:, 2])               # how far in from the outermost edge of its beam
    fan = np.arctan2(p[:, 0], p[:, 1] + 1.45)                     # the peacock stands in the middle of the floor
    far = np.hypot(p[:, 0], p[:, 1] + 1.45)
    feather = np.abs((fan / 0.30 + 0.5) % 1.0 - 0.5)
    return {"hero": Hero("stab", 350, 2000), "score": Score(), "at": at, "p": p, "y": at.y.astype(np.float32),
            "depth": depth.astype(np.float32), "near": (p[:, 2] > -0.9).astype(np.float32), "front": np.where(p[:, 2] > 0.9, 1.0, 0.15).astype(np.float32), "arm": at.arm.astype(np.float32),
            "leaf": (0.45 + 0.55 * at.grain).astype(np.float32), "flower": at.grain > 0.90, "loose": at.grain > 0.80,
            "fan": np.abs(fan).astype(np.float32), "far": far.astype(np.float32), "feather": feather.astype(np.float32),
            "bumps": [], "snips": [], "falls": [], "shape": 0, "asked": None, "show": 9.0, "puff": 0.0, "jig": 0.0,
            "clock": 0.0, "beat": 0, "open": 0.0, "pour": 0.0, "since": 9.0, "glint": 0.0, "side": 0.0, "last": -1}


def gap(p, spot):
    d = p - spot
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def render(f, rgb):
    s, h, at, c = f.state, f.state["hero"], f.state["at"], f.colour
    sc = s["score"].follow(f, h)
    ear, beats, p, y, rng = sc.ear, f.dt / sc.span, s["p"], s["y"], f.cube.rng
    if f.discontinuity:
        s["bumps"], s["snips"], s["falls"], s["last"] = [], [], [], -1
    s["clock"] += beats
    s["since"] += beats
    s["show"] += beats
    s["beat"] += ear.beat
    stab = h.note and s["since"] > 0.2
    if stab:
        s["since"], s["puff"] = 0.0, 1.0
    s["puff"] *= np.exp(-beats / 0.45)
    if ear.snap:
        s["jig"] = 1.0
    s["jig"] *= np.exp(-beats / 0.35)
    for i, name in enumerate(SHAPES):
        if f.pad[name].pressed:
            s["asked"], s["shape"], s["show"] = 32.0, i, 0.0
    if s["asked"] is not None:
        s["asked"] -= beats
        if s["asked"] <= 0:
            s["asked"] = None
    wild = sc.storm > 0.5 and sc.drops > 0 or sc.since < 16 or s["asked"] is not None
    if wild and s["asked"] is None:
        turn = int(min(sc.since, 998) // 16) + (sc.drops - 1)     # a new one every four bars
        if turn != s["last"] or sc.drop:
            s["last"], s["shape"], s["show"] = turn, turn % 3, 0.0
    if sc.drop:
        s["bumps"] = []
        s["snips"] = [[-0.0, k, True] for k in ([-1.3, 0, 1.3], [1.3, 0, 1.3], [1.3, 0, -1.3], [-1.3, 0, -1.3])]
        s["falls"] = [[1.0, 0.0], [0.6, 0.0]]
    bloom = min(1.0, max(0, sc.drops - 1)) if wild else 0.0

    # --- the strict cube ------------------------------------------------------------------
    act = min(4, sc.opened // 48)                                 # the hedge gets bolder
    if not wild:
        s["glint"] = (s["glint"] + beats / 8) % 1.0
        sweep = (at.x + y * 0.6 + at.z * 0.3) / 1.9 - (2.4 * s["glint"] - 1.2)
        neat = (s["depth"] < 0.13) * s["front"]                   # the clipped outer line
        bristle = (s["depth"] < 0.13 + 0.42 * ear.thump * sc.drive) * (s["leaf"] > 0.62) * s["front"]
        rgb += c["bottle"] * (neat * (0.55 + 0.45 * ear.thump * sc.drive) + bristle * 0.5)[:, None]
        rgb += c["silver"] * (0.5 * neat * np.clip(1 - np.abs(sweep) * 14, 0, 1))[:, None]

    # --- leaves out of line, and the shears --------------------------------------------------
    bumps = s["bumps"]
    if not wild:
        if stab or ear.beat and (sc.drive > 0.5 or not bumps):
            if len(bumps) < min(6, 4 + act):
                axis = int(rng.integers(3))
                spot = np.where(rng.random(3) > 0.5, 1.27, -1.27)
                if rng.random() < 0.75:                           # mostly where the crowd is
                    axis, spot[2] = int(rng.integers(2)), 1.27
                spot[axis] = rng.uniform(-0.9, 0.9)
                bumps.append([0.0, spot.astype(np.float32), axis, 0.42 + 0.07 * act + 0.12 * rng.random(), False])
        if (ear.snap or f.pad["snip"].pressed) and not any(q[0] < 0.7 and not q[2] for q in s["snips"]):
            ripe = [b for b in bumps if b[0] > 0.9 and not b[4]]
            if ripe:
                b = ripe[0]
                missed = act > 1 and rng.random() < 0.12 * act
                s["snips"].append([0.0, b[1] + (np.eye(3)[b[2]] * 0.55 if missed else 0), False, b[2]])
                if not missed:
                    b[4] = True
    for b in bumps:
        b[0] += beats
        if b[4] and len(b) == 5:
            b.append(0.0)
        if b[4]:
            b[5] += beats
    for b in list(bumps):
        if b[4] and b[5] > 0.45:
            s["falls"].append([float(b[1][1]) / 1.3, 0.0])
            bumps.remove(b)
        elif b[0] > 14 or wild:
            bumps.remove(b)
    clumps = np.zeros(at.n, np.float32)
    pink = np.zeros(at.n, np.float32)
    for b in bumps:
        t = b[0]
        r = b[3] * (1 - np.exp(-t * 5) * np.cos(t * 9)) * (1 + 0.10 * s["puff"] + 0.10 * ear.thump) * f.knob["wild"]
        d = p - b[1]
        d = np.einsum("ij,ij->i", d, d)
        near = np.flatnonzero(d < (r + 0.04) ** 2)
        d = np.sqrt(d[near])
        clumps[near] = np.maximum(clumps[near], np.clip((r - d) * 30, 0, 1) * (0.7 + 0.3 * np.exp(-t)))
        pink[near] = np.maximum(pink[near], np.clip((0.42 * r - d) * 30, 0, 1))

    # --- doing its thing ----------------------------------------------------------------------
    other = None
    if wild:
        grow = 1 - np.exp(-s["show"] * 3.2) * np.cos(s["show"] * 6.5)
        name = SHAPES[s["shape"]]
        push = (0.10 * s["puff"] + 0.05 * ear.thump) * f.knob["wild"]
        if name == "behind":
            s["side"] += ((1 if s["beat"] % 2 else -1) - s["side"]) * (1 - np.exp(-beats / 0.16))
            swing, jig = s["side"], 0.09 * s["jig"] * np.sin(s["clock"] * 2 * np.pi * 4)
            q = np.stack((np.abs(p[:, 0] - 0.22 * swing), p[:, 1], np.abs(p[:, 2])), 1)   # one on the front, one on the back
            sign = np.where(p[:, 0] > 0.22 * swing, 1.0, -1.0)
            rise = p[:, 1] + 0.42 - sign * (0.26 * swing + jig)
            r = np.sqrt(np.square(q[:, 0] - 0.86) + np.square(rise) + np.square(q[:, 2] - 1.25))
            d = r - (1.04 + push) * grow
            clumps = np.clip(-d * 30, 0, 1) * (0.72 + 0.28 * s["leaf"])
            pink = np.maximum(np.clip((0.42 + push - r) * 25, 0, 1), skin(d, 0.09) * 0.9)
        elif name == "peacock":
            if stab:
                s["open"] = min(1.75, s["open"] + 0.45)
            s["open"] = max(0.80, s["open"] - beats * 0.30) if s["show"] > 0.05 else 0.1
            width = 0.33 + 0.07 * s["puff"]
            shake = np.abs(s["feather"] + 0.05 * s["jig"] * np.sin(s["clock"] * 40))
            fan = (s["fan"] < s["open"]) * (shake < width) * (s["far"] > 1.45)
            eye = np.abs((s["far"] - 0.35 * s["clock"]) / 0.62 % 1.0 - 0.5) * 0.62      # eyes run out along the feathers
            other = c["peacock"], fan * (0.70 + 0.30 * ear.thump) * np.clip(grow, 0, 1)
            pink = fan * (eye < 0.10)
            clumps = np.maximum(fan * (eye < 0.15) * 0.9, np.clip((0.62 + push - gap(p, np.array([0, -1.3, 1.3], np.float32))) * 30, 0, 1))
        else:
            tip = 0.42 * np.sin(s["clock"] * np.pi / 4)
            q = turned(p, roll=tip)
            belly = ball(q * np.array([1, 1.15, 1], np.float32) + np.array([0, 0.48, 0], np.float32), (1.92 + 0.35 * push) * min(1.03, 0.9 + 0.1 * grow))
            handle = donut(turned(p, roll=tip + np.pi / 2, at=(-1.25, -0.1, 0.0)), 1.25, 0.10)
            lid = np.abs(q[:, 1] - 0.66 - 0.12 * s["puff"]) - 0.07
            body = np.maximum(belly, q[:, 1] - 0.45)
            clumps = np.maximum(inside(body) * (0.6 + 0.4 * s["leaf"]), inside(handle))
            pink = np.maximum(inside(lid), skin(belly, 0.06) * (q[:, 1] < 0.45))
            s["pour"] = np.clip(s["pour"] + beats * (1.6 if tip < -0.15 else -1.2), 0, 1)
            reach = 1.15 - 2.5 * s["pour"]                       # tea down the spout side
            tea = (p[:, 0] > 1.0) * (s["arm"] < 0.42) * (y > reach) * (np.abs(((y + s["clock"] * 1.3) * 3) % 1 - 0.5) > 0.14)
            other = c["tea"], tea * (s["pour"] > 0.02) * 1.0
        if name != "behind":                                      # these two face the crowd
            clumps, pink = clumps * s["near"], pink * s["near"]
            other = other[0], other[1] * s["near"]
        flowers = s["flower"] * (clumps > 0.3) * bloom
        pink = np.maximum(pink, flowers)
        if bloom:                                                # flowered over: the leaves turn pink from the ends
            pink = np.maximum(pink, clumps * (s["leaf"] > 0.70) * bloom)
    green = clumps * (1 - pink)
    if other is not None:
        rgb += other[0] * (other[1] * (1 - np.clip(clumps + pink, 0, 1)))[:, None]
    lively = np.clip(0.60 + 0.40 * max(s["puff"], 0.6 * ear.thump), 0, 1)
    keep = 1 - np.clip(clumps, 0, 1)
    rgb *= keep[:, None]
    rgb += c["lime"] * (green * s["leaf"] * lively)[:, None] + c["bloom"] * (pink * lively)[:, None]

    # --- loose clippings, off the shears or shaken off by the snare -------------------------------
    if ear.snap and wild and sc.light > 0.5:
        s["falls"] = s["falls"][-1:] + [[1.05 if s["shape"] else 0.1, 0.0]]
    for one in s["falls"]:
        one[1] += beats
        front = one[0] - 0.35 * one[1] - 0.55 * one[1] ** 2
        bit = s["loose"] * np.clip((0.10 + 0.10 * one[1] - np.abs(y - front)) * 20, 0, 1) * (keep > 0.5)
        rgb += c["lime"] * (bit * 0.75 * f.knob["clippings"])[:, None]
    s["falls"] = [one for one in s["falls"] if one[1] < 1.8]
    rgb *= sc.light

    # --- silver -------------------------------------------------------------------------------------
    blades = np.zeros(at.n, np.float32)
    for q in s["snips"]:
        q[0] += beats
        t = q[0]
        if q[2]:                                                # beaten: thrown apart up and down the posts
            d = gap(p[:, ::2], np.array([q[1][0], q[1][2]], np.float32))
            np.maximum(blades, (d < 0.6) * np.clip(1.5 - np.abs(np.abs(p[:, 1]) - 1.5 * t) / 0.10, 0, 1), out=blades)
            continue
        spot, axis = q[1], q[3]
        wide = 0.62 * max(0.0, 1 - (t / 0.45) ** 2) if t < 0.45 else 0.0
        d = p - spot.astype(np.float32)
        along = np.abs(d[:, axis])
        rest = np.sqrt(np.maximum(np.einsum("ij,ij->i", d, d) - along * along, 0))
        reach = wide * (1.25 - rest) / 1.25 + 0.02
        cut = np.clip(1.6 - np.abs(along - reach) / 0.055, 0, 1) * (rest < 1.2)
        np.maximum(blades, cut * np.clip((1.1 - t) * 2.5, 0, 1), out=blades)
    s["snips"] = [q for q in s["snips"] if q[0] < 1.1]
    rgb *= (1 - blades)[:, None]
    rgb += c["silver"] * (blades * sc.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("snip", c["silver"], 0.3 + 0.7 * s["puff"])
