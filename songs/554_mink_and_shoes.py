"""A dark mink coat hangs on the frame. A slow hand of light strokes it: behind the hand the fur lies flat,
chocolate and glossy, in front of it it's ruffled into dull tufts, and it stands up again if it's left alone.
Two patent red heels walk along the floor in front, a step to every kick. On the drop the coat is shrugged off
down the posts and lies round the ankles, while the front posts turn into a pair of giant stilettos, stamping.
Then it's a stole swung about, one broad band of fur swept round the wearer with black either side, and a twirl. The second drop turns it
inside out, and shows the peacock silk lining.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mink & Shoes - Original Mix", "artist": "Psychemagik/Navid Izadi", "bpm": 116, "seconds": 436}
SWATCHES = {"fur": "#8a3c10", "gloss": "#ffa04a", "hand": "#ffe6bd", "patent": "#ff0a18", "silk": "#00a89c"}
KNOBS = {"fur": Knob(1.0, 0.3, 1.5), "stroke": Knob(1.0, 0.4, 2.5)}
PADS = {"stroke": Pad("fire", "hand"), "stamp": Pad("fire", "patent"), "lining": Pad("hold", "silk")}
TAU = 2 * np.pi
WAYS = np.array([(1, -0.35, 0.1), (-0.25, -1, 0.1), (-1, -0.45, 0.1), (0.7, -0.8, 0.0)], np.float32)
WAYS /= np.abs(WAYS).sum(axis=1, keepdims=True)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # Tufts: clumps of hair, a few lights long, each clump leaning its own way
    clump = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        n = run.stop - run.start
        knots = cube.rng.random(n // 7 + 3)
        clump[run] = np.interp(np.arange(n) / 7 + cube.rng.random(), np.arange(len(knots)), knots)
    clump = np.argsort(np.argsort(clump)).astype(np.float32) / cube.n
    front = at.z > 0.7
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": at, "p": p,
            "u": (p @ WAYS.T).astype(np.float32), "clump": clump,
            "flat": np.zeros(cube.n, np.float32), "hand": -1.4, "way": 0, "foot": 0, "steps": 0,
            "feet": [[-0.7, 9.0], [-0.4, 9.0]], "turn": 0.0, "stamp": 0.0, "glint": 9.0,
            "floor": np.flatnonzero(at.y < -0.74), "front_floor": np.flatnonzero((at.y < -0.74) & front),
            "legs": [np.flatnonzero((at.x * side > 0.74) & front) for side in (-1, 1)],
            "back_legs": [np.flatnonzero((at.x * side > 0.74) & (at.z < -0.7)) for side in (1, -1)],
            "top": np.flatnonzero((at.y > 0.74) & front), "body": (front | (at.y > 0.74)), "worn": 0.0}


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def render(f, rgb):
    st, c, k, at = f.state, f.colour, f.knob, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        st["flat"][:] = 0
        st["hand"], st["worn"] = -1.4, 0.0
    busy = s.drive > 0.5
    storm = s.storm > 0.4 and s.drops > 0
    scene = s.scene % 4 if storm else -1
    x, y, z = at.x, at.y, at.z

    # --- The coat: where there's fur
    since = s.since
    if scene == 0:                       # shrugged off: slides down the posts and lies round the ankles
        line = 1.15 - 1.75 * ease(since / 5) if since < 32 else -0.6
        coat, hem = y < line, np.abs(y - line) < 0.09
        if since >= 5:
            hem = hem & False
    elif scene == 1:                     # a stole, swung about
        st["turn"] += step / 16 * TAU
        a, b = 0.75 * np.sin(st["turn"]), 0.5 * np.cos(st["turn"] * 0.5)
        band = np.abs(y + a * x + b * z)
        coat, hem = band < 0.46, np.abs(band - 0.46) < 0.04
    elif scene == 2:                     # one broad band, a quarter of the way round, swept past the front
        go = (s.since / 12) % 1.0
        spot = 0.25 + go - 0.09 * np.sin(TAU * go)              # it lingers in front
        swept = (at.around - spot + 0.5) % 1.0 - 0.5
        coat, hem = np.abs(swept) < 0.125, np.abs(np.abs(swept) - 0.118) < 0.007
    elif scene == 3:                     # a twirl: the skirt flies out in pleats
        st["turn"] += step / 8
        pleat = (at.around * 4 + 0.22 * y - st["turn"]) % 1.0
        coat, hem = pleat < 0.52, pleat < 0.07
    else:                                # hanging on the front, longer as the song gets going
        st["worn"] += (min(1.0, 0.35 + s.opened / 48) - st["worn"]) * (1 - np.exp(-step / 4))
        gather = ease(1 - s.togo / 8) if s.togo < 8 else 0.0   # pulled up to the collar before it goes
        line = 1.0 - 2.1 * st["worn"] * (1 - 0.85 * gather)
        coat, hem = st["body"] & (y > line), st["body"] & (np.abs(y - line) < 0.04)

    # --- The hand, and what it leaves behind
    way = st["way"]
    u = swept * 8 if scene == 2 else st["u"][:, way]
    pace = 2.7 / (6.0 if storm else 8.0 if busy else 12.0)
    st["hand"] += step * pace * k["stroke"] * (1 + 0.5 * h.level)
    if st["hand"] > 1.35 or f.pad["stroke"].pressed or s.drop:
        st["hand"], st["way"] = -1.15, (way + 1) % 4
        u = u if scene == 2 else st["u"][:, st["way"]]
    behind = st["hand"] - u
    flat = st["flat"]
    flat *= np.exp(-step / 4)
    np.maximum(flat, ((behind > 0) & (behind < 0.35)).astype(np.float32), out=flat)
    lining = (storm and s.drops > 1 and scene in (0, 3)) or f.pad["lining"].held
    fur = c["silk"] if lining else c["fur"]
    worn = np.flatnonzero(coat)
    clump, lie, behind, trim = st["clump"][worn], flat[worn], behind[worn], hem[worn]
    ruffle = 0.20 + 0.16 * ear.rumble if busy else 0.22     # the bass gets into the fur
    tuft = (clump < ruffle) * (0.26 + 0.35 * ear.thump)
    sleek = (clump > 0.47) * (0.35 + 0.5 * clump) * np.clip(lie * 1.6 - 0.35, 0, 1)
    shine = np.clip(1 - np.abs(behind - 0.24) / 0.26, 0, 1) * (0.35 + 0.65 * h.level)
    light = fur * (np.maximum(tuft, sleek) * k["fur"])[:, None] + c["gloss"] * (shine + 0.8 * trim)[:, None]
    palm = np.abs(behind) < 0.07 + 0.09 * h.level
    light[palm] = c["hand"] * (0.55 + 0.45 * h.level)
    rgb[worn] = light * alive

    # --- The snare: a glint of light off patent leather, across the front of the collar and back
    st["glint"] += step
    if ear.snap and busy and st["glint"] > 1.5:
        st["glint"] = 0.0
    g = st["glint"]
    if g < 0.8:
        top = st["top"]
        rgb[top] += c["hand"] * ((np.abs(np.abs(x[top]) - 1.5 * g) < 0.2) * (1 - g))[:, None]
    rgb *= s.light

    # --- The shoes, a step to every kick
    kick = ear.kick or f.pad["stamp"].pressed
    st["feet"][0][1] += step
    st["feet"][1][1] += step
    if kick and min(st["feet"][0][1], st["feet"][1][1]) > 0.6:
        st["foot"] ^= 1
        st["steps"] += 1
        lap = (st["steps"] * 0.075) % 2.0
        there = -0.85 + 1.7 * (lap if lap < 1 else 2 - lap)
        st["feet"][st["foot"]] = [there, 0.0]
    light = max(s.hero_light, s.light) * alive
    ground = st["front_floor"]
    if storm:                            # giant ones: heel up the post, sole along the floor
        for i, (_, age) in enumerate(st["feet"]):
            hit = float(np.exp(-age / 0.55))
            rest = 0.45 if scene == 2 else 0.10    # beside the band the heels stay bright, on the front alone
            level = (rest + (1 - rest) * hit) * light
            for leg, much in ((st["legs"][i], 1.0), (st["back_legs"][i], 0.6))[:1 if scene == 2 else 2]:
                up = y[leg]
                reach = up < -1 + 2.1 * min(1.0, 0.45 + 0.7 * hit)
                rgb[leg] *= (1 - (0.9 if scene == 2 else 0.8) * reach * (1.0 if scene == 2 else min(1.0, 2 * hit)))[:, None]
                rgb[leg] += c["patent"] * (reach * level * much)[:, None]
                if age < 0.6:            # light running down the heel as it lands
                    rgb[leg] += c["hand"] * ((np.abs(up - (1 - 3.4 * age)) < 0.13) * light * much)[:, None]
            side = x[ground] * (1 if i else -1)
            rgb[ground] += c["patent"] * (((side > 0.12) & (side < 0.8)) * level)[:, None]
    else:
        for where, age in st["feet"]:
            hit = float(np.exp(-age / 0.7))
            off = x[ground] - where
            toe = np.abs(off - 0.06) < 0.17
            rgb[ground] *= (1 - (np.abs(off) < 0.3))[:, None]
            rgb[ground] += c["patent"] * ((toe * (0.35 + 0.65 * hit)) * light)[:, None]
            rgb[ground] += c["hand"] * (((np.abs(off - 0.06) < 0.05) * hit) * light)[:, None]
        if busy:                         # and the tap runs up the nearer post
            leg = st["legs"][int(st["feet"][st["foot"]][0] > 0)]
            age = st["feet"][st["foot"]][1]
            up = (y[leg] < -1 + 1.3 * np.exp(-age / 0.6)) & (y[leg] > -0.9)
            rgb[leg] = np.where(up[:, None], c["patent"] * (0.8 * light), rgb[leg])
    np.clip(rgb, 0, 1, out=rgb)
