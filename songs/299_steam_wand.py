"""An espresso machine at opening time. Two thin brown streams run down the inside of the front posts, a
hazelnut line of crema climbs from the floor, and every note of the tune is a fat drop of crema that falls
from the spouts and splashes along the floor rail.

Drop: the steam wand opens. A white cone roars out of the top front corner, so wide at first that it fills the
near half of the frame, then it narrows to a jet that rakes along the rails and down the posts, one aim every
two beats. Later the grinder turns, two sheets of copper meeting on the bars, and the cup is swirled. The
second drop opens a second wand across the cube. In the breakdown it's down to drips and a needle on a gauge.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Lowdown (Ft. Makoto)", "artist": "Coffee Shop Jungle", "bpm": 174.0, "seconds": 135}
SWATCHES = {"coffee": "#a03205", "crema": "#ffa040", "steam": "#eaf3ff", "copper": "#ff5a1c", "needle": "#ff1408"}
WANDS = (7, 0)  # near top right, and the far bottom left


def setup(cube):
    x, y, z = np.clip(cube.xyz01, 0, 1).T
    post = (np.minimum(x, 1 - x) < 0.14) & (np.minimum(z, 1 - z) < 0.14)
    front = post & (z > 0.86)
    middle = np.minimum(x, 1 - x)
    steam = []
    for w in WANDS:
        v = cube.xyz - cube.corner_xyz[w]
        far = np.linalg.norm(v, axis=1) / 2.6
        ways = np.eye(3) * -np.sign(cube.corner_xyz[w])  # along its three edges
        steam.append((far.astype(np.float32), (v / (2.6 * far[:, None] + 1e-4)).astype(np.float32), ways))
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "thin": front & (middle > 0.105), "post": post, "front": front, "left": x < 0.5,
            "spout": front & (y > 0.86), "floor": (y < 0.14) & (z > 0.86),
            "gauge": (y > 0.86) & (z > 0.86), "mid": np.abs(x - 0.5) * 2, "steam": steam,
            "puff": (Place(cube).lane * 0.25).astype(np.float32),
            "drops": [], "splash": [], "n": 0, "run": 0.0, "gush": 0.0, "level": 0.04, "bang": 0.0, "hiss": 0.0,
            "aim": 0.0, "grind": 0.0, "needle": 0.1}


def wand(st, which, turn, spread, reach, hiss):
    """How much steam is on each light. turn counts aims: along an edge, across a face, along the next."""
    far, way, edges = st["steam"][which]
    k = int(turn)
    ease = min(1.0, (turn - k) * 3.0)
    ease = ease * ease * (3 - 2 * ease)

    def aim(i):
        i %= 6
        v = edges[i // 2] + (0.8 * edges[(i // 2 + 1) % 3] if i % 2 else 0)
        return v / np.linalg.norm(v)
    to = aim(k - 1) * (1 - ease) + aim(k) * ease
    to = to / np.linalg.norm(to)
    off = np.cos(spread)
    cone = np.clip((way @ to.astype(np.float32) - off) / 0.03, 0, 1) * (far < reach)
    cone[far < min(0.10, reach)] = 1.0
    puffs = ((far * 2.6 - hiss + st["puff"]) % 1.0) < 0.62
    return cone * (0.16 + 0.84 * puffs) * np.clip(1.25 - 0.35 * far, 0.5, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["drops"], st["splash"], st["level"] = [], [], 0.04
    alive = min(1.0, 4 * f.energy)
    x, y = st["x"], st["y"]
    storm = float(np.clip((s.storm - 0.45) / 0.3, 0, 1))
    calm = 1 - s.drive
    scene = s.scene % 4 if storm > 0.3 else -1
    duck = 1 - 0.45 * h.shine

    # The crema climbs beat by beat, and the cup is taken away on the drop
    if s.drop:
        st["level"], st["aim"], st["hiss"] = 0.0, 0.0, 0.0
    goal = 0.86 if storm < 0.3 or scene == 3 else 0.0
    if goal and alive > 0.2:
        st["level"] = min(goal, st["level"] + beats * (0.012 if scene != 3 else 0.05))
    else:
        st["level"] += (0 - st["level"]) * (1 - np.exp(-beats / 0.5))
    level = st["level"]
    if level > 0.02:
        # In the cup scene it's swirled, so the surface tips round
        tip = 0.20 * (scene == 3)
        swirl = f.t / s.span * np.pi / 4
        top = level * (1 - 0.35 * (scene == 3)) + tip * ((x - 0.5) * np.cos(swirl) + (st["z"] - 0.5) * np.sin(swirl)) * 2
        deep = top - y
        line = np.clip(1.6 - np.abs(deep) / 0.022, 0, 1)
        body = (deep > 0.02) * (0.05 + (0.30 * (scene == 3) + 0.06) * ear.rumble)
        rgb += c["crema"] * (line * (0.55 + 0.25 * ear.thump) * alive * duck)[:, None]
        rgb += c["coffee"] * (body * alive * duck)[:, None]

    # Two thin streams, drawn down from the spouts. They pour while there's a beat.
    pour = float(ear.rumble > 0.25) * (s.drive > 0.4) * (1 - storm)
    st["gush"] = float(np.clip(st["gush"] + beats * (1.2 if pour else -1.6), 0, 1.0))
    st["run"] += beats * 1.1
    if st["gush"] > 0.01:
        q = (y * 2.3 + st["run"]) % 1.0
        stream = st["thin"] & (y > 1 - st["gush"]) & (y > level)
        rgb += c["coffee"] * (stream * (0.45 + 0.75 * (q < 0.35)) * alive * duck)[:, None]
    st["bang"] = 1.0 if ear.snap else st["bang"] * np.exp(-beats / 0.35)
    rgb[st["spout"]] += c["copper"] * ((0.10 + 0.40 * st["bang"]) * alive * (1 - storm))

    # The gauge: a needle on the top rail that swings to the right with the bass and shivers in the red
    st["needle"] += ((0.18 + 0.62 * ear.rumble * s.drive + 0.5 * ear.lift * calm) - st["needle"]) * (1 - np.exp(-beats / 0.8))
    if storm < 0.9:
        needle = st["gauge"] & (np.abs(x - np.clip(st["needle"], 0.16, 0.84)) < 0.028)
        rgb[needle] += c["needle"] * (0.9 * alive * (1 - storm))

    # --- the wand
    if storm > 0.01:
        st["hiss"] += beats * 1.5
        st["aim"] += beats / 2
        since = s.since
        spread = 0.46 + 0.80 * float(np.clip(1 - (since - 4) / 3, 0, 1))
        reach = 0.45 + 1.4 * since if since < 1.5 else 9.0
        power = storm * alive * (0.80 + 0.20 * ear.thump) * (1 - 0.25 * h.shine)
        if scene in (0, 2) or since < 8:
            fog = wand(st, 0, st["aim"], spread, reach, st["hiss"])
            if s.drops > 1 or scene == 2:
                other = wand(st, 1, st["aim"] + 3, spread, reach, st["hiss"] + 0.5)
                fog = np.maximum(fog, other)
            rgb += c["steam"] * (fog * power)[:, None]
        elif scene == 1:  # the grinder: two burrs turning against each other, white-hot where they bite
            st["grind"] += beats * np.pi / 8 * (1 + 0.5 * ear.crack)
            g = st["grind"]
            xyz = f.cube.xyz
            one = inside(slab(turned(xyz, g, 0.0, 0.95), 0.24))
            two = inside(slab(turned(xyz, -g, 0.0, -0.95), 0.24))
            rgb += c["coffee"] * ((one + two) * 1.0 * storm * alive * duck)[:, None]
            rgb += c["steam"] * (one * two * (0.5 + 0.5 * ear.thump) * storm * alive)[:, None]
        if scene == 3:  # a short hiss from the wand's tip on the backbeat
            tip = st["steam"][0][0] < 0.15 + 0.22 * ear.crack
            rgb[tip] += c["steam"] * (0.8 * ear.crack * storm)

    rgb *= s.light

    # --- the tune: fat drops of crema. High notes fall on the right, low on the left.
    if h.note and alive > 0.1:
        st["n"] += 1
        side = h.pitch > 0.5 if st["n"] % 3 else st["n"] % 2 == 0
        st["drops"] = st["drops"][-5:] + [[0.0, bool(side)]]
    keep = []
    for d in st["drops"]:
        d[0] += beats * (0.45 + 0.9 * d[0])  # it falls faster and faster
        if d[0] < 1.0 - 0.10:
            keep.append(d)
        else:
            st["splash"] = st["splash"][-3:] + [[0.0, d[1]]]
        size = 0.085 + 0.05 * h.level
        blob = st["front"] & (st["left"] != d[1]) & (np.abs(1 - d[0] - y) < size)
        rgb[blob] = c["crema"] * (1.0 * s.hero_light)
        tail = st["thin"] & (st["left"] != d[1]) & (y > 1 - d[0]) & (y < 1 - d[0] + 0.30)
        rgb[tail] += c["copper"] * (0.6 * s.hero_light)
    st["drops"] = keep
    for p in st["splash"]:
        p[0] += beats * 1.1
        away = 1 - x if p[1] else x
        ring = st["floor"] & (np.abs(away - p[0] * 0.8) < 0.07)
        rgb[ring] = c["crema"] * (max(0.0, 1 - p[0]) * s.hero_light)
    st["splash"] = [p for p in st["splash"] if p[0] < 1]
    np.clip(rgb, 0, 1, out=rgb)
