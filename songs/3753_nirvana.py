"""A circle painted in one breath, and never closed.

Quiet parts: the front face is bone-pale paper. A fat wet brush touches it and drags one black stroke
round, so the ink eats the light away. The kick is the pulse of the hand, the acid line its pressure,
and the bristles run dry towards the end so scratches of paper show through. It stops a finger short,
and that last scrap of paper is all that's left before the drop.
Drop: everything turns inside out. The paper is gone, the stroke burns white gold and the gap is the only
black. Every acid note runs from one end of the stroke to the other and dies at the gap. Later the stroke
leaves the page: it bends round six edges of the cube, splits into two halves on facing walls that never
meet, and becomes a hoop turning in the air, always with the same piece missing.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Nirvana", "artist": "Reinier Zonneveld HI-LO", "bpm": 130.0, "seconds": 384}
SWATCHES = {"paper": "#ffe2bd", "ink": "#1d2a78", "gold": "#ff9a26", "white": "#fff3d8"}

GAP = 0.12  # how much of the circle is missing
# What the burning stroke does, eight bars each, for the first, second and later drops
ACTS = (("page", "hoop", "bent", "halves"), ("bent", "halves", "creep", "hoop"),
        ("hoop", "bent", "halves", "hoop", "creep", "page"))


def setup(cube):
    at = Place(cube)
    turn = (0.62 - np.arctan2(at.y, at.x) / (2 * np.pi)) % 1.0  # clockwise, seen from the front
    front, back = np.flatnonzero(at.z > 0.86), np.flatnonzero(at.z < -0.86)
    # Six edges that go round the cube without touching two opposite corners
    bent = np.full(cube.n, -1.0)
    way = (1, 3, 2, 6, 4, 5, 1)
    for k in range(6):
        leds, along = cube.route(way[k], way[k + 1])
        bent[leds] = (k + along) / 6
    six = np.flatnonzero(bent >= 0)
    # Bristles: some strips hold ink longer than others, with scratches along them
    scratch = np.convolve(cube.rng.random(cube.n), np.ones(9) / 9, "same")
    scratch = np.argsort(np.argsort(scratch)) / cube.n
    tooth = 0.6 * at.lane + 0.4 * scratch
    tooth = np.argsort(np.argsort(tooth)) / cube.n
    return {"hero": Hero("lead", 250, 1100), "score": Score(), "xyz": cube.xyz, "tooth": tooth,
            "edges": [cube.route(i, i-1) for i in (1, 5, 3, 7)],
            "front": (front, turn[front]), "back": (back, turn[back]), "bent": (six, bent[six] % 1.0),
            "p": 0.0, "from": 0.0, "press": 0.0, "burning": False, "turn": 0.0, "spin": 0.0,
            "runs": np.zeros(0), "step": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(p=0.0, burning=False, runs=np.zeros(0))
    st["press"] = max(st["press"] * np.exp(-beats / 0.6), 1.0 if h.note else 0.0, 0.6 * h.level)

    if s.drop or s.storm > 0.6:
        st["burning"] = True
    elif st["burning"] and s.storm < 0.3:  # a clean sheet, begun from another place
        st.update(burning=False, p=0.0)
        st["from"] = (st["from"] + 0.31) % 1.0

    # The brush flicks ink down the two side edges. On the clap the
    # bristles snap back above it. Leave the open face for the lead.
    if s.drive > 0.06:
        swap = int(ear.beats // 8) % 2
        stroke = s.drive * s.light
        for i, (p, v) in enumerate(st["edges"]):
            strong = i % 2 == swap
            if i < 2:
                length = (0.22 + 0.48 * ear.rumble + 0.26 * ear.thump) * (1 if strong else 0.62)
                bristle = (v < length) & (st["tooth"][p] < 0.94 - 0.56 * v)
                rgb[p] += np.outer(bristle * stroke * (0.35 + 0.5 * ear.thump), c["ink"])
                rgb[p] += np.outer((abs(v - length) < 0.07) * stroke * ear.thump, c["paper"])
            else:
                specks = ((v * (6 if strong else 10) + ear.beats) % 1 < 0.40)
                fleck = (v < 0.24 + 0.73 * ear.crack) & specks
                rgb[p] += np.outer(fleck * stroke * (0.2 + 0.72 * ear.air), c["gold"])

    if not st["burning"]:
        # --- the painting -------------------------------------------------------
        left = 1 - GAP - st["p"]
        pace = left / max(s.togo - 9, 1.0) if s.togo < 90 else 0.012 * min(1.0, left * 4)
        st["p"] = min(1 - GAP, st["p"] + max(0.0, pace) * beats * (0.35 + 1.9 * ear.thump if s.togo > 16 else 1.0))
        p = st["p"]
        leds, place = st["front"]
        q = (place - st["from"]) % 1.0
        inked = (q < p) & (st["tooth"][leds] < 1.05 - 0.45 * q)
        paper = np.where(inked, 0.0, np.where(q < p, 0.16, 0.24 + 0.08 * ear.thump))
        sliver = q > 1 - GAP
        paper = paper * np.where(sliver, s.hero_light, s.light)
        rgb[leds] += paper[:, None] * c["paper"]
        # wet ink shines for a moment behind the brush
        wet = np.clip(1 - (p - q) / 0.13, 0, 1) * (q < p)
        rgb[leds] += (0.55 * s.light * wet)[:, None] * c["ink"]
        # the brush itself: pressed wide by every note
        size = 0.016 + 0.030 * st["press"]
        brush = np.clip(1.6 - 1.6 * np.abs((q - p + 0.5) % 1.0 - 0.5) / size, 0, 1)
        rgb[leds] += (brush * (0.55 + 0.45 * st["press"]) * s.hero_light)[:, None] * c["white"]
        return

    # --- the fire ---------------------------------------------------------------
    st["step"] = 1.0 if ear.kick else st["step"] * np.exp(-beats / 0.22)
    st["turn"] += beats * (0.004 + 0.13 * st["step"])
    st["spin"] += beats * 0.11
    if h.note and len(st["runs"]) < 6:
        st["runs"] = np.append(st["runs"], 0.0)
    st["runs"] = st["runs"] + beats / 3.0
    st["runs"] = st["runs"][st["runs"] < 1.0]

    acts = ACTS[min(max(s.drops, 1), 3) - 1]
    act = acts[s.scene % len(acts)]
    whole = 1 - GAP
    if act == "page":
        strokes = [(*st["front"], st["from"], whole)]
    elif act == "creep":
        strokes = [(*st["front"], st["from"] + st["turn"] / 4, whole)]
    elif act == "bent":
        strokes = [(*st["bent"], st["from"] - st["turn"] / 6, whole)]
    elif act == "halves":
        a = st["from"] + st["turn"] / 4
        strokes = [(*st["front"], a, 0.5 - GAP), (*st["back"], a + 0.5, 0.5 - GAP)]
    else:
        d = turned(st["xyz"], yaw=0.5 * st["spin"], pitch=0.95 + 0.35 * np.sin(0.37 * st["spin"]))
        leds = np.flatnonzero(np.abs(d[:, 1]) < 0.26)
        strokes = [(leds, np.arctan2(d[leds, 2], d[leds, 0]) / (2 * np.pi) % 1.0, st["turn"] / 8, 0.80)]

    beat = 0.42 + 0.58 * ear.thump
    first = np.exp(-s.since / 1.5)  # white heat as it catches
    for leds, place, start, length in strokes:
        q = (place - start) % 1.0 / length
        dry = st["tooth"][leds] < (1.1 if act == "hoop" else 1.25 - 0.62 * q)
        on = (q < 1 - 0.21 * ear.crack) & dry
        glow = on * (beat * (1.0 - 0.35 * q)) * max(0.35, s.storm)
        ends = on * np.clip(1 - np.minimum(q, 1 - q) / 0.05, 0, 1)
        hot = np.clip(first + 0.3 * ear.thump, 0, 1) * on
        rgb[leds] += glow[:, None] * (c["gold"] + (c["white"] - c["gold"]) * hot[:, None])
        rgb[leds] += (0.5 * ends * beat)[:, None] * c["white"]
        rgb[leds] *= s.light
        # the acid line, along the whole width of the stroke, dying at the gap
        run = np.zeros(len(leds))
        for u in st["runs"]:
            run = np.maximum(run, np.clip(1.5 - np.abs(q - u) / 0.045, 0, 1) * (1 - 0.5 * u))
        rgb[leds] += (run * (q < 1) * s.hero_light)[:, None] * c["white"]
