"""A rude parade float with a face, a brass section and far too much paper.

TUBA: the growling bass is the hero. Each honk inflates a fat striped bell out of a low corner,
which overshoots like a cartoon and sags as the note does, oom on one side, pah on the other.
EYES: two whole corners are eyeballs with coloured irises and black pupils. They peek, blink,
glance on the beat and turn to face another side of the crowd every eight bars.
CANNONS: slugs of colour go up the posts and burst into tumbling paper that arcs over the top
rails and falls back the way it came. SKIRT: fat blocks jerk round the bottom, a step a beat.

Intro: one edge of skirt and one eye peeking. Breakdown: heavy eyelids, paper sinking slowly.
Drop: four cannons at once and the eyes pop out. Every second drop the float does a handstand:
eyes on the floor going dizzy, tubas in the air, cannons firing at the ground.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01 - Holy Moly (VIP)", "artist": "", "bpm": 174, "seconds": 253}
SWATCHES = {"pink": "#ff0a6e", "lime": "#96ff00", "orange": "#ff5200", "violet": "#7000ff", "eye": "#fff0d2"}
KNOBS = {"tuba": Knob(1.0, 0, 1.4), "paper": Knob(1.0, 0, 1.4), "eyes": Knob(0.8, 0, 1.2)}
PADS = {"cannons": Pad("fire", "orange"), "boggle": Pad("hold", "eye"), "handstand": Pad("toggle", "violet")}
RING = (0, 1, 5, 4)  # the low corners in walking order. The one above is +2
EACH = 12            # bits of paper on each of eight ways up and over


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    ways = []
    for flip in (0, 2):  # standing, and on its hands
        for i, low in enumerate(RING):
            for side in (1, 3):
                low_, top = low ^ flip, low ^ 2 ^ flip
                a, u = cube.route(low_, top)
                b, v = cube.route(top, RING[(i + side) % 4] ^ 2 ^ flip)
                ways.append((np.concatenate((a, b)), np.concatenate((u, 1 + v)).astype(np.float32)))
    skirt = [[cube.route(RING[i] ^ flip, RING[(i + 1) % 4] ^ flip) for i in range(4)] for flip in (0, 2)]
    out = cube.corner_xyz / np.linalg.norm(cube.corner_xyz, axis=1)[:, None]
    return {
        "hero": Hero("bass", 60, 330), "score": Score(), "xyz": xyz, "ways": ways, "skirt": skirt, "out": out,
        "gap": np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32),
        "rng": cube.rng, "age": np.full((8, EACH), 99.0), "speed": np.ones((8, EACH)),
        "spin": cube.rng.random((8, EACH)), "dye": cube.rng.integers(0, 4, (8, EACH)),
        "slug": np.full(4, 9.0), "bell": np.zeros(2), "push": np.zeros(2), "tone": np.zeros(2, int), "turn": 0,
        "look": np.zeros(2), "aim": np.zeros(2), "blink": 9.0, "lid": 0.0, "pop": 0.0, "step": 0.0, "goal": 0,
        "beats": 0.0, "shot": 0, "wake": 0.0,
    }


def fire(s, post):
    """Load one cannon: the slug now, the paper just behind it."""
    s["slug"][post] = 0.0
    for way in (2 * post, 2 * post + 1):
        s["age"][way] = -0.45 * s["rng"].random(EACH)
        s["speed"][way] = s["rng"].uniform(1.05, 2.0, EACH)
        s["dye"][way] = s["rng"].integers(0, 4, EACH)


def paint(rgb, idx, much, colour):
    lit = much > 0.01
    rgb[idx[lit]] = np.maximum(rgb[idx[lit]], much[lit, None] * colour)


def eyeball(rgb, s, c, corner, size, look, lid, bright, iris, up):
    """White of the eye, iris, a black hole for the pupil and a lid with a hard lower side."""
    gap = s["gap"][:, corner]
    near = np.flatnonzero(gap < size)
    if not len(near):
        return
    p, mid, out = s["xyz"][near], s["xyz"].dtype.type(1.3) * np.sign(s["out"][corner]), s["out"][corner]
    side = np.array([out[2], 0, -out[0]]) / np.hypot(out[0], out[2])
    at = mid + size * (0.42 * look[0] * side + np.array([0, 0.32 * look[1], 0])) - 0.18 * size * out
    far = np.linalg.norm(p - at, axis=1) / size
    paint_ = np.where((far < 0.56)[:, None], iris, 0.9 * c["eye"])
    paint_ = np.where((far < 0.30)[:, None], 0.0, paint_)
    high = (p[:, 1] - mid[1]) * up / size  # -1 to 1
    shut = high > 0.45 - 1.5 * lid
    paint_ = np.where(shut[:, None], 0.16 * c["violet"], paint_)
    rgb[near] = bright * paint_  # solid: it hides what's behind it


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, step = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["age"][:] = 99.0
        s["slug"][:] = 9.0
        s["bell"][:] = s["push"][:] = 0.0
    ink = np.stack((c["pink"], c["lime"], c["orange"], c["violet"]))
    storm, calm = sc.storm > 0.5, sc.calm > 6
    act = 9 if sc.drops else int(max(sc.opened // 32, s["beats"] // 40))
    hands = int((sc.drops > 0 and sc.drops % 2 == 0) != f.pad["handstand"].active)
    up, flip = 1 - 2 * hands, 2 * hands
    scene = sc.scene % 3
    s["beats"] += step * (f.energy > 0.03)
    if ear.beat:
        s["goal"] += 1
        s["aim"] = np.array([(-1, 1, 0, 1, -1, 0)[s["goal"] // 2 % 6], (0.2, -0.9, 0.8, -0.3)[s["goal"] // 2 % 4]])
        if s["goal"] % 16 == 0:
            s["blink"] = 0.0

    # --- cannons ---------------------------------------------------------------
    s["slug"] += step
    s["age"] += step
    if sc.drop or f.pad["cannons"].pressed:
        for post in range(4):
            fire(s, post)
        s["pop"] = 1.0
    elif ear.beat and sc.since > 6 and not calm and (storm and scene != 0 or not storm and act >= 2):
        # A crew on every other beat when it's their scene, now and then when it isn't
        if s["goal"] % (2 if storm and scene == 1 else 4) == 1:
            s["shot"] += 1
            fire(s, (s["shot"] * (1 if hands else 2) + s["shot"] // 4) % 4)
    dim = 1 - 0.4 * h.shine * min(1.0, sc.storm + 0.3)
    paper = f.knob["paper"]
    if calm:  # nothing's fired: it just sinks, swinging
        slow = s["beats"] / 14 + s["spin"]
        paper *= 0.45
        place = 1.75 - 1.9 * (slow % 1.0) + 0.05 * np.sin(s["beats"] * 0.8 + 40 * s["spin"])
        there = np.broadcast_to(np.arange(EACH) < 3, place.shape)
    else:
        t = np.maximum(s["age"], 0)
        place = s["speed"] * t - 0.5 * t * t
        there = (s["age"] > 0) & (s["age"] < 5) & (place > 0)
    wide = 0.012 + 0.036 * np.abs(np.cos(s["beats"] * 1.3 + 30 * s["spin"]))  # it tumbles
    for way in range(8):
        idx, along = s["ways"][way + 8 * hands]
        for j in np.flatnonzero(there[way]):
            a, b = np.searchsorted(along, (place[way, j] - wide[way, j], place[way, j] + wide[way, j]))
            rgb[idx[a:b]] = ink[s["dye"][way, j]] * paper * dim
    for post in np.flatnonzero(s["slug"] < 1.1):
        idx, along = s["ways"][2 * post + 8 * hands]
        head = 1.15 * s["slug"][post] ** 0.7
        a, b = np.searchsorted(along, (head - 0.30, head + 0.08))
        rgb[idx[a:min(b, np.searchsorted(along, 1.0))]] = ink[post] * paper

    # --- the skirt, a jerk a beat ----------------------------------------------
    s["step"] += (s["goal"] - s["step"]) * (1 - np.exp(-step / 0.10))
    if not calm and (not storm or scene != 1):
        # On the road all of it moves. Behind the band just two sides do, taking turns
        sides = [(sc.scene + s["goal"] // 4) % 2 + v for v in (0, 2)] if storm else [1, 2, 0, 3][:1 + act]
        for e in sides:
            idx, along = s["skirt"][hands][e]
            u = 3 * (e + along) - 0.5 * s["step"]
            block = np.floor(u).astype(int)
            on = (u - block < 0.46)
            rgb[idx[on]] = ink[block[on] % 4] * (0.8 if storm else 0.6) * dim

    # --- tubas -------------------------------------------------------------------
    if h.note:
        s["turn"] ^= 1
        s["push"][s["turn"]] = max(s["push"][s["turn"]], 6.5)
        s["tone"][s["turn"]] += 1
    for i in (0, 1):  # a bouncy spring, held open while the note is
        goal = (0.72 + 0.72 * h.level) if h.on and i == s["turn"] and not calm else 0.62 if storm else 0.0  # in the drop the other one stays puffed up
        for _ in range(3):
            d = min(step, 0.3) / 3
            s["push"][i] += (90 * (goal - s["bell"][i]) - 9 * s["push"][i]) * d
            s["bell"][i] += s["push"][i] * d
        s["bell"][i] = np.clip(s["bell"][i], 0, 1.55)
        s["push"][i] = np.clip(s["push"][i], -14, 14)
    horns = rgb * 0
    loud = f.knob["tuba"] * (1.0 if storm else 0.55 if act >= 1 else 0.0) * sc.hero_light
    corners = (sc.scene + (1 if hands else 2)) % 4
    if loud > 0:
        for i in (0, 1):
            size = float(s["bell"][i])
            if size < 0.12:
                continue
            # Oom and pah sit across from each other. Dizzy ones are never in the same place twice
            at = RING[(corners + 2 * i + (s["tone"][i] if hands else 0)) % 4] ^ flip
            gap = s["gap"][:, at]
            near = np.flatnonzero(gap < size)
            band = np.floor(4 * gap[near] / size).astype(int)  # stripes stretch with the bell
            hue = ink[(0, 2)[i] if not hands else (1, 0)[i]]
            shade = np.array([1.0, 0.0, 1.0, 0.0, 0.0])[np.minimum(band, 4)]
            rim = gap[near] > size - 0.17
            horns[near] = np.where(rim[:, None], 0.6 * hue + 0.4 * c["eye"], shade[:, None] * hue)

    # --- eyes ----------------------------------------------------------------------
    s["blink"] += step
    s["pop"] = 1.0 if f.pad["boggle"].held else s["pop"] * np.exp(-step / 2.5)
    s["look"] += (s["aim"] - s["look"]) * (1 - np.exp(-step / 0.12))
    want = 0.62 + 0.12 * np.sin(s["beats"] / 5) if calm else 0.0 if storm else 0.35
    if s["blink"] < 0.5:
        want = 1.0
    s["lid"] += (want - s["lid"]) * (1 - np.exp(-step / 0.12))
    seen = (not storm) or scene != 1
    if seen and (act >= 1 or ear.drive < 0.4 or s["beats"] > 24):
        side = (sc.scene // (1 if storm else 2) + 1) % 4
        for i in (0, 1):
            if i and act < 2 and not calm:
                continue  # just one eye peeking to begin with
            look, size = s["look"].copy(), 0.66 + 0.24 * s["pop"] + 0.05 * ear.thump * storm
            if storm and (hands or scene == 2):  # dizzy, each its own way, one bigger than the other
                turn = s["beats"] * np.pi / 2 * (1 - 2 * i)
                look, size = 0.95 * np.array([np.cos(turn), np.sin(turn)]), size * (1.15 - 0.35 * (i ^ sc.scene & 1))
            if calm:
                look = np.array([np.sin(s["beats"] / 6), -0.5])
            eyeball(rgb, s, c, RING[(side + i) % 4] ^ 2 ^ flip, size, look, s["lid"],
                    f.knob["eyes"] * (0.55 if calm else 0.8 * dim + 0.2), c["lime"] if i ^ hands else c["pink"], up)
    rgb *= 0.6 + 0.4 * sc.storm  # the parade is still coming up the road
    rgb *= sc.light * min(1.0, 0.25 + 3 * f.energy)
    on = horns.max(axis=1) > 0
    rgb[on] = horns[on] * loud
