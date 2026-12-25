"""A rude parade float with a face, a brass section and far too much paper.

TUBA: the growling bass is the hero. Each honk inflates a fat striped bell out of a low corner,
which overshoots like a cartoon and sags as the note does, oom on one side, pah on the other.
EYES: two whole corners are eyeballs with coloured irises and black pupils. They peek, blink,
glance on the beat and turn to face another side of the crowd every eight bars.
CANNONS: slugs of colour go up the posts and burst into tumbling paper that arcs over the top
rails and falls back the way it came. SKIRT: fat blocks jerk round the bottom, a step a beat.

BEACH BALL: from the third drop the tubas keep a ball in the air. A honk punts it up the post,
it bounces on the bell, and every eight beats it rolls over the top rails to the other tuba.

Intro: one edge of skirt and one eye peeking. Breakdown: the float dozes, a single enormous eye
opening bit by bit while paper sinks. Drop: both bells blow up to full size on the first beat with
all four cannons answering on the off-beat. Every second drop the float does a handstand, tubas in the air, firing at the
ground. Third and fourth: the ball. Fifth and sixth: two balls, and somersaults to finish.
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
# What's on in each eight bars of each drop: Skirt, Eyes, Dizzy eyes, Cannons, one Ball or 2
PLAN = (("SE", "C", "D", "SE"), ("D", "C", "SE", "C"), ("B", "BC", "D", "B"),
        ("BD", "C", "B", "D"), ("2", "2C", "SE", "2"), ("2", "2C", "D", "2S"))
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
        "hero": Hero("bass", 60, 330), "score": Score(), "xyz": xyz, "ways": ways, "skirt": skirt, "out": out, "corner": 1.3 * np.sign(cube.corner_xyz),
        "gap": np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2).astype(np.float32),
        "rng": cube.rng, "age": np.full((8, EACH), 99.0), "speed": np.ones((8, EACH)),
        "spin": cube.rng.random((8, EACH)), "dye": cube.rng.integers(0, 4, (8, EACH)),
        "slug": np.full(4, 9.0), "bell": np.zeros(2), "push": np.zeros(2), "tone": np.zeros(2, int), "turn": 0,
        "look": np.zeros(2), "aim": np.zeros(2), "blink": 9.0, "lid": 0.0, "pop": 0.0, "step": 0.0, "goal": 0,
        "beats": 0.0, "shot": 0,
        "ring": np.array([0.0, 2.0]), "high": np.full(2, 1.2), "rise": np.zeros(2), "swap": 0, "rest": 0.0,
    }


def fire(s, post, wait=0.0):
    """Load one cannon: the slug now, the paper just behind it."""
    s["slug"][post] = -wait
    for way in (2 * post, 2 * post + 1):
        s["age"][way] = -wait - 0.45 * s["rng"].random(EACH)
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


def juggle(s, homes, notes, beat, step):
    """The balls: punted by the tuba underneath, or rolling round the top to the next one."""
    for i in (0, 1):
        home = homes[(i + s["swap"]) % 2]
        left = (home - s["ring"][i]) % 4
        if 0.02 < left < 3.98:
            s["ring"][i] += min(left, 1.1 * step)
            s["high"][i] += (2.6 - s["high"][i]) * (1 - np.exp(-step / 0.12))
            s["rise"][i] = 0.0
            continue
        under = (i + s["swap"]) % 2
        floor = 0.8 * s["bell"][under] + 0.40
        s["rise"][i] -= 3.0 * step
        s["high"][i] += s["rise"][i] * step
        if notes == under:
            s["rise"][i] = 3.0
        if s["high"][i] < floor:
            s["high"][i], s["rise"][i] = floor, max(s["rise"][i], 1.7 if beat else 0.0)
        s["high"][i] = min(s["high"][i], 2.6)


def beachball(rgb, s, c, i, size, up, bright):
    """A solid ball in two halves that turn as it goes. Gives back which lights it covers."""
    k, part = int(s["ring"][i] // 1), s["ring"][i] % 1.0
    a, b = (s["corner"][RING[(k + v) % 4]] for v in (0, 1))
    mid = a + (b - a) * part
    p = s["xyz"] - np.array([mid[0], up * (s["high"][i] - 1.3), mid[2]], np.float32)
    near = np.flatnonzero(np.square(p).sum(axis=1) < size * size)
    p = p[near]
    turn = np.arctan2(p[:, 1], p[:, 0] + p[:, 2]) / (2 * np.pi) + s["beats"] / 8 * (1 - 2 * i)
    part = np.floor(2 * turn).astype(int) % 2
    rgb[near] = bright * np.stack((c["eye"], c["orange"] if i else c["violet"]))[part]
    return near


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
    if sc.drops >= 6 and sc.since < 900 and sc.scene % 4 != 1:  # head over heels every four bars
        hands ^= int(sc.since // 16) % 2
    up, flip = 1 - 2 * hands, 2 * hands
    on = PLAN[min(max(sc.drops, 1), 6) - 1][sc.scene % 4] if storm else ""
    balls = 2 if "2" in on else 1 if "B" in on else 0
    bang = sc.since < 1  # the first beat of a drop
    hush = sc.drops > 0 and sc.togo < 16  # four bars to go: everyone but the tubas and one eye holds still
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
            fire(s, post, 0.5 if sc.drop else 0.0)  # bells on the beat, cannons on the off-beat
        s["pop"] = 1.0
    elif ear.beat and sc.since > 6 and not calm and not hush and (storm and "S" not in on or not storm and act >= 2):
        # A crew on every other beat when it's their scene, now and then when it isn't
        if s["goal"] % (2 if "C" in on else 4) == 1:
            s["shot"] += 1
            fire(s, (s["shot"] * (1 if hands else 2) + s["shot"] // 4) % 4)
    dim = 1 - 0.4 * h.shine * min(1.0, sc.storm + 0.3)
    paper = f.knob["paper"]
    if calm:  # nothing's fired: it just sinks, swinging
        slow = s["beats"] / 14 + s["spin"]
        paper *= 0.45
        place = 1.75 - 1.9 * (slow % 1.0) + 0.05 * np.sin(s["beats"] * 0.8 + 40 * s["spin"])
        there = np.broadcast_to(np.arange(EACH) < (1 if sc.drops else 3), place.shape)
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
    for post in np.flatnonzero((s["slug"] >= 0) & (s["slug"] < 1.1)):
        idx, along = s["ways"][2 * post + 8 * hands]
        head = 1.15 * s["slug"][post] ** 0.7
        a, b = np.searchsorted(along, (head - 0.30, head + 0.08))
        rgb[idx[a:min(b, np.searchsorted(along, 1.0))]] = ink[post] * paper

    if hush and not calm and not balls:  # loading up: two solid charges climb the posts on the tubas' corners, a notch a beat
        for post in np.array((0, 2)) + (sc.scene + hands) % 2:
            idx, along = s["ways"][2 * post + 8 * hands]
            full = 0.25 + 0.55 * (1 - np.ceil(max(sc.togo, 0.0)) / 16)
            rgb[idx[:np.searchsorted(along, full)]] = ink[post] * paper

    # --- the skirt, a jerk a beat ----------------------------------------------
    s["step"] += (s["goal"] - s["step"]) * (1 - np.exp(-step / 0.10))
    if not calm and not bang and not hush and (not storm or "S" in on):
        # On the road all of it moves. Behind the band just two sides do, taking turns
        sides = [(sc.scene + s["goal"] // 4) % 2 + v for v in (0, 2)] if storm else [1, 2, 0, 3][:1 + act]
        for e in sides:
            idx, along = s["skirt"][hands][e]
            u = 3 * (e + along) - 0.5 * s["step"]
            block = np.floor(u).astype(int)
            lit = (u - block < 0.46)
            rgb[idx[lit]] = ink[block[lit] % 4] * (0.8 if storm else 0.6) * dim

    # --- tubas -------------------------------------------------------------------
    notes = -1
    if sc.drop:
        s["bell"][:] = 1.4  # both at once, wide open on the beat
        s["push"][:] = 2.0
    if h.note:
        s["turn"] ^= 1
        s["push"][s["turn"]] = max(s["push"][s["turn"]], 6.5)
        s["tone"][s["turn"]] += 1
        notes = s["turn"]
    s["rest"] = 0.0 if h.on else s["rest"] + step
    big = "C" in on and not hush  # just tubas and cannons in this scene, so they fill the posts
    puff = storm and s["rest"] > 1.5  # no growl to follow: they keep time, oom for two beats, pah for two
    for i in (0, 1):  # a bouncy spring, held open while the note is
        goal = (0.95 if big else 0.62) if storm else 0.0  # in the drop the other one stays puffed up
        if bang:
            goal = 1.5
        elif h.on and i == s["turn"] and not calm:
            goal = max(0.72 + 0.78 * h.level, 1.2 * big)
        elif puff and i == s["goal"] // 2 % 2:
            goal = 1.2
        for _ in range(3):
            d = min(step, 0.3) / 3
            s["push"][i] += (90 * (goal - s["bell"][i]) - 9 * s["push"][i]) * d
            s["bell"][i] += s["push"][i] * d
        s["bell"][i] = np.clip(s["bell"][i], 0, 1.55)
        s["push"][i] = np.clip(s["push"][i], -14, 14)
    horns = rgb * 0
    loud = f.knob["tuba"] * (1.0 if storm else 0.55 if act >= 1 else 0.0) * sc.hero_light
    corners = (sc.scene + (1 if hands else 2)) % 4
    roam = hands and not balls and not hush  # dizzy tubas walk round, always across from each other, unless there's a ball to catch
    dyes = ((0, 2), (1, 0), (0, 1), (2, 1), (0, 2), (1, 0))[min(max(sc.drops, 1), 6) - 1]
    if loud > 0:
        for i in (0, 1):
            size = float(s["bell"][i])
            if size < 0.12:
                continue
            # Oom and pah sit across from each other
            at = RING[(corners + 2 * i + (s["tone"].sum() // 2 if roam else 0)) % 4] ^ flip
            gap = s["gap"][:, at]
            near = np.flatnonzero(gap < size)
            far = gap[near] / size  # a fat throat, a gap (none when they blow up big), a pale rim
            hue = ink[dyes[i]]
            shade = ((far < 0.30) | (far > (0.30 if bang or big else 0.42)) & (far < 0.72)).astype(np.float32)
            rim = far > 0.84
            horns[near] = np.where(rim[:, None], 0.25 * hue + 0.75 * c["eye"], shade[:, None] * hue)

    # --- eyes ----------------------------------------------------------------------
    s["blink"] += step
    s["pop"] = 1.0 if f.pad["boggle"].held else s["pop"] * np.exp(-step / 2.5)
    s["look"] += (s["aim"] - s["look"]) * (1 - np.exp(-step / 0.12))
    doze = calm and sc.drops > 0
    want = 0.80 - 0.5 * min(1.0, sc.calm / 40) if doze else 0.62 + 0.12 * np.sin(s["beats"] / 5) if calm else 0.0 if storm else 0.35
    if s["blink"] < 0.5:
        want = 1.0
    if f.pad["boggle"].held:  # wide awake, whatever the float is up to
        want = 0.0
    s["lid"] += (want - s["lid"]) * (1 - np.exp(-step / 0.12))
    seen = not storm or f.pad["boggle"].held or "E" in on or "D" in on
    if seen and (f.pad["boggle"].held or act >= 1 or ear.drive < 0.4 or s["beats"] > 24):
        side = (sc.scene // (1 if storm else 2) + 1) % 4
        for i in (0, 1):
            if i and not f.pad["boggle"].held and (act < 2 and not calm or doze or hush):
                continue  # just one eye peeking to begin with, and one enormous one asleep
            look, size = s["look"].copy(), 0.66 + 0.24 * s["pop"] + 0.05 * ear.thump * storm
            if "D" in on:  # dizzy, each its own way, one bigger than the other
                turn = s["beats"] * np.pi / 2 * (1 - 2 * i)
                look, size = 0.95 * np.array([np.cos(turn), np.sin(turn)]), size * (1.15 - 0.35 * (i ^ sc.scene & 1))
            if calm:
                look = np.array([np.sin(s["beats"] / 6), -0.5])
                size = 1.45 if doze else size
            eyeball(rgb, s, c, RING[(side + i) % 4] ^ 2 ^ flip, size, look, s["lid"],
                    f.knob["eyes"] * (0.9 if doze else 0.55 if calm else 0.8 * dim + 0.2), c["lime"] if i ^ hands else c["pink"], up)

    # --- the beach ball ------------------------------------------------------------
    if ear.beat and s["goal"] % 8 == 4 and balls and not bang:
        s["swap"] ^= 1
    juggle(s, (corners, corners + 2), notes, ear.beat, min(step, 0.3))
    size = 0.74 + 0.05 * ear.thump + 0.72 * np.exp(-sc.since / 0.8)  # it lands huge
    caught = [beachball(rgb, s, c, i, size, up, 1.0) for i in range(balls)]

    rgb *= 0.6 + 0.4 * sc.storm  # the parade is still coming up the road
    rgb *= sc.light * min(1.0, 0.25 + 3 * f.energy)
    on = horns.max(axis=1) > 0
    rgb[on] = horns[on] * loud
    for near in caught:  # where ball and bell are in the same place they turn lime, stripes and all
        both = near[on[near]]
        rgb[both] = c["lime"] * loud if dyes[0] != 1 and dyes[1] != 1 else c["eye"] * loud
