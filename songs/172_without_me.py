"""A slapstick superhero comic, printed on a cube in cape red, tights blue and POW yellow.

The rap is the hero. In the verses a white-headed flier tears round the frame and every syllable fills
the red cape behind it, folds flapping; a blue sidekick scrambles after, lurching on the snare. Every
sixteen beats they collide (a small jagged BONK) and run back the other way, over a skyline that banks.
Intro: a phone box spins for the costume change, just red and blue slits sliding along the rails.
Drop: a spiky yellow POW bursts from one bottom corner, red-rimmed, then hollows, and four beats later
the punch is returned from the opposite corner. The chorus is a giant
cape sheet swooping through the frame, then comic panels cut on the snare, whose halftone dots swell
with the voice. From the second drop there are two capes, red against blue, yellow only where they cross.
Breakdown: the city goes dark and the flier hangs, cape drifting, under one slow turning searchlight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned, box, cone, inside, skin
from cube_dance.program import Pad

API = 1
SONG = {"title": "Without Me", "artist": "Eminem", "bpm": 112.25, "seconds": 291}
SWATCHES = {"cape": "#FF0812", "tights": "#0830FF", "pow": "#FFC400", "window": "#FF9A18", "ink": "#FFF4E0"}
PADS = {"POW": Pad("fire", "pow")}

LAPS = ((0, 1, 3, 2, 6, 7, 5, 4), (0, 2, 3, 7, 6, 4, 5, 1))  # two ways round all eight corners


def setup(cube):
    laps = []
    for lap in LAPS:
        u = np.full(cube.n, -1.0, np.float32)
        for k in range(8):
            leds, far = cube.route(lap[k], lap[(k + 1) % 8])
            u[leds] = (k + far) % 8
        laps.append(u)
    at = Place(cube)
    p = cube.xyz
    # Square windows: some lit, some never
    cell = np.floor((p + 1.4) / 0.15).astype(int)
    lot = (cell[:, 0] * 73 + cell[:, 1] * 151 + cell[:, 2] * 283) % 509
    tall = np.array([0.9, 0.3, 0.0, 0.0, 0.45, 1.25, 0.0, 0.0])  # roof heights over the corners
    x, z = (at.x > 0).astype(int), (at.z > 0).astype(int)
    roof = -1.3 + tall[4 * x + z]
    gap = ((p.sum(axis=1) + 6) / 0.15) % 1.0
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "at": at, "laps": laps,
            "window": (cube.rng.random(509)[lot]).astype(np.float32), "roof": roof,
            "pane": gap < 0.62, "dot": np.abs(gap - 0.5) * 2,
            "octant": 4 * x + 2 * (at.y > 0) + z,
            "pos": 0.0, "way": 1, "cape": 0.5, "lag": 1.5, "bonk": 0, "stars": [], "beats": 0.0,
            "panel": 0, "drops": 0, "spin": 0.0, "reply": 0.0, "fill": 0.0}


def star(p, middle, r, turn):
    """Metres to the edge of a jagged comic burst."""
    q = p - middle
    angle = np.arctan2(q[:, 1], q[:, 0] + 0.7 * q[:, 2])
    spike = np.abs(((angle / (2 * np.pi) * 11 + turn) % 1.0) * 2 - 1)
    return np.sqrt(np.square(q).sum(axis=1)) - r * (0.62 + 0.62 * spike)


def spot(cube, lap, pos):
    k = int(pos % 8)
    a, b = cube.corner_xyz[LAPS[lap][k]], cube.corner_xyz[LAPS[lap][(k + 1) % 8]]
    return a + (b - a) * (pos % 1.0)


def sheet(p, t, yaw, roll, lift):
    """A cape: a big sheet with a wave running down it."""
    q = turned(p, yaw, 0.0, roll, (0, lift, 0))
    return np.abs(q[:, 1] + 0.24 * np.sin(2.6 * q[:, 0] - t)) - 0.26


def render(f, rgb):
    st, h, g, p, c = f.state, f.state["hero"], f.state["at"], f.cube.xyz, f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stars"], st["cape"], st["reply"] = [], 0.5, 0.0
    st["beats"] += step
    beats = st["beats"]
    drive = max(s.drive, 0.0)
    calm = float(np.clip((s.calm - 6) / 4, 0, 1))
    intro = s.opened < 12 and s.drops == 0
    chorus = s.storm > 0.6 and s.drops > 0 and not calm
    scene = int(s.scene)

    # --- who is where
    lap = (scene // 2 + s.drops) % 2
    st["pos"] = (st["pos"] + st["way"] * step * (0.10 + 0.45 * drive + 0.5 * ear.crack * drive)) % 8
    st["fill"] += (h.level - st["fill"]) * (1 - np.exp(-f.dt / (0.05 if h.level > st["fill"] else 0.22)))
    st["cape"] += (0.35 + 2.3 * st["fill"] - st["cape"]) * (1 - np.exp(-step / 0.5))
    st["lag"] = 3.9 + 0.7 * np.sin(beats * np.pi / 8) - 0.45 * ear.crack
    if ear.beat and ear.beats // 16 != st["bonk"]:
        st["bonk"] = ear.beats // 16
        if not intro and not calm:
            st["stars"].append([spot(f.cube, lap, st["pos"]), 0.0, 0.62])
            st["way"], st["cape"] = -st["way"], 0.0
    if ear.snap:
        st["panel"] += 1
    if s.drop or f.pad["POW"].pressed:
        here = f.cube.corner_xyz[(1, 4, 5, 0)[s.drops % 4]]
        st["stars"] = [[here, 0.0, 2.7]]
        st["reply"] = 4.0
    if st["reply"] > 0:  # four beats later the punch is returned from the opposite corner
        st["reply"] -= step
        if st["reply"] <= 0:
            st["stars"].append([-st["stars"][0][0] if st["stars"] else f.cube.corner_xyz[3], 0.0, 2.2])

    # --- the skyline, banking under the flier
    if not intro:
        bank = 0.22 * np.sin(beats * np.pi / 16)
        city = (p[:, 1] < st["roof"] + bank * g.x) & st["pane"] & (st["window"] < 0.55)
        glow = (0.10 if chorus else 0.34) * (1 - 0.85 * calm) * (0.55 + 0.45 * ear.thump)
        rgb += (city * glow)[:, None] * c["window"]

    # --- the phone box: a costume change
    if intro:
        st["spin"] += step * (0.35 + 1.4 * ear.thump)
        q = turned(p, st["spin"])
        wall = skin(box(q, 1.02, 3.0, 1.02), 0.13) * (0.35 + 0.65 * max(h.level, ear.thump))
        side = np.abs(q[:, 0]) > np.abs(q[:, 2])
        rgb += (wall * side)[:, None] * c["cape"] + (wall * ~side)[:, None] * c["tights"]

    if calm:  # one searchlight looking for them
        beam = inside(cone(turned(p, beats * np.pi / 16, 1.15, 0, (0, -1.3, 0)), 0.26), 0.02)
        rgb += (beam * 0.5 * calm)[:, None] * c["ink"]

    voice = 0.30 + 0.70 * st["fill"]
    show = scene % 3 if chorus else -1
    if show == 0 or show == 2 and s.drops > 1:  # the giant cape
        swing = beats * np.pi / 8
        red = inside(sheet(p, beats * np.pi / 2, swing * 0.5, 0.75 * np.sin(swing), 0.55 * np.cos(swing)))
        rgb += (red * voice)[:, None] * c["cape"]
        if s.drops > 1:
            blue = inside(sheet(p, beats * np.pi / 2 + 2, -swing * 0.5 + 1.6, -0.75 * np.sin(swing), -0.55 * np.cos(swing)))
            both = red * blue
            rgb *= (1 - both)[:, None]
            rgb += (blue * (1 - both) * voice)[:, None] * c["tights"] + both[:, None] * c["pow"]
    elif show == 1:  # comic panels: the dots swell with the voice
        n = st["panel"]
        a, b = (n * 3) % 8, (n * 3 + 7) % 8
        dots = np.clip((0.22 + 0.68 * st["fill"] - st["dot"]) / 0.12, 0, 1)
        for panel, paint in ((a, "cape"), (b, "tights"), ((a + 5) % 8, "pow"), ((a + 2) % 8, "cape")):
            rgb += (dots * (st["octant"] == panel) * (0.45 + 0.55 * voice))[:, None] * c[paint]

    rgb *= s.light

    # --- bursts, over everything and with ink-hard sides
    for one in st["stars"]:
        one[1] += step
        age, size = one[1], one[2]
        life = 6.0 if size > 1 else 1.6
        r = size * (1 - np.exp(-age * 2.8)) + 0.02
        d = star(p, one[0], r, 0.25 * np.floor(age * 2))
        hole = np.clip((age / life - 0.3) / 0.7, 0, 1) * 1.25 * size
        lit = inside(d) * (np.sqrt(np.square(p - one[0]).sum(axis=1)) > hole)
        rim = lit * (d > -0.13)
        fade = min(1.0, (life - age) * 2) if age < life else 0.0
        rgb *= (1 - inside(d - 0.10) * fade)[:, None]  # a black ink line round it
        rgb += ((lit - rim) * fade)[:, None] * c["pow"] + (rim * fade)[:, None] * c["cape"]
    st["stars"] = [one for one in st["stars"] if one[1] < (6.0 if one[2] > 1 else 1.6)]

    # --- the flier, the cape and the sidekick
    if not intro and show not in (0, 1) and s.since > 3:
        u = st["laps"][lap]
        on = u >= 0
        back = ((st["pos"] - u) * st["way"]) % 8
        long = max(0.12, st["cape"] + 0.9 * calm)
        fold = ((back * 3.2 - beats * (2 - 1.5 * calm)) % 1.0) < 0.72
        cape = on & (back < long)
        shade = np.where(fold, 1.0, 0.10) * (0.35 + 0.65 * st["fill"])
        lag = ((st["pos"] - st["way"] * st["lag"] - u) * st["way"]) % 8
        chum = on & (lag < 0.42) & (calm < 0.5)
        head = on & ((back < 0.13) | (back > 7.93))
        rgb *= np.where(cape | chum | head, 0.0, 1.0)[:, None]
        rgb += ((cape & ~head) * shade * s.hero_light)[:, None] * c["cape"]
        rgb += (chum * np.where(lag < 0.09, 0.0, 0.6 + 0.4 * ear.crack) * s.hero_light)[:, None] * c["tights"]
        rgb += ((chum & (lag < 0.09)) * s.hero_light)[:, None] * c["pow"]
        rgb += (head * (0.55 + 0.45 * h.level) * s.hero_light)[:, None] * c["ink"]
    np.clip(rgb, 0, 1, out=rgb)
