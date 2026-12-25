"""A slapstick superhero comic, printed on a cube in cape red, tights blue and POW yellow.

The rap is the hero. In the verses a white-headed flier tears round the frame and every syllable
snaps a new hard red fold off the shoulders, which streams back down the cape: the words fly past
in order. A blue sidekick scrambles after, lurching on the snare, and after the first drop repeats
the words in blue, late. Every sixteen beats they collide (a small jagged BONK) and run back the
other way, over a lit skyline. Every other eight bars the whole city hangs upside down.
Intro: a phone box spins for the costume change, just red and blue slits sliding along the rails.
Drop: a white-hot spiky POW lands whole on the beat in one bottom corner, yellow with a red rim,
then hollows, and four beats later the punch is returned from the opposite corner. The second drop
is both at once, a red-rimmed and a blue-rimmed burst head to head.
The chorus turns a page every eight bars: a giant yellow-lined cape swooping through the frame,
halftone panels cut on the snare, a fist fight of BIFFs round the corners, then two capes, red
against blue, yellow only where they cross. They stream between two solid lit masts, whole facing posts.
Bridge: the city goes dark under two blue searchlights, tall slabs sweeping opposite ways, yellow
where they cross, hunting the red cape. Outro: the phone box
is back. Breakdown: the flier hangs, cape drifting, under one slow turning light.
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
            "corner": 2 * x + z, "mast": (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7),
            "way_round": np.arctan2(at.x, at.z), "pads": 0,
            "octant": 4 * x + 2 * (at.y > 0) + z,
            "pos": 0.0, "way": 1, "here": cube.corner_xyz[1], "lag": 1.5, "bonk": 0, "stars": [], "folds": [], "beats": 0.0,
            "panel": 0, "drops": 0, "spin": 0.0, "reply": 0.0, "fill": 0.0, "biff": 0, "free": False}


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
    over = q[:, 1] + 0.24 * np.sin(2.6 * q[:, 0] - t)
    return np.abs(over) - 0.42, over > 0.16


def render(f, rgb):
    st, h, g, p, c = f.state, f.state["hero"], f.state["at"], f.cube.xyz, f.colour
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stars"], st["folds"], st["reply"] = [], [], 0.0
    st["beats"] += step
    beats = st["beats"]
    drive = max(s.drive, 0.0)
    calm = float(np.clip((s.calm - 6) / 4, 0, 1))
    intro = s.opened < 12 and s.drops == 0
    chorus = s.storm > 0.6 and s.drops > 0 and not calm
    scene = int(s.scene)
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    outro, bridge = kind == "outro" and s.since > 20, kind == "bridge" and s.since > 20 and s.drops > 0
    chorus = chorus and not outro and not bridge
    # No sections from the deck and no drop heard: after every two verse pages, a chorus on the beat
    free = not kind and not s.drops and not intro and not calm and scene % 4 > 1
    punch = free and not st["free"]
    st["free"], chorus = free, chorus or free
    if chorus:  # a page of the comic every eight bars
        show = ("cape", "panels", "fight", "capes")[scene % 4] if s.drops % 2 else ("capes", "fight", "panels", "cape")[scene % 4]
    else:
        show = "box" if intro or outro else "beams" if bridge else "chase"

    # --- who is where
    lap = (scene // 2 + s.drops) % 2
    st["pos"] = (st["pos"] + st["way"] * step * (0.10 + 0.45 * drive + 0.5 * ear.crack * drive)) % 8
    st["fill"] += (h.level - st["fill"]) * (1 - np.exp(-f.dt / (0.05 if h.level > st["fill"] else 0.22)))
    # Each syllable is a fold [near end, far end] in edges behind the head. It grows while it's
    # sung, then lets go and streams away.
    folds, blow = st["folds"], step * (0.9 - 0.55 * calm)
    if h.note:
        folds.append([0.0, 0.12, True])
    for i, one in enumerate(folds):
        one[2] = one[2] and i == len(folds) - 1 and h.on and one[1] < 0.75
        one[0] += 0.0 if one[2] else blow
        one[1] += blow
        if i < len(folds) - 1:
            one[0] = max(one[0], 0.10)
    st["folds"] = [one for one in folds if one[0] < 3.3][-12:]
    st["lag"] = 3.9 + 0.7 * np.sin(beats * np.pi / 8) - 0.45 * ear.crack
    if ear.beat and ear.beats // 16 != st["bonk"]:
        st["bonk"] = ear.beats // 16
        if show == "chase" and not calm:
            st["stars"].append([spot(f.cube, lap, st["pos"]), 0.0, 0.8, "pow", "cape"])
            st["way"], st["folds"] = -st["way"], []
    if ear.snap:
        st["panel"] += 1
    if s.drop or punch or f.pad["POW"].pressed:
        st["pads"] = 0 if s.drop else st["pads"] + int(f.pad["POW"].pressed)  # each press lands somewhere new
        st["here"] = f.cube.corner_xyz[(1, 4, 5, 0)[(s.drops + st["pads"]) % 4]]
        st["stars"] = [[st["here"], 0.0, 2.75, "pow", "cape"]]
        if s.drops and s.drops % 2 == 0:  # head to head
            st["stars"] = [[st["here"], 0.0, 2.25, "pow", "cape"], [-st["here"], 0.0, 2.25, "pow", "tights"]]
        st["reply"], st["folds"] = 4.0, []
    if st["reply"] > 0:  # four beats later the punch is returned from the opposite corner
        st["reply"] -= step
        if st["reply"] <= 0:
            away = -st["here"]
            if s.drops and s.drops % 2 == 0:
                away = away * np.array([1, -1, 1])
                st["stars"].append([-away, 0.0, 1.9, "pow", "tights"])
            st["stars"].append([away, 0.0, 2.3 if s.drops % 2 else 1.9, "pow", "cape"])
    if show == "fight" and ear.beat and s.since > 6:  # a fist lands on every beat, never twice in one place
        st["biff"] += 1
        k = st["biff"]
        where = f.cube.corner_xyz[(0, 1, 4, 5, 7, 6, 3, 2)[k % 8]]
        st["stars"].append([where, 0.0, 1.45, ("cape", "tights", "pow")[k % 3], ("pow", "ink", "cape")[k % 3]])
        st["stars"].append([-where, 0.0, 1.1, ("tights", "cape", "tights")[k % 3], "pow"])  # and one back

    # --- the skyline, banking under the flier
    if show not in ("box", "beams"):
        flip = -1.0 if show == "chase" and scene % 2 else 1.0  # the flier is upside down, or the city is
        bank = 0.22 * np.sin(beats * np.pi / 16)
        city = (p[:, 1] * flip < st["roof"] + bank * g.x) & st["pane"] & (st["window"] < 0.55)
        glow = (0.0 if chorus else 0.42) * (1 - 0.85 * calm) * (0.55 + 0.45 * ear.thump)
        rgb += (city * glow)[:, None] * c["window"]

    # --- the phone box: a costume change
    if show == "box":
        st["spin"] += step * (0.35 + 1.4 * ear.thump)
        q = turned(p, st["spin"])
        wall = skin(box(q, 1.02, 3.0, 1.02), 0.26 if outro else 0.18) * (0.6 + 0.4 * max(h.level, ear.thump))
        side = np.abs(q[:, 0]) > np.abs(q[:, 2])
        rgb += (wall * side)[:, None] * c["cape"] + (wall * ~side)[:, None] * c["tights"]

    if calm:  # one searchlight looking for them
        beam = inside(cone(turned(p, beats * np.pi / 16, 1.15, 0, (0, -1.3, 0)), 0.26), 0.02)
        rgb += (beam * 0.5 * calm)[:, None] * c["ink"]

    if show == "beams" and not calm:  # two searchlights sweep over a dark city
        swing = beats * np.pi / 16
        one, two = (inside(np.abs((st["way_round"] - to + np.pi) % (2 * np.pi) - np.pi) - 0.50, 0.03)
                    for to in (swing, 0.8 - swing))
        both = one * two
        rgb += ((one + two) * (1 - both))[:, None] * c["tights"]
        rgb += both[:, None] * c["pow"]

    voice = 0.45 + 0.55 * st["fill"]
    if show in ("cape", "capes"):
        swing = beats * np.pi / 8
        d, lining = sheet(p, beats * np.pi / 2, swing * 0.5, 0.75 * np.sin(swing), 0.55 * np.cos(swing))
        red = inside(d)
        if show == "cape":
            rgb += (red * voice * ~lining)[:, None] * c["cape"] + (red * lining * voice)[:, None] * c["pow"]
        else:
            d, _ = sheet(p, beats * np.pi / 2 + 2, -swing * 0.5 + 1.6, -0.75 * np.sin(swing), -0.55 * np.cos(swing))
            blue = inside(d)
            both = red * blue
            rgb += (red * (1 - both) * voice)[:, None] * c["cape"]
            rgb += (blue * (1 - both) * voice)[:, None] * c["tights"] + both[:, None] * c["pow"]
        # The masts the capes stream from: two whole posts facing, stepping round every eight beats
        k = int(beats // 8) % 4
        for n, paint in ((k, "cape"), ((k + 2) % 4, "pow" if show == "cape" else "tights")):
            mast = st["mast"] & (st["corner"] == (0, 1, 3, 2)[n])
            rgb[mast] = c[paint] * (0.6 + 0.4 * st["fill"])
    elif show == "panels":  # comic panels: the dots swell with the voice
        n = st["panel"]
        a, b = (n * 3) % 8, (n * 3 + 7) % 8
        dots = np.clip((0.32 + 0.62 * st["fill"] - st["dot"]) / 0.12, 0, 1)
        for panel, paint in ((a, "cape"), (b, "tights"), ((a + 5) % 8, "pow"), ((a + 2) % 8, "cape")):
            rgb += (dots * (st["octant"] == panel) * (0.45 + 0.55 * voice))[:, None] * c[paint]

    rgb *= s.light

    # --- bursts, over everything and with ink-hard sides
    for one in st["stars"]:
        one[1] += step
        age, size = one[1], one[2]
        life = 6.0 if size > 1.5 else 1.8
        r = size * (1 - 0.22 * np.exp(-age * 5))  # lands whole on the beat, then swells
        d = star(p, one[0], r, 0.25 * np.floor(age * 2))
        hole = np.clip((age / life - 0.3) / 0.7, 0, 1) * 1.25 * size
        far = np.sqrt(np.square(p - one[0]).sum(axis=1))
        lit = inside(d) * (far > hole)
        rim = lit * (d > -0.13)
        hot = lit * (d < -0.55 * r) * (age < 1.5)  # white in the middle while it's fresh
        fade = min(1.0, (life - age) * 2) if age < life else 0.0
        fade *= 1.0 if size > 1.5 else s.light
        rgb *= (1 - inside(d - 0.10) * (far > hole - 0.10) * fade)[:, None]  # a black ink line round it, the page showing through the hole
        rgb += ((lit - rim) * (1 - hot) * fade)[:, None] * c[one[3]] + (rim * fade)[:, None] * c[one[4]]
        rgb += ((lit - rim) * hot * fade)[:, None] * c["ink"]
    st["stars"] = [one for one in st["stars"] if one[1] < (6.0 if one[2] > 1.5 else 1.8)]

    # --- the flier, the cape and the sidekick
    if show in ("chase", "beams") and s.since > 3:
        u = st["laps"][lap]
        on = u >= 0
        back = ((st["pos"] - u) * st["way"]) % 8
        cape = on & (back < 0.45 + 0.9 * calm)
        for near, far, _ in st["folds"]:
            cape |= on & (back >= near) & (back < min(far, 3.4))
        shade = 1.0 - 0.18 * back
        lag = ((st["pos"] - st["way"] * st["lag"] - u) * st["way"]) % 8
        chum = on & (lag < 0.42) & (calm < 0.5)
        echo = np.zeros(len(p), bool)
        if s.drops and show == "chase":  # the sidekick has learned the words, and says them late
            for near, far, _ in st["folds"]:
                echo |= on & (lag >= near + 0.5) & (lag < min(far + 0.5, 2.4))
            echo &= calm < 0.5
        head = on & ((back < 0.13) | (back > 7.93))
        rgb *= np.where(cape | chum | echo | head, 0.0, 1.0)[:, None]
        hush = s.light * s.hero_light  # the last beat before a drop is only the white head
        rgb += ((cape & ~head) * shade * hush)[:, None] * c["cape"]
        rgb += ((echo & ~cape & ~head & ~chum) * 0.8 * hush)[:, None] * c["tights"]
        rgb += (chum * np.where(lag < 0.09, 0.0, 0.6 + 0.4 * ear.crack) * hush)[:, None] * c["tights"]
        rgb += ((chum & (lag < 0.09)) * hush)[:, None] * c["pow"]
        rgb += (head * (0.55 + 0.45 * h.level) * s.hero_light)[:, None] * c["ink"]
    np.clip(rgb, 0, 1, out=rgb)
