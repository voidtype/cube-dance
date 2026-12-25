"""A paint shop swatch wall that can't settle. Two colours argue over a cube cut into hard paint chips,
with black card between them, and every eight bars they throw the pair out and try another.

The voice is the ditherer: each syllable opens a bright three-armed corner, then the next one opens the
corner diagonally across, so the song answers itself across the cube. High notes take the top corners.
The intro is one edge with one chip of each colour, trading places; then two edges, then four.
A breakdown is two soft drops of wet paint circling, and where they meet they make a third colour.
In the drop the two colours charge in from opposite sides along four edges and collide. Each beat one
shoves the other back, and the line between them never stays put. Later the argument changes shape: chips
that switch sides one by one, two turning crates that mix where they cross, and a tilting line of truce.
The second drop has all three directions arguing at once, one after the other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, skin, turned

API = 1
SONG = {"title": "05. Why Won't You Make Up Your Mind_ (Vinyl)", "artist": "", "bpm": 129, "seconds": 198}
SWATCHES = {"tangerine": "#ff5a08", "lagoon": "#00a8a0", "mustard": "#f2a900", "violet": "#6a20e0",
            "flamingo": "#ff2f78", "bottle": "#08a040", "cream": "#fff0cc"}
KNOBS = {"doubt": Knob(1.0, 0, 1.6), "voice": Knob(1.0, 0, 1.4)}
PADS = {"change your mind": Pad("fire", "flamingo")}
PAIRS = (("tangerine", "lagoon"), ("mustard", "violet"), ("flamingo", "bottle"))
CHIPS = 6  # to an edge


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = p[np.arange(cube.n), axis]
    cell = np.clip(((along + 1) / 2 * CHIPS).astype(int), 0, CHIPS - 1)
    within = (along + 1) / 2 * CHIPS - cell
    chip = at.edge * CHIPS + cell
    heart = np.stack([p[chip == i].mean(axis=0) for i in range(12 * CHIPS)])
    rng = cube.rng
    return {"hero": Hero("voice", 280, 1000), "score": Score(fade=False), "at": at, "p": p, "axis": axis,
            "along": along, "chip": chip, "card": ((within > 0.07) & (within < 0.93)).astype(np.float32),
            "within": within, "heart": heart, "side": (heart[:, 0] > 0), "turned": np.full(12 * CHIPS, 9.0),
            "shown": rng.random(12 * CHIPS), "rng": rng, "line": 0.0, "push": 0.0, "turn": 0.0,
            "beats": 0, "changed": 0, "wipe": 9.0, "says": [], "word": 0, "thump": 0.0}


def clear(s):
    s["says"].clear()
    s.update(line=0.0, push=0.0, thump=0.0, wipe=9.0)


def render(f, rgb):
    st, g, h = f.state, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        clear(st)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    doubt, storm = f.knob["doubt"], float(np.clip((s.storm - 0.6) / 0.3, 0, 1))  # a verse stays sparse
    st["turn"] += beats * (-1 if f.reverse else 1)
    st["wipe"] += beats
    st["turned"] += beats
    st["thump"] *= np.exp(-beats / 0.4)
    if ear.beat:
        st["beats"] += 1
        st["thump"] = 1.0
        # They take turns shoving, and sometimes one gets two goes
        st["push"] = (1, -1, 1, 1, -1, 1, -1, -1)[st["beats"] % 8] * (0.22 + 0.33 * st["rng"].random()) * doubt
        if st["beats"] % 32 == 0:
            st["changed"], st["wipe"] = st["changed"] + 1, 0.0
        # A few chips go over to the other side
        go = st["rng"].integers(0, 12 * CHIPS, 9)
        st["side"][go] = ~st["side"][go]
        st["turned"][go] = 0.0
    if s.drop or f.pad["change your mind"].pressed:
        st["changed"], st["wipe"] = st["changed"] + 1, 0.0
        st["beats"] = 0
    st["line"] += (st["push"] - st["line"]) * (1 - np.exp(-beats / 0.12))

    c = f.colour
    now = [c[n] for n in PAIRS[st["changed"] % 3]]
    a, b = now
    mix = c["cream"] * 0.35 + 0.65 * np.maximum(a, b)
    axis, along, card = st["axis"], st["along"], st["card"]
    hit = 0.62 + 0.38 * st["thump"]

    # Intro, verse and outro: a few edges, two chips on each, trading places
    quiet = (1 - storm) * min(1.0, s.drive * 1.5) * alive
    if quiet > 0.02:
        act = min(2, s.opened // 32) if not s.drops else 2
        stay = st["beats"] // 8
        ways = np.array([(stay * 5 + 3) % 12, (stay * 5 + 9) % 12, (stay * 5 + 6) % 12, (stay * 5) % 12])[:1 << act]
        on = np.isin(g.edge, ways)
        swing = st["line"] * 1.6
        one = on * (np.abs(along - 0.5 - swing * 0.5) < 0.2)
        two = on * (np.abs(along + 0.5 - swing * 0.5) < 0.2)
        rgb += np.outer(one * quiet * card * hit * 1.15, a) + np.outer(two * quiet * card * hit * 1.15, b)

    # Breakdown: two drops of wet paint, and the colour they make together
    float_ = (1 - min(1.0, s.drive * 1.5)) * (1 - storm) * alive
    if float_ > 0.02:
        w = st["turn"] * 2 * np.pi / 16
        where = np.array([np.cos(w), 0.8 * np.sin(0.63 * w), np.sin(w)]) * 0.95
        near = 0.35 * np.sin(w / 2.3)
        one = inside(ball(f.cube.xyz - where, 0.75), 0.05)
        two = inside(ball(f.cube.xyz + where * near * 2, 0.75), 0.05)
        both = one * two
        rgb += (np.outer(one - both, a) + np.outer(two - both, b) + np.outer(both, mix)) * (0.6 * float_)

    # The argument
    if storm > 0.02:
        order = (0, 1, 2, 3) if s.drops < 2 else (4, 2, 3, 1) if s.drops % 2 == 0 else (3, 0, 1, 2)
        scene = order[s.scene % 4]
        if s.since < 16:
            scene = 0 if s.drops % 2 else 4
        power = storm * alive * hit
        if scene in (0, 4):  # a shoving match along four edges
            way = s.drops % 3 if scene == 0 else (st["beats"] // 4) % 3
            shut = min(1.0, s.since / 0.5) ** 2  # they come in from the ends and collide
            gap = 1 - shut
            rope = axis == way
            line = st["line"] * np.where(g.edge % 2 == 0, 1, -0.6 if scene == 4 else 1)
            left, right = rope * (along < line - gap - 0.03), rope * (along > line + gap + 0.03)
            deep = np.clip(1.15 - 0.55 * np.abs(along - line), 0.35, 1)
            rgb += np.outer(left * card * deep * power, a) + np.outer(right * card * deep * power, b)
            spark = rope * (np.abs(along - line) < 0.05 + 0.10 * st["thump"]) * (gap < 0.1)
            rgb += np.outer(spark * power, c["cream"])
            # Whoever is losing gets its end square lit, thin and dark
            back = np.where(st["push"] > 0, st["p"][:, way] > 0.9, st["p"][:, way] < -0.9) & ~rope
            rgb += np.outer(back * card * 0.45 * power, b if st["push"] > 0 else a)
        elif scene == 1:  # chips changing sides one by one, each wiped over with a fresh coat
            late = st["turned"][st["chip"]]
            fresh = st["within"] < late * 2.5
            side = st["side"][st["chip"]] == fresh
            show = (st["shown"][st["chip"]] + 0.13 * (st["beats"] // 4)) % 1.0 < 0.34
            show = show | (late < 1.5)
            lit = show * card * (0.6 + 0.6 * np.exp(-late)) * power
            rgb += np.outer(lit * side, a) + np.outer(lit * ~side, b)
        elif scene == 2:  # two crates, turning against each other
            w = st["turn"] * 2 * np.pi / 32
            off = 0.55 + 0.35 * st["line"]
            one = box(turned(f.cube.xyz, w, 0.5, 0.2, (off, 0.35, 0)), 0.95, 0.8, 0.95)
            two = box(turned(f.cube.xyz, -w, -0.4, 0.3, (-off, -0.35, 0)), 0.95, 0.8, 0.95)
            i, j = inside(one), inside(two)
            both = i * j
            rgb += (np.outer((i - both) * card, a) + np.outer((j - both) * card, b)) * (0.8 * power)
            rgb += np.outer(both * power, mix)
        else:  # a tilting line of truce, one colour above it and the other below
            w = st["turn"] * 2 * np.pi / 16
            n = np.array([0.8 * np.cos(w), 0.75, 0.8 * np.sin(w)])
            d = st["p"] @ (n / np.linalg.norm(n)) - 0.5 * st["line"]
            rgb += np.outer((d > 0.07) * (d < 0.48) * card * power, a)
            rgb += np.outer((d < -0.07) * (d > -0.48) * card * power, b)
            rgb += np.outer(skin(d, 0.05) * power, c["cream"])

    # A change of mind: a cream roller goes over the old pair along one edge direction
    if st["wipe"] < 1.0:
        roll = np.abs(st["p"][:, st["changed"] % 3] - (2.4 * st["wipe"] - 1.2)) < 0.07
        rgb += np.outer(roll * alive * 0.9, c["cream"])

    # The voice, one corner and then the one across from it
    rgb *= 1 - 0.5 * h.shine
    # A long word can't settle either: it crosses over every other beat
    if h.note or h.on and ear.beat and st["beats"] % 2 == 0 and h.since > 1.5 * s.span:
        st["word"] += 1
        w = st["word"]
        low = (w // 8) % 2
        # corner numbers are x, y, z bits; ^ 5 swaps x and z
        n = (4 if low else 1) + (2 if h.pitch > 0.45 else 0)
        n = n if w % 2 else n ^ 5
        st["says"] = st["says"][-2:] + [[n, 0.0, w % 2]]
    for say in st["says"]:
        if not (h.on and say is st["says"][-1]):
            say[1] += beats
        glow = np.exp(-say[1] / 0.45)
        if glow < 0.04:
            continue
        reach = (0.16 + 0.26 * h.level) * f.size if say is st["says"][-1] else 0.16 + 0.2 * glow
        arm = inside(g.gaps[:, say[0]] - reach, 0.012) * glow * alive * f.knob["voice"]
        tone = c["cream"] * 0.32 + 0.85 * (a if say[2] else b)
        rgb *= (1 - np.minimum(arm, 1))[:, None]
        rgb += np.outer(arm, tone)
