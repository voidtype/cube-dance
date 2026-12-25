"""A paint shop swatch wall that can't settle. Two colours argue over a cube cut into hard paint chips,
with black card between them, and every eight bars they throw the pair out and try another.

The voice is the ditherer: each syllable opens a bright three-armed corner, then the next one opens the
corner across from it, and the last word runs along the frame as a dot to catch up. High notes go up top.
The intro is one edge with one chip of each colour, changing places and making cream as they pass; then two
edges, then four. After the first chorus the verses belong to two painters who walk the frame leaving wet
chips behind them, over each other's work. A breakdown is two drops of paint circling.
Before a chorus the chips go out one by one until nobody is left holding an opinion: a beat of black. Then
each chorus lands its own way, cream first. One: two colours collide along the posts, and shove. Two: half
the cube says yes, the other half says no, turn about. Three: two crates crash, cream where they cross.
Four: all three directions argue at once, one after the other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, inside, skin, turned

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
            "within": within, "heart": heart,
            "heart_m": np.stack([cube.xyz[chip == i].mean(axis=0) for i in range(12 * CHIPS)]),
            "side": (heart[:, 0] > 0), "turned": np.full(12 * CHIPS, 9.0),
            "shown": rng.random(12 * CHIPS), "rng": rng, "line": 0.0, "push": 0.0, "turn": 0.0,
            "walk": Walkers(cube, 2), "owner": np.zeros(12 * CHIPS, int), "wet": np.full(12 * CHIPS, 9.0),
            "swap": 1.0, "storm": 0.0, "corners": np.asarray(cube.corner_xyz), "beats": 0, "changed": 0,
            "wipe": 9.0, "says": [], "word": 0, "thump": 0.0}


def clear(s):
    s["says"].clear()
    s["wet"][:] = 9.0
    s.update(line=0.0, push=0.0, thump=0.0, wipe=9.0, storm=0.0)


def hop(a, b, t, corners):
    """A dot's place on the way from corner a to corner b along the edges, t from 0 to 1."""
    stops = [a]
    for bit in (4, 1, 2):
        if (a ^ b) & bit:
            stops.append(stops[-1] ^ bit)
    k = min(t, 0.999) * (len(stops) - 1)
    i = int(k)
    return corners[stops[i]] + (corners[stops[min(i + 1, len(stops) - 1)]] - corners[stops[i]]) * (k - i)


def render(f, rgb):
    st, g, h = f.state, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        clear(st)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    alive = min(1.0, 3 * f.energy)
    doubt, storm = f.knob["doubt"], float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    song = f.track.phrase if f.track else None
    if song and song.kind != "chorus" and s.since > 4:
        storm = 0.0  # a verse stays sparse, however lately the chorus was
    st["storm"] = storm = 1.0 if s.drop else float(st["storm"] + (storm - st["storm"]) * (1 - np.exp(-beats / 0.25)))
    st["turn"] += beats * (-1 if f.reverse else 1)
    st["wipe"] += beats
    st["wet"] += beats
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
        st["changed"], st["wipe"] = st["changed"] + 1, 9.0 if s.drop else 0.0
        st["beats"], st["turn"] = 0, 4.0  # the crates crash on a post
    st["line"] += (st["push"] - st["line"]) * (1 - np.exp(-beats / 0.12))

    c = f.colour
    now = [c[n] for n in PAIRS[st["changed"] % 3]]
    a, b = now
    mix = c["cream"] * 0.35 + 0.65 * np.maximum(a, b)
    axis, along, card = st["axis"], st["along"], st["card"]
    hit = 0.62 + 0.38 * st["thump"]

    # Intro and first verses: a few edges, two chips on each, changing places
    quiet = (1 - storm) * min(1.0, s.drive * 1.5) * alive
    if quiet > 0.02 and not s.drops:
        act, stay = min(2, s.opened // 32), st["beats"] // 8
        ways = np.array([(stay * 5 + 3) % 12, (stay * 5 + 9) % 12, (stay * 5 + 6) % 12, (stay * 5) % 12])[:1 << act]
        on = np.isin(g.edge, ways)
        st["swap"] += ((1 if st["beats"] // 2 % 2 else -1) - st["swap"]) * (1 - np.exp(-beats / 0.3))
        spot = 0.58 * st["swap"] + 0.35 * st["line"]
        one, two = on * (np.abs(along - spot) < 0.2), on * (np.abs(along + spot) < 0.2)
        meet = one * two
        rgb += np.outer((one ^ two) * one * (quiet * hit), a) + np.outer((one ^ two) * two * (quiet * hit), b)
        rgb += np.outer(meet * quiet, c["cream"])
    # Later verses: two painters walk the frame, and the chips behind them stay wet for a while
    elif quiet > 0.02:
        st["walk"].move(np.array([0.42, 0.31]) * beats * doubt)
        spots = st["walk"].at
        for k in (0, 1):
            by = np.linalg.norm(st["heart_m"] - spots[k], axis=1) < 0.26
            st["owner"][by], st["wet"][by] = k, 0.0
        wet, who = st["wet"][st["chip"]], st["owner"][st["chip"]]
        lit = (wet < 3.2) * card * np.where(wet < 0.4, 1.0, 0.5) * (quiet * hit)
        rgb += np.outer(lit * (who == 0), a) + np.outer(lit * (who == 1), b)
        for k in (0, 1):
            rgb += np.outer(inside(ball(f.cube.xyz - spots[k], 0.13), 0.015) * quiet, c["cream"])

    # Breakdown: two drops of wet paint, and the colour they make together
    float_ = (1 - min(1.0, s.drive * 1.5)) * (1 - storm) * alive
    if float_ > 0.02:
        w = st["turn"] * 2 * np.pi / 16
        where = np.array([np.cos(w), 0.8 * np.sin(0.63 * w), np.sin(w)]) * 0.95
        near = 0.35 * np.sin(w / 2.3)
        one = inside(ball(f.cube.xyz - where, 0.75), 0.015)
        two = inside(ball(f.cube.xyz + where * near * 2, 0.75), 0.015)
        both = one * two
        rgb += (np.outer(one - both, a) + np.outer(two - both, b) + np.outer(both, mix)) * (0.6 * float_)

    # The argument
    if storm > 0.02:
        act = (max(s.drops, 1) - 1) % 4
        scene = ((0, 1, 2, 3), (3, 0, 1, 2), (2, 3, 1, 0), (4, 1, 4, 2))[act][s.scene % 4]
        new = s.since
        slam = float(np.clip(1.5 - new, 0, 1))  # the first beat, then half a beat to let go
        power = storm * alive * max(hit * 0.85, slam)
        if act == 1 and new < 8:  # half the cube says yes, the other half says no
            k = int(new)
            yes = k % 2 == 0
            n = np.array([(1, 0.55, 0.7), (-1, -0.55, -0.7), (0.7, -0.55, -1), (-0.7, 0.55, 1)][k % 4])
            d = st["p"] @ (n / np.linalg.norm(n))
            tone = a if yes else b
            say = (d > 0.12) * (d < 1.05 - 0.5 * min(1.0, new % 1.0)) * card
            rgb += np.outer(say * alive * (1.0 if k == 0 else 0.8), tone + (c["cream"] - tone) * slam)
        elif scene in (0, 4):  # a shoving match along four edges
            way = 1 if scene == 0 else st["beats"] // (1 if new < 4 else 2) % 3
            rope = axis == way
            line = st["line"] * np.where(g.edge % 2 == 0, 1, -0.6 if scene == 4 else 1)
            left, right = rope * (along < line - 0.03), rope * (along > line + 0.03)
            deep = np.clip(1.15 - 0.55 * np.abs(along - line), 0.35, 1)
            rgb += np.outer(left * card * deep * power, a) + np.outer(right * card * deep * power, b)
            # They hit so hard that the paint goes cream, and it shrinks back to the line between them
            burst = 0.92 * float(np.clip(1.35 - new, 0, 1)) if scene == 0 else 0.0
            if scene == 4 and new < 4:
                burst = 0.92 * float(np.clip(1.35 - new % 1.0, 0, 1))
            spark = rope * (np.abs(along - line) < max(0.05 + 0.10 * st["thump"], burst))
            rgb *= (1 - spark)[:, None]
            rgb += np.outer(spark * max(power, slam), c["cream"])
            # Whoever is losing gets one end of the wall behind it, and only one
            back = np.where(st["push"] > 0, st["p"][:, way] > 0.9, st["p"][:, way] < -0.9) & ~rope
            back &= g.edge % 4 == st["beats"] // 2 % 4
            rgb += np.outer(back * card * 0.7 * power, b if st["push"] > 0 else a)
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
            off = 0.42 + 0.3 * st["line"] - 0.3 * slam
            # Where they cross walks up a post, along the top, down the next one
            mid = np.array([np.cos(w), 0.0, np.sin(w)]) / max(abs(np.cos(w)), abs(np.sin(w)))
            mid[1] = np.cos(2 * w)
            over = np.array([-np.sin(w), 0.8, np.cos(w)]) * off
            big = 0.85 + 0.4 * slam  # they swell where they hit, then spring apart
            one = box(turned(f.cube.xyz, w, 0.5, 0.2, mid + over), big, big + 0.2, big)
            two = box(turned(f.cube.xyz, -w, -0.4, 0.3, mid - over), big, big + 0.2, big)
            i, j = inside(one, 0.012), inside(two, 0.012)
            both = i * j
            rgb += (np.outer((i - both) * card, a) + np.outer((j - both) * card, b)) * power
            rgb += np.outer(both * power, c["cream"])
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

    # Before a chorus the chips give up one by one, then a beat of black
    hush = 1.0
    if s.togo < 8:
        rgb *= (st["shown"][st["chip"]] < (s.togo - 1.2) / 6)[:, None]
        hush = float(np.clip((s.togo - 0.6) / 0.6, 0.0, 1))

    # The voice, one corner and then the one across from it
    rgb *= 1 - 0.55 * h.shine * float(np.clip(s.since - 1, 0, 1))
    # A long word can't settle either: it crosses over every other beat
    if h.note or h.on and ear.beat and st["beats"] % 2 == 0 and h.since > 1.5 * s.span:
        st["word"] += 1
        w = st["word"]
        low = (w // 8) % 2
        # corner numbers are x, y, z bits; ^ 5 swaps x and z
        n = (0 if low else 1) + (2 if h.pitch > 0.45 else 0)
        n = n if w % 2 else n ^ 5
        came = st["says"][-1][0] if st["says"] else n ^ 5
        st["says"] = st["says"][-2:] + [[n, 0.0, w % 2, came, 0.0]]
    for say in st["says"]:
        say[4] += beats
        if not (h.on and say is st["says"][-1]):
            say[1] += beats
        glow = np.exp(-say[1] / 0.45)
        if glow < 0.04:
            continue
        reach = (0.16 + 0.26 * h.level) * f.size if say is st["says"][-1] else 0.16 + 0.2 * glow
        arm = inside(g.gaps[:, say[0]] - reach, 0.012) * glow * alive * hush * f.knob["voice"]
        tone = c["cream"] * 0.32 + 0.85 * (a if say[2] else b)
        rgb *= (1 - np.minimum(arm, 1))[:, None]
        rgb += np.outer(arm, tone)
    # The last word runs after the new one
    if st["says"] and st["says"][-1][4] < 1.0 and hush > 0:
        n, _, _, came, late = st["says"][-1]
        dot = inside(ball(f.cube.xyz - hop(came, n, late, st["corners"]), 0.15), 0.015)
        rgb *= (1 - dot)[:, None]
        rgb += np.outer(dot * alive * hush * f.knob["voice"], c["cream"])
