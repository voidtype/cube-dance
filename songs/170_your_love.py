"""A love letter in lipstick, sealed with a kiss. Every sung note presses a pair of pink lips onto a
corner, which lands oversized and hot, squashes, then dries to a dark stain. In the verse an unseen hand
writes in violet ink round a black cube; later a second hand answers from the far corner. In the breakdown
two sheets of paper sway down through the dark, pink where they cross. On the drop one whole face rips open
in gold and the ragged tear goes round the cube in four jerks; then the letter is pulled out, and torn up.
The second drop is the reply: one huge crooked kiss smacks down on the beat, biting on gold. It ends with
two mouths, one pink and one violet, that meet on every other beat and burn gold where they touch.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, slab, turned

API = 1
SONG = {"title": "0105 - Your Love", "artist": "", "bpm": 127, "seconds": 230}
SWATCHES = {"lips": "#ff1260", "stain": "#8c0030", "gold": "#ffa514", "ink": "#5420e0", "paper": "#ffe6c8"}
KNOBS = {"kisses": Knob(1.0, 0, 1.5), "gold": Knob(1.0, 0.2, 1.4)}
PADS = {"kiss": Pad("fire", "lips"), "open": Pad("fire", "gold")}
HOPS = (0, 7, 1, 6, 5, 2, 4, 3)  # where the kisses land: always somewhere far from the last one


def mouth(u, v, wide, tall, gap):
    """A pair of lips: a cupid's bow above, one full curve below, dark where they meet. 0 to 1."""
    a = np.abs(u) / wide
    body = np.clip(1 - a * a, 0, 1)
    upper = tall * 0.85 * body * (1 - 0.42 * np.exp(-np.square(a / 0.16)))
    lower = tall * 1.05 * np.sqrt(body)
    part = gap * body
    d = np.where(v > 0, np.minimum(upper + part - v, v - part), np.minimum(lower + part + v, -v - part))
    return np.clip(d / 0.03, 0, 1) * (a < 1)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    marks = []
    for c in np.asarray(cube.corner_xyz):
        out = c / np.linalg.norm(c)
        side = np.array([c[2], 0, -c[0]]) / np.hypot(c[0], c[2])
        up = np.cross(out, side)
        up *= np.sign(up[1])
        near = np.flatnonzero(np.linalg.norm(p - c, axis=1) < 1.35)
        q = p[near] - c * 0.93
        marks.append((near, q @ side, q @ up))
    # A flap hangs on an edge. Its angle to every light, 0 on one face and 1 on the next, and how far out
    flaps = []
    half = float(np.abs(cube.corner_xyz).max())
    for a, sa, b, sb in ((1, 1, 2, 1), (0, 1, 1, -1), (1, 1, 2, -1), (0, -1, 1, -1),
                         (1, -1, 2, -1), (0, -1, 1, 1), (1, -1, 2, 1), (0, 1, 1, 1)):
        m, n = np.maximum(half - sa * p[:, a], 0), np.maximum(half - sb * p[:, b], 0)
        flaps.append((np.arctan2(n, m) / (np.pi / 2), np.hypot(m, n)))
    return {"hero": Hero("voice", 300, 1050), "score": Score(), "at": Place(cube), "p": p, "marks": marks,
            "flaps": flaps, "kisses": [], "hop": 0, "legs": [], "pen": 0.0, "beat": 9.0, "count": 0,
            "sheet": 0.0, "open": 9.0, "rip": 9.0, "turn": 0.0, "calm": 0.0}


def flap(st, which, to, spill, ragged=0.0, bright=0.5):
    """The flap's hard edge, and the wedge of light it has just let out: bright, then one step darker, then black."""
    angle, far = st["flaps"][which % 8]
    behind = (to - angle) * 1.571
    if ragged:  # torn paper, not a clean cut
        behind = behind + ragged * (np.abs(far * 5 % 2 - 1) - 0.5)
    out = far > 0.12
    edge = np.clip(1.6 - np.abs(behind) * far / 0.07, 0, 1) * out
    wedge = np.where(behind < bright * spill, 1.0, 0.3) * (behind > 0) * np.clip((spill - behind) / 0.03, 0, 1) * out
    return edge, wedge


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p = s.ear, st["p"]
    step = f.dt / s.span
    if f.discontinuity:
        st["kisses"].clear(), st["legs"].clear()
        st["open"], st["beat"], st["rip"] = 9.0, 9.0, 9.0
    alive = min(1.0, 4 * f.energy)
    st["beat"] += step
    st["open"] += step
    st["rip"] = 0.0 if f.pad["open"].pressed else st["rip"] + step
    if ear.beat:
        st["beat"] = 0.0
        st["count"] += 1
    if s.drop or f.pad["open"].pressed:
        st["open"] = 0.0
        st["kisses"].clear()
    pulse = np.exp(-st["beat"] / 0.35)
    snap = 1 - (1 - min(1.0, st["beat"] / 0.55)) ** 3  # a quick move, then a rest
    storm = s.storm if s.since < 900 else 0.0
    calm = float(np.clip((s.calm - 2) / 4, 0, 1))
    write = (1 - storm) * (1 - calm)

    # --- the hand that writes: ink wet at the nib, dry and dark behind it
    st["pen"] += step
    if not st["legs"] or st["legs"][-1][2] >= 1:
        at, was = (st["legs"][-1][1], st["legs"][-1][0]) if st["legs"] else (6, 6)
        ways = [at ^ d for d in (4, 2, 1) if at ^ d != was]
        st["legs"].append([at, int(ways[int(f.cube.rng.integers(len(ways)))]), 0.0])
    pace = step * (0.35 + 0.5 * min(1.0, ear.thump)) * (alive > 0.1)
    for leg in st["legs"]:
        leg[2] += pace
    st["legs"] = [leg for leg in st["legs"] if leg[2] < 4]
    if write > 0.01:
        length = 1.3 + 1.5 * min(1, s.opened / 64)
        hands = [(*leg, 1.0) for leg in st["legs"]]
        if s.opened > 64:  # the other one writes back, always from the far corner
            hands += [(a ^ 7, b ^ 7, gone, 0.5) for a, b, gone in st["legs"]]
        for a, b, gone, ink in hands:
            idx, along = f.cube.route(a, b)
            behind = gone - along
            line = np.clip(1 - behind / length, 0, 1) * (behind > 0)
            loops = np.where(np.sin(behind * 38) > -0.35, 1.0, 0.12)  # words, with gaps between them
            nib = np.clip(1.6 - np.abs(behind) / 0.035, 0, 1)
            rgb[idx] += c["ink"] * (np.sqrt(line) * loops * ink * write * alive * (1.2 + 0.5 * pulse))[:, None]
            rgb[idx] += c["paper"] * (nib * ink * write * alive)[:, None]

    # --- the letter, falling like paper does
    if calm > 0.01:
        st["sheet"] += step / 16
        way = st["sheet"] % 1.0
        sway = np.sin(st["sheet"] * 2 * np.pi * 3)
        q = turned(p, 0.6 * st["sheet"] * 6.283, 0.45 * sway, 0.35 * np.cos(st["sheet"] * 15), (0, 1.75 - 3.5 * way, 0))
        q2 = turned(p, 0.6 * st["sheet"] * 6.283 + 1.3, 0.55 * np.cos(st["sheet"] * 15), 0.5 * sway,
                    (0, 1.75 - 3.5 * ((way + 0.45) % 1.0), 0))
        page, under = inside(slab(q, 0.11)), inside(slab(q2, 0.24))
        both = page * under
        rgb += (c["paper"] * calm * alive) * (page - both)[:, None]
        rgb += (c["ink"] * 0.8 * calm * alive) * (under - both)[:, None]
        rgb += (c["lips"] * 1.2 * calm * alive) * both[:, None]

    # --- the drop: envelope, letter, mouth
    if storm > 0.02:
        again = s.drops >= 2
        scene = int(s.scene) % 4
        what = (("mouth", "both", "letter", "two") if again else ("flap", "letter", "both", "torn"))[scene]
        gold = c["gold"] * k["gold"] * storm
        n = st["count"]
        if st["open"] < 4 and not again:  # it tears open
            jerk = int(st["open"]) + 1 - (1 - min(1.0, st["open"] % 1 / 0.3)) ** 3
            edge, wedge = flap(st, 0, 0.28 + 0.22 * jerk, 1.2, 0.22, 0.8)
            hot = np.exp(-st["open"] / 0.45)
            rgb += (gold * (1.0 + 0.5 * pulse) + c["paper"] * (0.6 * hot * storm)) * wedge[:, None]
            rgb += c["paper"] * edge[:, None]
        elif what in ("flap", "both"):
            # Two beats to swing open, two to fall shut, then the next edge round
            beat4 = n % 4 + snap
            to = 0.4 + 0.6 * (beat4 / 2 if beat4 < 2 else 2 - beat4 / 2)  # never quite shut: gold always shows
            edge, wedge = flap(st, n // 4, to, 0.55 if what == "both" else 0.95, 0.0, 0.7)
            rgb += gold * (wedge * (0.7 + 0.5 * pulse))[:, None] + c["paper"] * edge[:, None]
            if what == "both":
                edge, other = flap(st, n // 4 + 4, to, 0.55)
                tone = c["lips"] * storm if again else gold  # the reply comes in lipstick
                rgb += tone * (other * (0.7 + 0.5 * pulse))[:, None] + c["paper"] * edge[:, None]
        elif what == "torn":
            # The page is ripped in two, a tug a beat, and the halves leave opposite ways. A new tear each bar
            way = ((0.9, 0.38, 0.2), (0.25, 0.4, -0.88), (-0.35, 0.9, 0.25))[n // 4 % 3]
            gap = 0.06 + 0.29 * (n % 4 + snap)  # stops while both halves are still on the cube
            u = np.abs(p @ np.array(way, np.float32) + 0.12 * (np.abs((p[:, 0] + p[:, 1] - p[:, 2]) * 3 % 2 - 1) - 0.5))
            half = (u > gap) * np.clip((gap + 0.46 - u) / 0.03, 0, 1)
            rgb += gold * (half * (0.7 + 0.5 * pulse))[:, None]
            rgb += c["paper"] * np.clip(1.6 - np.abs(u - gap) / 0.06, 0, 1)[:, None]
        elif what == "letter":
            # A folded page pulled up out of the cube, a tug a beat, turning a little each time
            tug = (n % 8 + snap) / 8
            q = turned(p, 0.0, 0.0, 0.32 * (1 if n // 8 % 2 else -1), (0, -2.6 + 3.4 * tug, 0))
            d = box(q, 1.22, 1.3, 1.5)
            rgb += gold * (skin(d, 0.16) * (0.5 + 0.7 * pulse))[:, None]
            lines = (np.sin(q[:, 1] * 17) > 0.45) * (d < 0) * g.post
            rgb += c["ink"] * (lines * 0.9 * storm)[:, None]
        if what == "mouth":
            # The whole cube is a mouth. It opens on the way to each beat and shuts on it
            st["turn"] += step * 0.045
            q = turned(p, st["turn"] * 2, 0.0, 0.10 * np.sin(st["turn"] * 9))
            part = 0.06 + 0.52 * np.clip(st["beat"], 0, 1) ** 1.6
            tall, hot, tilt = 0.72, 0.0, 0.0
            if st["open"] < 4:  # the smack: crooked and far too big, biting on gold, then each beat it gapes
                left = 1 - st["open"] / 4
                tall, hot, tilt = 0.72 + 0.6 * left, np.exp(-st["open"] / 0.12), 0.42 * left
                part = 0.2 + 0.36 * np.clip(st["beat"] / 0.6 - 0.4, 0, 1) if st["open"] > 0.9 else 0.5
            q = turned(q, 0.0, 0.0, tilt)
            lips = mouth(q[:, 0], q[:, 1], 1.95, tall, part)
            rgb += (c["lips"] * ((0.8 if st["open"] < 4 else 0.45) + 0.7 * pulse) + c["paper"] * (0.5 * hot)) * (storm * lips)[:, None]
            teeth = (np.abs(q[:, 1]) < part * np.clip(1 - np.square(q[:, 0] / 1.95), 0, 1) - 0.05)
            rgb += gold * (teeth * (1.3 if st["open"] < 4 else 0.8))[:, None]
        elif what == "two":
            # Two mouths, across each other. They meet on one beat, part on the next, and burn where they touch
            apart = 0.95 * (snap if n % 2 else 1 - snap)
            lean = 0.3 if n // 8 % 2 else -0.3
            q = turned(p, 0.35, 0.0, lean, (0, apart, 0))
            hers = mouth(q[:, 0], q[:, 1], 1.95, 0.62, 0.05)
            q = turned(p, 1.92, 0.0, lean, (0, -apart, 0))
            his = mouth(q[:, 0], q[:, 1], 1.95, 0.62, 0.05)
            touch = np.minimum(hers, his)
            rgb += c["lips"] * ((hers - touch) * storm * (0.6 + 0.5 * pulse))[:, None]
            rgb += c["ink"] * ((his - touch) * storm * (0.8 + 0.5 * pulse))[:, None]
            rgb += (gold * (0.9 + 0.5 * pulse) + c["paper"] * 0.35 * pulse * storm) * touch[:, None]

    if st["rip"] < 2 and (storm < 0.5 or s.drops >= 2 and int(s.scene) % 4):  # the pad, where no drop scene shows it
        edge, wedge = flap(st, 0, 1.2 * (1 - (1 - st["rip"] / 2) ** 3), 0.55)
        fade = min(1.0, 2 * (2 - st["rip"]))
        rgb += c["gold"] * (k["gold"] * fade * wedge)[:, None] + c["paper"] * (fade * edge)[:, None]

    rgb *= (1 - (0.45 - 0.2 * storm) * h.shine) * s.light

    # --- the kisses
    if h.note or f.pad["kiss"].pressed:
        st["hop"] += 1
        spots = [HOPS[st["hop"] % 8]]
        if storm > 0.4 and s.drops >= 2 and st["hop"] % 4 == 0:
            spots.append(spots[0] ^ 5)  # now and then the reply: a kiss on the opposite post
        st["kisses"] = st["kisses"][-(1 if storm > 0.4 else 2):] + [[0.0, w] for w in spots]
    life = 7 - 4 * storm
    pale = 0.8 * min(1.0, storm) * (s.drops >= 2)  # among all that lipstick, a kiss is paper white
    for one in st["kisses"]:
        one[0] += step
        idx, u, v = st["marks"][one[1]]
        press = np.exp(-one[0] / 0.16)
        size = 1.0 + 0.55 * press
        wet, dry = np.exp(-one[0] / 0.7), np.clip(1 - one[0] / life, 0, 1)
        if dry <= 0:
            continue
        lips = mouth(u, v, 0.82 * size * f.size, 0.36 * size * f.size, 0.03 + 0.05 * press)
        tone = (c["lips"] * (1 - pale) + c["paper"] * pale) * (1.25 * wet) + c["stain"] * (0.75 * dry * (1 - wet)) + c["paper"] * (0.45 * press)
        rgb[idx] *= (1 - 0.9 * lips * max(wet, 0.6 * dry))[:, None]
        rgb[idx] += tone * (lips * k["kisses"] * alive * s.hero_light)[:, None]
    st["kisses"] = [one for one in st["kisses"] if one[0] < 7]
