"""Hot sugar on two hooks. A sweet maker holds a lump of molten caramel at each of two far corners.

Pull: strands creep out of both lumps along the edges, a tug a beat, until they join into one
striped rope. Twist: the stripes are a helix wound round the edge, and they turn faster under
tension. Snap: the rope parts in the middle with a white spark and both halves whip home.
Set hard: what's left is broken into still, glassy pieces that only glint.

The stabs are the hero: each one is a blob of cream gloss that shoots along the sugar. The intro is
two lumps and their short strands. The breakdown is one long thin thread that pales to satin as
it's pulled. Notes thread cream pearls on it, each at its own place, and a blue crystal of sea
salt turns in the empty corners. Each drop breaks the sugar its own way: the first cracks a slab of
cream across the middle and throws the halves home, the second slams down four bars of taffy and
cuts them up, the third spins a wrapper open. The first chorus then pulls and snaps, the second
folds the rope (one edge, two, four), and the last winds raspberry through it, hangs a giant twisted
ribbon and ends with two sweets sliding along the frame, cream wherever they meet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, box, inside, skin, turned

API = 1
SONG = {"title": "Caramelle (Extended Mix)", "artist": "Mesto", "bpm": 128.0, "seconds": 191}
SWATCHES = {"burnt": "#7a1c00", "amber": "#ff7a00", "gold": "#ffb52e", "cream": "#fff0c8",
            "berry": "#ff1450", "salt": "#1c3cff"}
KNOBS = {"gloss": Knob(1.0, 0, 1.5), "twist": Knob(1.0, 0.2, 2.5)}
PADS = {"snap": Pad("fire", "cream"), "berry": Pad("hold", "berry")}
ORDERS = ((3, 2, 1, 0), (0, 2, 1, 3), (1, 2, 0, 3), (3, 2, 4, 1))  # which scenes each drop plays


def setup(cube):
    ropes = []  # every rope: a way of three edges from a corner to the one furthest from it
    for a, turns in ((0, (2, 4, 1)), (5, (1, 2, 4)), (1, (4, 2, 1)), (4, (2, 1, 4)), (3, (4, 1, 2)), (6, (1, 4, 2))):
        u, wind, here = np.full(cube.n, -9.0, np.float32), np.zeros(cube.n, np.float32), a
        for leg, turn in enumerate(turns):
            idx, along = cube.route(here, here ^ turn)
            axis = (4, 2, 1).index(turn)
            mid = (cube.corner_xyz[here] + cube.corner_xyz[here ^ turn]) / 2
            off = np.delete(cube.xyz[idx] - mid, axis, axis=1)
            u[idx], wind[idx] = leg + along, np.arctan2(off[:, 1], off[:, 0]) / TAU
            here ^= turn
        on = np.flatnonzero(u > -1)
        ropes.append((u, u[on], wind[on], on))
    # Four parallel edges for each direction, in the order the taffy is folded
    folds = []
    for turn in (4, 2, 1):
        others = [t for t in (4, 2, 1) if t != turn]
        folds.append([cube.route(a, a ^ turn) for a in (0, others[0] | others[1], others[0], others[1])])
    at = Place(cube)
    piece = at.edge * 7 + (at.arm * 3.99).astype(int) + 60 * at.near
    chip = cube.rng.random(piece.max() + 1)[piece]
    size = np.abs(cube.xyz).max()
    # How far each light is from the cut through the middle, for the slab each rope breaks into
    cuts = [np.abs(cube.xyz @ np.sign(cube.corner_xyz[a]) / np.sqrt(3)) / size for a in (0, 5, 1, 4, 3, 6)]
    empty = []  # the corners each rope leaves alone
    for u, *_ in ropes:
        free = [i for i in range(8) if np.where(at.gaps[:, i] < 0.12, -u, 9).min() > 0.5]
        empty.append(cube.corner_xyz[free if free else [0]])
    return {"cuts": cuts, "empty": empty, "xyz": cube.xyz, "corner": np.asarray(cube.corner_xyz), "slide": 0.0,
            "small": True, "pearl": 0, "hero": Hero("stab", 300, 1600), "score": Score(), "at": at, "ropes": ropes, "folds": folds,
            "chip": chip, "reach": 0.35, "speed": 0.0, "twist": 0.0, "snap": 9.0, "which": 0, "gloss": [],
            "beat": 0, "drip": 0.0, "turn": 0.0, "thump": 0.0, "side": 0, "calm": 0.0, "tight": 0.0}


def sugar(u, wind, reach, twist, c, second, thin=0.0):
    """Two strands reaching out from both ends, striped like a rope. Joined when reach is 1.5."""
    out = np.minimum(u, 3 - u)  # edges from the nearer hook
    lit = np.clip((reach - out) * 14, 0, 1)
    stripe = (wind + 1.5 * u - twist) % 1.0 < 0.56 - 0.32 * thin
    tip = np.clip(1 - np.abs(reach - out) / 0.09, 0, 1) * (reach < 1.48)
    body = np.where(stripe[:, None], c["amber"], second)
    return body * (lit * np.where(stripe, 1.0, 0.5 * (second[2] > 0.02) * (1 - thin)))[:, None] + c["gold"] * tip[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gloss"].clear()
        st.update(reach=0.35, snap=9.0, speed=0.0, beat=0, calm=0.0, tight=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["snap"] += beats
    storm, thump = s.storm, st["thump"]
    st["calm"] += ((s.drive < 0.5) - st["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = st["calm"]
    tense = calm * (np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.5 * ear.lift)
    st["tight"] += (tense - st["tight"]) * (1 - np.exp(-beats))
    tight = st["tight"]
    storming = storm > 0.45 and s.drops > 0
    scene = ORDERS[s.drops % 4][s.scene % 4] if storming else -1
    berry = scene == 3 or f.pad["berry"].held or s.drops >= 3
    second = c["berry"] if berry else c["burnt"]

    # --- the pull: a tug a beat, and a snap when it can't stretch any more ---------------------
    if ear.beat and s.drive > 0.4:
        st["beat"] += 1
        if scene in (0, 3) or not storming:
            st["reach"] += 0.19 if storming else 0.085
    broke = s.drop or f.pad["snap"].pressed or st["reach"] > (1.62 if storming else 1.5) and ear.beat and calm < 0.5
    if s.drop:
        st["beat"] = 0
    if broke:
        st["small"] = not (s.drop or f.pad["snap"].pressed)
        st["snap"], st["reach"] = 0.0, 0.30
        if not s.drop:
            st["which"] = (st["which"] + 1) % 6
    if calm > 0.5:
        st["reach"] = min(1.55, st["reach"] + 0.09 * beats)
    snap = st["snap"]
    whip = 1.25 * np.exp(-snap / 0.35) * abs(np.cos(3.2 * snap)) if snap < 3 else 0.0
    reach = st["reach"] + whip * (snap > 0.12)
    st["twist"] += way * beats * k["twist"] * (0.10 + 0.35 * storm + 0.8 * tight**2)
    st["slide"] = 0.0 if scene != 4 else st["slide"] + way * beats / 2
    st["turn"] += way * beats * k["twist"] * 0.125

    # --- scenes ----------------------------------------------------------------------------------
    u, near, wind, on = st["ropes"][st["which"]]
    paths = [(near, on)]  # what the gloss runs along
    if not storming or scene in (0, 3):
        rope = sugar(near, wind, reach, st["twist"], c, second, calm * 0.8)
        pale = 0.55 * tight
        rope = rope * (1 - pale) + c["cream"] * (rope.max(axis=1) * pale)[:, None]
        shake = 1 - 0.35 * tight * np.square(np.sin(TAU * (2 * near + 2 * st["twist"])))
        rope *= ((0.55 + 0.35 * storm + 0.30 * thump * (1 - calm)) * (1 - 0.35 * calm) * alive * shake)[:, None]
        # The lumps on the hooks swell in turn, one a beat
        swell = [thump * (st["beat"] % 2 == i) for i in (0, 1)]
        for i, end in enumerate((near, 3 - near)):
            lump = np.clip((0.16 + 0.14 * swell[i] - end) * 16, 0, 1)
            rope += c["gold"] * (lump * (0.12 + 0.75 * swell[i] * (1 - calm)) * alive)[:, None]
        rgb[on] += rope
        if storming and (scene == 3 or st["beat"] % 16 >= 8):  # a second rope between two other hooks: one gives while the other pulls
            _, v, wind2, on2 = st["ropes"][(st["which"] + 3) % 6]
            paths.append((3 - v, on2))
            other = sugar(v, wind2, 1.75 - reach, -st["twist"], c, second)
            if scene == 3:  # and that one is raspberry
                other = c["berry"] * other.max(axis=1)[:, None]
            rgb[on2] += other * (0.55 + 0.35 * thump)
    elif scene == 1:  # taffy: pull it out, fold it over, one strand, two, four. Then turn it.
        bar = st["beat"] % 8
        axis = st["beat"] // 8 % 3
        paths = []
        for j, (idx, along) in enumerate(st["folds"][axis]):
            out = min(1.0, bar + a_part(f) - (0, 1, 3, 3)[j] + 0.3)
            if out <= 0:
                continue
            along = along if j % 2 == 0 else 1 - along
            stripe = (along * 1.5 - 2 * st["twist"] * (1 if j % 2 else -1) + 0.25 * j) % 1.0 < 0.62
            lit = np.clip((out - along) * 14, 0, 1)
            if bar >= 6:  # cut into sweets
                lit = lit * ((along * 5) % 1.0 < 0.62)
            rgb[idx] += np.where(stripe[:, None], c["amber"], second) * (lit * np.where(stripe, 1.1, 0.7) * (0.75 + 0.35 * thump))[:, None]
            paths.append((3 * along, idx))
    elif scene == 2:  # one giant twisted ribbon hung through the whole cube
        a = TAU * (0.30 * g.y + st["turn"])
        d = g.x * np.cos(a) + g.z * np.sin(a)
        end = g.x * np.sin(a) - g.z * np.cos(a)
        wide = 0.32 + 0.12 * thump
        rib = np.clip((wide - np.abs(d)) * 14, 0, 1)
        rgb += np.where((end > 0)[:, None], c["amber"], c["berry" if s.drops >= 3 else "burnt"]) * (rib * (0.9 + 0.3 * thump))[:, None]
        rgb += c["gold"] * (skin(np.abs(d) - wide, 0.05) * 0.6)[:, None]
        held = np.flatnonzero(rib > 0.3)
        paths = [(1.5 + 1.5 * g.y[held], held)]
    elif scene == 4:  # two sweets slide from corner to corner: through each other, then on to new corners
        step, part = int(st["slide"] // 1) % 12, st["slide"] % 1.0
        part = part * part * (3 - 2 * part)
        one, two = 0, 4
        for i in range(step + 1):
            here, there = one, two
            one, two = (two, one) if i % 2 == 0 else (one ^ (2, 1)[i // 2 % 2], two ^ (2, 1)[i // 2 % 2])
        size, sweets = 0.62 + 0.12 * thump, []
        for a, b, spin in ((here, one, 1), (there, two, -1)):
            place = st["corner"][a] * (1 - part) + st["corner"][b] * part
            sweets.append(inside(box(turned(st["xyz"], spin * TAU * st["turn"], 0.5 * spin, at=place), size, size, size), 0.03))
        both = sweets[0] * sweets[1]
        for sweet, name in zip(sweets, ("amber", "berry")):
            rgb += c[name] * ((sweet - both) * (0.8 + 0.3 * thump))[:, None]
        rgb += c["cream"] * both[:, None]
        thread = ((wind + 1.5 * near - st["twist"]) % 1.0 < 0.2) * (1 - np.maximum(*sweets)[on])
        rgb[on] += c["gold"] * (0.55 * thread)[:, None]

    # Drips run down the posts while it cools, and the salt night shows behind them
    if calm > 0.02:
        st["drip"] += way * beats * 0.16
        fall = (g.up + st["drip"] * (0.7 + 0.5 * (g.quarter % 2)) + 0.29 * g.quarter) % 1.6
        drop = np.clip((0.05 - np.abs(fall - 0.3)) * 40, 0, 1) + 0.4 * np.clip(1 - (fall - 0.3) / 0.3, 0, 1) * (fall > 0.3)
        rgb += c["amber"] * (drop * g.post * (g.quarter % 2 == st["which"] % 2) * calm * (1 - tight) * alive * 0.7)[:, None]
        # A salt crystal turns in the corners the thread doesn't touch. Where a drip meets it, it's cream.
        free = st["empty"][st["which"]]
        spot = free[int(st["drip"] * 0.8) % len(free)]
        size = 0.50 + 0.10 * h.level + 0.25 * tight
        rock = box(turned(st["xyz"], TAU * st["turn"], 0.6, 0.4, spot), size, size, size)
        face = (skin(rock, 0.16) + 0.6 * inside(rock) * (g.lane < 0.35)) * calm * alive
        wet = np.minimum(1, drop * g.post)
        rgb += c["salt"] * (face * (1 - wet))[:, None] + c["cream"] * (face * wet)[:, None]

    # The snap: a spark in the middle, a shell of splinters flying, then pieces set hard
    if snap < 4 and (storming or s.drop):
        big = not st["small"]
        if big:
            shape = broken(st, g, max(1, s.drops), snap)
            rgb *= (1 - (1.0 if snap < 1 else 0.8 if snap < 2 else 0.0) * (1 - shape))[:, None]
            rgb += (c["cream"] if snap < 1 else c["berry" if s.drops >= 3 else "gold"]) * shape[:, None]
            if s.drops % 3 == 0 and s.drops and snap < 1.5:  # a raspberry layer twisted the other way, under the cream
                a = TAU * (0.25 * g.y + 0.9 * np.exp(-snap / 0.55))
                under = inside(np.abs(g.x * np.cos(a) - g.z * np.sin(a)) - 0.18, 0.03)
                rgb += c["berry"] * (under * (1 - shape))[:, None]
        else:
            where = np.abs(u - 1.5)
            spark = np.clip((0.22 - np.abs(where - 1.3 * snap)) * 14, 0, 1) * (u > -1)
            rgb += c["cream"] * (spark * np.exp(-snap / 0.8))[:, None]
        # What's left is set hard: a few still, glassy pieces
        chip = st["chip"]
        hard = (chip < (0.24 if big else 0.10)) * (snap > 1 + 3 * chip) * np.clip(1.3 - snap / 3, 0, 1)
        tone = np.where((chip * 97 % 1 < 0.5)[:, None], c["gold"], c["berry"] if berry else c["amber"])
        rgb += tone * hard[:, None]

    rgb *= (1 - 0.45 * h.shine * (h.since < 0.5)) * s.light

    # --- the hero: cream gloss shooting along the sugar --------------------------------------
    if h.note:
        st["side"] ^= 1
        st["pearl"] = st["pearl"] % 100 + 1
        st["gloss"] = st["gloss"][-4:] + [[0.0, st["side"], h.pitch, st["pearl"] if calm > 0.6 else 0]]
    for one in st["gloss"]:
        one[0] += beats
    for p, idx in paths:
        hot, warm = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
        for age, side, pitch, pearl in st["gloss"]:
            if age > (5.0 if pearl else 1.4):
                continue
            if pearl:  # it slides along the thread to its own place and sits there till it melts
                place = 0.3 + (0.62 * pearl + 1.6 * pitch) % 2.4
                gap = np.abs(place * (1 - np.exp(-age / 0.5)) - (p if side else 3 - p))
                hot = np.maximum(hot, np.clip((0.11 * f.size - gap) * 20, 0, 1) * np.exp(-age / 3))
                continue
            behind = 3.3 * (1 - np.exp(-age / 0.45)) - (p if side else 3 - p)
            fade = np.exp(-age / 0.6)
            hot += fade * np.clip((0.19 * f.size + 0.12 * pitch - np.abs(behind)) * 14, 0, 1)
            warm += fade * 0.45 * np.clip(1 - behind / 0.9, 0, 1) * (behind > 0)
        much = alive * k["gloss"] * s.hero_light
        rgb[idx] += c["cream"] * (1.3 * much * hot)[:, None] + c["gold"] * (much * warm)[:, None]
    f.light("snap", c["cream"], 0.2 + 0.8 * tight)


def broken(st, g, drops, t):
    """The sugar breaking, a different way each time. Hard edges, and dark where it isn't."""
    kind, go = (drops - 1) % 3, 1 - np.exp(-t / 0.55)
    if kind == 0:  # a slab across the middle splits and both halves fly to the hooks
        far = st["cuts"][st["which"]]
        return inside(np.maximum(far - 0.36 - 1.5 * go, 1.45 * go - far - 0.25 * (t < 0.3)), 0.015) * (t < 3)
    if kind == 1:  # four bars of taffy land whole, then the knife goes through them, beat by beat
        shape, cuts = np.zeros(g.n, np.float32), min(int(t), 3)
        for j, (idx, along) in enumerate(st["folds"][0]):
            shape[idx] = 1.0 if cuts == 0 else ((along * (1, 2, 4, 8)[cuts] + 0.5 * (j % 2)) % 1.0 < 0.5)
        return shape * (t < 3)
    a = TAU * (0.25 * g.y + 0.9 * go)  # a wrapper twisted round the cube spins open and thins out
    across = np.abs(g.x * np.cos(a) + g.z * np.sin(a))
    return inside(across - 0.45 * (1 - go) - 0.14, 0.03) * (t < 3)


def a_part(f):
    """How far through this beat."""
    return float(f.audio.beat) % 1.0 if f.audio.bpm else 0.5
