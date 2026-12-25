"""Hot sugar on two hooks. A sweet maker holds a lump of molten caramel at each of two far corners.

Pull: strands creep out of both lumps along the edges, a tug a beat, until they join into one
striped rope. Twist: the stripes are a helix wound round the edge, and they turn faster under
tension. Snap: the rope parts in the middle with a white spark and both halves whip home.
Set hard: what's left is broken into still, glassy pieces that only glint.

The stabs are the hero: each one is a blob of cream gloss that shoots along the sugar. The intro is
two lumps and their short strands. The breakdown is one long thin thread under a sea-salt night,
dripping down the posts, and it pales to satin as it's pulled. The drop snaps it. The first drop
pulls and snaps every two bars, the second folds the rope as taffy is folded (one edge, two, four),
and the later ones wind raspberry through it and hang one giant twisted ribbon in the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, skin

API = 1
SONG = {"title": "Caramelle (Extended Mix)", "artist": "Mesto", "bpm": 128.0, "seconds": 191}
SWATCHES = {"burnt": "#7a1c00", "amber": "#ff7a00", "gold": "#ffb52e", "cream": "#fff0c8",
            "berry": "#ff1450", "salt": "#1c3cff"}
KNOBS = {"gloss": Knob(1.0, 0, 1.5), "twist": Knob(1.0, 0.2, 2.5)}
PADS = {"snap": Pad("fire", "cream"), "berry": Pad("hold", "berry")}
ORDERS = ((3, 2, 1, 0), (0, 2, 1, 3), (1, 2, 0, 3), (3, 2, 1, 0))  # which scenes each drop plays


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
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "at": at, "ropes": ropes, "folds": folds,
            "chip": chip, "reach": 0.35, "speed": 0.0, "twist": 0.0, "snap": 9.0, "which": 0, "gloss": [],
            "beat": 0, "drip": 0.0, "turn": 0.0, "thump": 0.0, "side": 0, "calm": 0.0, "tight": 0.0}


def sugar(u, wind, reach, twist, c, second, thin=0.0):
    """Two strands reaching out from both ends, striped like a rope. Joined when reach is 1.5."""
    out = np.minimum(u, 3 - u)  # edges from the nearer hook
    lit = np.clip((reach - out) * 14, 0, 1)
    stripe = (wind + 1.5 * u - twist) % 1.0 < 0.58 - 0.24 * thin
    tip = np.clip(1 - np.abs(reach - out) / 0.09, 0, 1) * (reach < 1.48)
    body = np.where(stripe[:, None], c["amber"], second)
    return body * (lit * np.where(stripe, 1.0, 0.55))[:, None] + c["gold"] * tip[:, None]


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
        st["snap"], st["reach"] = 0.0, 0.30
        if not s.drop:
            st["which"] = (st["which"] + 1) % 6
    if calm > 0.5:
        st["reach"] = min(1.55, st["reach"] + 0.09 * beats)
    snap = st["snap"]
    whip = 1.25 * np.exp(-snap / 0.35) * abs(np.cos(3.2 * snap)) if snap < 3 else 0.0
    reach = st["reach"] + whip * (snap > 0.12)
    st["twist"] += way * beats * k["twist"] * (0.10 + 0.35 * storm + 0.8 * tight**2)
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
        if storming:  # a second rope between two other hooks: one gives while the other pulls
            _, v, wind2, on2 = st["ropes"][(st["which"] + 3) % 6]
            paths.append((3 - v, on2))
            other = sugar(v, wind2, 1.75 - reach, -st["twist"], c, c["berry"])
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
        rgb += np.where((end > 0)[:, None], c["amber"], c["berry"]) * (rib * (0.9 + 0.3 * thump))[:, None]
        rgb += c["gold"] * (skin(np.abs(d) - wide, 0.05) * 0.6)[:, None]
        held = np.flatnonzero(rib > 0.3)
        paths = [(1.5 + 1.5 * g.y[held], held)]

    # Drips run down the posts while it cools, and the salt night shows behind them
    if calm > 0.02:
        st["drip"] += way * beats * 0.16
        fall = (g.up + st["drip"] * (0.7 + 0.5 * (g.quarter % 2)) + 0.29 * g.quarter) % 1.6
        drop = np.clip((0.05 - np.abs(fall - 0.3)) * 40, 0, 1) + 0.4 * np.clip(1 - (fall - 0.3) / 0.3, 0, 1) * (fall > 0.3)
        rgb += c["amber"] * (drop * g.post * calm * (1 - tight) * alive * 0.7)[:, None]
        rgb += c["salt"] * ((u < -1) * ~g.post * (np.abs(g.y) > 0.8) * calm * alive * (0.28 + 0.20 * np.sin(TAU * (g.around + 0.5 * st["twist"]))))[:, None]

    # The snap: a spark in the middle, a shell of splinters flying, then pieces set hard
    if snap < 4 and (storming or s.drop):
        big = 1.0 if s.since < 5 else 0.45
        where = np.abs(u - 1.5)
        rgb += c["cream"] * (np.clip(1 - np.abs(where - 1.3 * snap) / (0.16 + 0.2 * big), 0, 1) * (u > -1) * np.exp(-snap / 0.8))[:, None]
        hard = (st["chip"] < 0.42 * big) * np.clip(snap * 6 - st["chip"] * 8, 0, 1) * np.clip(1.3 - snap / 3, 0, 1)
        tone = np.where((st["chip"] * 97 % 1 < 0.5)[:, None], c["gold"], c["berry"] if berry else c["amber"])
        rgb += tone * (hard * big * 1.1)[:, None]

    rgb *= (1 - 0.45 * h.shine * (h.since < 0.5)) * s.light

    # --- the hero: cream gloss shooting along the sugar --------------------------------------
    if h.note:
        st["side"] ^= 1
        st["gloss"] = st["gloss"][-4:] + [[0.0, st["side"], h.pitch]]
    for one in st["gloss"]:
        one[0] += beats
    for p, idx in paths:
        hot, warm = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
        for age, side, pitch in st["gloss"]:
            if age > 1.4:
                continue
            behind = 3.3 * (1 - np.exp(-age / 0.45)) - (p if side else 3 - p)
            fade = np.exp(-age / 0.6)
            hot += fade * np.clip((0.19 * f.size + 0.12 * pitch - np.abs(behind)) * 14, 0, 1)
            warm += fade * 0.45 * np.clip(1 - behind / 0.9, 0, 1) * (behind > 0)
        much = alive * k["gloss"] * s.hero_light
        rgb[idx] += c["cream"] * (1.3 * much * hot)[:, None] + c["gold"] * (much * warm)[:, None]
    f.light("snap", c["cream"], 0.2 + 0.8 * tight)


def a_part(f):
    """How far through this beat."""
    return float(f.audio.beat) % 1.0 if f.audio.bpm else 0.5
