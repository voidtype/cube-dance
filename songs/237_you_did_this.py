"""Caught red-handed. A white finger of light swings round the cube and stops dead on one corner,
the corner goes red, and a trail of left and right footprints walks away from it along the frame.

Four ideas. THE FINGER is a thin upright sheet, brightest at the corner it accuses, and it swings
faster and faster until it stops with no overshoot. FOOTPRINTS are sole and heel, left then right,
fading behind whoever ran. LUMINOL: in the breakdown the lights go out and a blue lamp drifts over
the frame, and old prints glow only where it shines. THE GRIP is four fingers and a thumb in red,
slammed round one post. Every note of the lead sends one white dart into the accused, down one of the
three edges that meet there: low notes, middle notes and high notes each have their own.

Intro: someone walks alone in the dark. First drop: accusation, chase, grip, then a police line-up
with height marks. It lands as THE HAND: four slanted fingers slapped across the accused's half of the
cube, a thumb on the other, let go one finger at a time. Second drop: the blame turns round. HANDCUFFS,
two square rings linked through one edge, hit all white, then one stays white and one goes red, blue where
they lock. A notch ratchets round each, opposite ways, and every four beats they snap on to other sides. Two
fingers close in from both sides on the same corner, and the prints that run from it are white.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "You Did This", "artist": "RoyGreen & Protone, Dual", "bpm": 174, "seconds": 311}
SWATCHES = {"finger": "#fff1da", "red": "#ff0a14", "dried": "#7a0410", "luminol": "#1fb4ff", "lamp": "#2a12c8"}
KNOBS = {"finger": Knob(1.0, 0.2, 1.4), "prints": Knob(1.0, 0.2, 1.4)}
PADS = {"accuse": Pad("fire", "finger"), "grip": Pad("fire", "red"), "luminol": Pad("hold", "luminol")}
STRIDE = 0.23  # of an edge
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    flat = np.abs(cube.xyz) / np.abs(cube.xyz).max(axis=0)
    trail, path, old = {}, {}, np.zeros(cube.n, np.float32)
    for a in range(8):
        for d in (4, 2, 1):
            idx, along = cube.route(a, a ^ d)
            axis = (4, 2, 1).index(d)
            path[a, d] = idx, along
            p, q = (flat[idx, j] for j in range(3) if j != axis)
            on = np.minimum(p, q) > 0.88  # only the edge, not the lacing beside it
            trail[a, d] = idx[on], along[on], (p > q)[on]
            if a & d == 0:  # what the lamp will find
                for k in range(6):
                    old[idx[on]] = np.maximum(old[idx[on]], foot(along[on], 0.05 + k * 0.18, (p > q)[on] == k % 2))
    c = cube.corner_xyz
    # The four edges round each side of the cube, and how far round it each light is
    edgy, cuff = np.sort(flat, axis=1)[:, 1] > 0.88, {}
    here = cube.xyz / np.abs(cube.xyz).max(axis=0)
    for axis in range(3):
        u, v = (here[:, j] for j in range(3) if j != axis)
        rim = np.maximum(np.abs(u), np.abs(v)) > 0.78
        for sign in (1, -1):
            cuff[axis, sign] = (here[:, axis] * sign > 0.78) & rim, np.arctan2(v, u) / TAU % 1.0
    return {"cuff": cuff, "hero": Hero("voice", 300, 950), "score": Score(), "at": at, "trail": trail, "path": path, "old": old,
            "flat": np.hypot(cube.xyz[:, 0], cube.xyz[:, 2]), "turn": np.arctan2(cube.xyz[:, 2], cube.xyz[:, 0]),
            "bearing": np.arctan2(c[:, 2], c[:, 0]),
            "edgy": edgy,
            "clock": 0.0, "last": 0, "accused": 6, "swing": [0.0, 0.0, 1.0, 1.0], "hit": 9.0,
            "who": [[0, 4, 0.0, 0], [7, 4, 0.0, 1], [5, 1, 0.0, 0], [2, 1, 0.0, 1]], "prints": [], "darts": [], "grips": [], "lamp": 0.0, "dark": 0.0,
            "slap": [0, 99.0], "wait": 0.0, "ratchet": 0.0, "told": 9.0, "rest": 0.0, "seen": False, "blame": False}


def foot(along, place, side):
    """A sole and a heel."""
    gap = along - place
    return (((gap > -0.02) & (gap < 0.10)) | ((gap > -0.08) & (gap < -0.045))) * side.astype(np.float32)


def accuse(m, rng, beats, turns=0):
    """Pick someone else and swing round to them, to stop dead after this many beats."""
    new = int(rng.choice([c for c in range(8) if c != m["accused"] and (c ^ m["accused"]) != 2]))
    here = m["swing"][1]
    way = (m["bearing"][new] - here) % TAU + TAU * turns
    m["swing"] = [here, here + way, 0.0, beats]
    m["accused"], m["hit"] = new, -beats


def step(m, rng, who):
    corner, d, along, foot_no = who
    if along > 0.97:
        corner ^= d
        d = int(rng.choice([v for v in (4, 2, 1) if v != d]))
        along = 0.06
    m["prints"].append([corner, d, along, foot_no % 2, 0.0])
    who[:] = corner, d, along + STRIDE, foot_no + 1


def render(f, rgb):
    m, c, rng = f.state, f.colour, f.cube.rng
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["prints"].clear(), m["darts"].clear(), m["grips"].clear()
        m["told"] = 9.0
        m["slap"][1], m["wait"], m["rest"] = 99.0, 0.0, 0.0
    alive = min(1.0, 4 * f.energy)
    # A steady clock, pulled on to the beats that are heard
    m["clock"] += beats
    if ear.beat:
        m["clock"] += 0.35 * (round(m["clock"]) - m["clock"])
    if s.drop:
        m["clock"], m["last"] = 0.0, 0
    half = int(m["clock"] * 2)
    tick, m["last"] = half > m["last"], max(half, m["last"])
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and s.drops and f.energy > 0.2)
    # A gap in the drums isn't the end of the drop, and after a breakdown it waits in the dark for the first beat, but not for long
    waiting = chorus and m["rest"] > 16 and s.storm < 0.9 and m["wait"] < 8
    m["wait"] = m["wait"] + beats if chorus and not s.drop else 0.0
    storm = bool(s.storm > 0.5 or chorus) and not waiting
    calm = bool(s.calm > 6 and s.drive < 0.5 and not storm)
    m["rest"] += beats * calm
    if s.drop:  # after a real breakdown the blame turns round
        m["blame"] ^= bool(m["rest"] > 16 and m["seen"])
        m["rest"], m["seen"], m["dark"] = 0.0, True, 0.0
    elif chorus and storm:
        m["rest"] = 0.0
    turned = bool(storm and m["blame"])
    scene = ((0, 1, 2, 3, 0, 2, 1, 3), (4, 0, 2, 3, 4, 1, 0, 4))[turned][s.scene % 8] if storm else -1
    late = storm and s.scene % 8 > 3
    near = calm and s.togo < 24

    # --- who is accused, and when -------------------------------------------
    if s.drop or f.pad["accuse"].pressed:  # the swing ends on the first beat of the drop
        accuse(m, rng, 0.01)
        m["grips"].clear(), m["prints"].clear()
    elif tick:
        every, lead, spins = ((8, 4, 1) if scene == 0 else (4, 2, 0) if scene == 3 else (16, 4, 0)
                              if storm else (4, 4, 1) if near else (32, 8, 0) if calm else (16, 6, 0))
        if half % every == every - lead or lead == every and half % every == 0:
            accuse(m, rng, lead / 2, spins)
    was, m["hit"] = m["hit"], m["hit"] + beats
    m["swing"][2] += beats
    if was < 0 <= m["hit"] or s.drop:  # stopped. They run.
        far = m["accused"] ^ 7 if storm else m["accused"]  # and their accomplice, across the cube
        for i, d in enumerate(rng.permutation([4, 2, 1])[:2]):
            m["who"][i][:] = m["accused"], int(d), 0.14, i
            m["who"][i + 2][:] = far, int(d), 0.14, i
        if s.drop or late and scene != 4:
            m["slap"] = [m["accused"], 0.0]
    here, there, gone, long = m["swing"]
    u = min(1.0, gone / long)
    angle = there if u >= 1 else here + (there - here) * u**2.2

    # --- footprints -----------------------------------------------------------
    if tick and alive > 0.3 and not calm:
        step(m, rng, m["who"][0]) if storm or half % 2 == 0 else None
        if scene in (0, 1) or not storm and s.opened > 64 and half % 2:
            step(m, rng, m["who"][1])
        if scene in (0, 1):
            step(m, rng, m["who"][2]), step(m, rng, m["who"][3])
    last = 7.0 if scene != 1 else 4.5
    for one in m["prints"]:
        one[4] += beats
    m["prints"] = [one for one in m["prints"] if one[4] < last][-56:]
    fresh, stale = (c["finger"], c["red"]) if turned or not storm and not s.drops else (c["red"], c["dried"])
    loud = 0.35 if scene in (2, 3, 4) else 1.0
    for corner, d, along, left, age in m["prints"]:
        idx, place, side = m["trail"][corner, d]
        new = np.exp(-age / 0.7)
        shade = (fresh * (0.6 + 0.7 * new) + stale * 0.25) * min(1.0, (last - age) / 2)
        rgb[idx] += foot(place, along, side == left)[:, None] * shade * (loud * alive * f.knob["prints"])

    # --- luminol --------------------------------------------------------------
    m["dark"] += ((calm or f.pad["luminol"].held) - m["dark"]) * (1 - np.exp(-beats / 2))
    if m["dark"] > 0.02:
        m["lamp"] += beats / 16 * TAU * (-1 if f.reverse else 1)
        w = m["lamp"]
        spot = np.array([1.25 * np.cos(w), 1.15 * np.sin(0.62 * w), 1.25 * np.sin(w)], np.float32)
        # Two lamps, searching from opposite sides
        gap = np.minimum(np.linalg.norm(f.cube.xyz - spot, axis=1), np.linalg.norm(f.cube.xyz + spot, axis=1))
        disc = (gap < 1.35) * m["dark"] * max(0.25, alive)
        rgb += c["lamp"] * (disc * m["edgy"] * 0.5)[:, None]
        rgb += c["luminol"] * (disc * m["old"] * (1.2 + 0.5 * h.level))[:, None]
        rgb += c["lamp"] * ((np.abs(gap - 1.35) < 0.05) * m["dark"] * 0.9)[:, None]

    # --- the grip -------------------------------------------------------------
    if tick and (scene == 2 and half % 2 == 0 or scene == 1 and half % 8 == 0) or f.pad["grip"].pressed:
        posts = [q for q in range(4) if not m["grips"] or q != m["grips"][-1][0]]
        m["grips"].append([int(rng.choice(posts)), float(rng.uniform(-0.25, 0.35)), 0.0])
        if scene == 1:  # both hands, on posts across from each other, held while they run
            m["grips"].append([(m["grips"][-1][0] + 2) % 4, float(rng.uniform(-0.25, 0.35)), 0.0])
    for one in m["grips"]:
        one[2] += beats
    m["grips"] = [one for one in m["grips"] if one[2] < 5][-5:]
    for post, lift, age in m["grips"]:
        tall = g.y - lift - 0.25 * (np.abs(g.x) - np.abs(g.z))
        hand = np.zeros(g.n, bool)
        for k, y in enumerate((0.42, 0.24, 0.06, -0.12, -0.46)):  # the last is the thumb
            hand |= np.abs(tall - y) < (0.065 if k < 4 else 0.10)
        shade = c["red"] * (0.6 + 0.65 * np.exp(-age / 0.8)) + c["finger"] * (0.7 * np.exp(-age / 0.15))
        rgb += (hand & g.post & (g.quarter == post))[:, None] * shade * min(1.0, 5 - age)

    # --- the hand: four fingers across the accused's half, the thumb across the other -----
    who, age = m["slap"]
    m["slap"][1] = age = age + (0 if s.drop else beats)
    if age < 9 and not turned:
        sx, sy, sz = np.sign(f.cube.corner_xyz[who])
        mine = g.x * sx + g.z * sz > -0.3
        slant = g.y * sy + 0.45 * (g.x * sx - g.z * sz)
        hand = np.zeros(g.n, bool)
        for k, y in enumerate((0.95, 0.42, -0.11, -0.64)):
            if age < 4 + k:  # they let go one by one
                hand |= mine & (np.abs(slant - y) < 0.17)
        if age < 8:
            hand |= ~mine & (np.abs(g.y * sy - 0.5 * (g.x * sx - g.z * sz)) < 0.24)
        hot = 1.0 if age < 1 else 0.0
        rgb[hand] = c["finger"] * hot + c["red"] * (1 - hot)

    # --- the handcuffs --------------------------------------------------------
    if scene == 4:
        m["ratchet"] = 0.0 if s.drop else m["ratchet"] + beats * (-1 if f.reverse else 1)
        far = m["ratchet"]
        turn, click = int(far // 4), np.floor(far) + min(1.0, far % 1 * 5)  # a sharp notch every beat
        shut = 1.0 if s.since < 4 else min(1.0, 0.25 + 1.5 * (far % 4))  # the jaws close from both sides
        rings = []
        for side, way in (((0, 2, 0, 2)[turn % 4], (1, 1, -1, -1)[turn % 4]), 1), ((1, (1, -1)[turn // 2 % 2]), -1):
            rim, round_it = m["cuff"][side]
            jaws = np.abs((round_it - 0.125 + 0.5) % 1.0 - 0.5) < 0.5 * shut
            notch = np.abs((round_it - way * click / 16 + 0.5) % 1.0 - 0.5) < 0.035
            rings.append(rim & jaws & ~notch & (m["edgy"] | (s.since < 4)))
        one, two = rings
        beat = 0.8 + 0.3 * ear.thump
        # All else goes dim, but a grip or a lamp asked for by hand still shows around them
        rgb[(one | two) if m["grips"] or f.pad["luminol"].held else slice(None)] *= 0.15
        if s.since < 1:  # it lands all white
            rgb[one | two] = c["finger"]
        else:
            rgb[one] = c["finger"] * beat
            rgb[two] = c["red"] * (beat + 0.15)
            rgb[one & two] = c["luminol"] * 1.1

    # --- the line-up ------------------------------------------------------------
    stopped = m["hit"] >= 0
    mine = np.abs(np.angle(np.exp(1j * (m["turn"] - m["bearing"][m["accused"]])))) < 0.35
    if scene == 3:
        marks = g.post & ((g.y * 4.5 + 0.12 * (np.abs(g.x) > np.abs(g.z))) % 1.0 < 0.22)
        guilty = marks & mine & stopped
        rgb += c["luminol"] * ((marks & ~guilty) * (0.6 + 0.25 * ear.thump))[:, None]
        rgb += c["red"] * (guilty * 1.2)[:, None]

    # --- the accused corner, red as it's caught ---------------------------------------
    gap = g.gaps[:, m["accused"]]
    if stopped and alive > 0.3:
        caught = np.exp(-m["hit"] / (3.0 if storm else 1.5))
        size = 0.17
        if storm:  # red shoots out along the edges in half a beat, then dries back into the corner
            most = 0.99 if s.since < 4 or scene in (0, 3) else 0.17 if scene == 4 else 0.5
            size = max(size, most * min(1.0, 0.3 + 2 * m["hit"]) * np.clip(1.6 - m["hit"] / 2, 0, 1))
        rgb += (c["finger"] if turned else c["red"]) * ((gap < size) * caught * (1.1 if not calm else 0.5))[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light * (not waiting or bool(m["grips"]) or f.pad["luminol"].held)

    # --- the finger, and the darts of the lead ----------------------------------------
    white, tail = (c["red"], c["dried"]) if turned else (c["finger"], c["finger"])
    power = (1.0 if storm else 0.5 if calm and not near else 0.75) * alive * f.knob["finger"]
    if scene in (1, 2, 4):
        power *= 0.6
    if not storm and not s.drops and s.opened < 16:
        power *= 0.7
    if stopped:
        power *= 0.35 + 0.65 * np.exp(-m["hit"] / 2.5)
    up = g.y if m["accused"] & 2 else -g.y
    aims = (angle, 2 * there - angle) if turned else (angle,)
    for aim in aims:
        off = m["turn"] - aim
        blade = (np.abs(m["flat"] * np.sin(off)) < 0.15 * f.size)
        reach = np.where(up > 0.55, 1.0, np.where(up > -0.5, 0.55, 0.12)) * np.where(np.cos(off) > 0, 1, 0.45)
        rgb += (blade * reach * power * s.hero_light)[:, None] * white
    if h.note and alive > 0.3 and (not m["darts"] or m["darts"][-1][1] > 0.25):
        m["darts"] = m["darts"][-4:] + [[m["accused"], 0.0, (4, 1, 2)[min(2, int(h.pitch * 3))]]]
    for one in m["darts"]:
        one[1] += beats
        if one[1] < 1:  # down its own edge
            idx, along = m["path"][one[0], one[2]]
            far = 0.9 * (1 - one[1] ** 1.5)
            rgb[idx[(along > far) & (along < far + 0.26)]] = c["finger"] * (1.15 * s.hero_light * alive)
        elif one[1] < 1.4:  # and it lands
            rgb[g.gaps[:, one[0]] < 0.13] = c["finger"] * (1.15 * s.hero_light * alive)
    # A finger pointed by hand always shows: three arms of light out of whoever it picks
    m["told"] = 0.0 if f.pad["accuse"].pressed else m["told"] + beats
    if m["told"] < 2:
        rgb[(gap < 0.6 * min(1.0, 0.4 + 2 * m["told"])) & (gap > 0.6 * max(0.0, m["told"] - 1))] = c["red"]
    f.light("accuse", white, 1.0 if stopped else 0.4)
