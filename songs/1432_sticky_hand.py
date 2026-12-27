"""A stretchy sticky toy hand. A jelly-green palm is slapped onto a top corner and in a breakdown all that's left of
its arm is one thin strand, dangling down the post and trembling, with blobs of light sliding down it with the voice.
In the build the fingers peel off one at a time. A beat before the drop it lets go in the dark, whips round the cube,
and slaps the nearest post with a wet splat exactly on the hit. The strands it leaves stay stretched and bright, and it
slaps again every bar. Later a pink hand joins on the far corner, then one hand tumbles corner to corner on every beat,
then the two are stuck to each other and pull at one stretched edge, and neither can let go.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Can't Let Go", "artist": "Bachelors of Science", "bpm": 175, "seconds": 334}
SWATCHES = {"jelly": "#38f01e", "gloss": "#eaffb8", "goo": "#0c7a22", "pink": "#ff1f7a", "blush": "#ffd0e0"}
SIDE = 2.7
HOME = 7
TAU = 2 * np.pi


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    half = np.zeros(cube.n, bool)   # which of two fingers this strip belongs to
    rank = np.full(cube.n, 0.45, np.float32)  # a thin arm lights only the strips with a low rank
    p = np.stack((x, y, z), 1)
    order = {}
    for i, part in enumerate(cube.runs):
        if cube.edges[part.start]:
            a, b = p[part.start], p[part.stop - 1]
            axis = int(np.abs(b - a).argmax())
            others = [k for k in range(3) if k != axis]
            key = (axis,) + tuple(np.sign(a[others]))
            order.setdefault(key, []).append((float(np.abs(a[others]).sum()), i))
            half[part] = np.abs(a[others[0]]) > 1.17
        elif cube.diagonals[part.start]:
            rank[part] = 0.1
    for strips in order.values():
        for place, (_, i) in enumerate(sorted(strips, reverse=True)):
            rank[cube.runs[i]] = place / 8
    routes = {}
    for a in range(8):
        for bit in (1, 2, 4):
            idx, along = cube.route(a, a ^ bit)
            routes[a, a ^ bit] = (np.asarray(idx), (along * SIDE).astype(np.float32), rank[idx], half[idx])
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "routes": routes, "rng": cube.rng,
            "palm": [np.asarray(c) for c in cube.corner], "hands": [new_hand(HOME), new_hand(0)],
            "prints": np.zeros(8), "stick": np.ones(5), "count": 0, "tap": np.full(5, 9.0),
            "goo": np.zeros(cube.n, np.float32), "shine": np.zeros(cube.n, np.float32), "pull": 0.0, "thrown": False, "resting": 0.0}


def new_hand(at):
    path = [at ^ 2 ^ 4, at ^ 2, at]
    return {"at": at, "path": path, "head": 2 * SIDE, "tail": 0.0, "fly": None, "last": 1.0, "slap": 9.0,
            "beads": [], "on": 0.0}


def throw(hand, path, last):
    """Let go and whip along these corners, landing after this many beats."""
    hand.update(path=path, head=0.0, tail=0.0, fly=0.0, last=last)
    hand["beads"].clear()


def way(rng, a, b):
    path = [a]
    for bit in rng.permutation([1, 2, 4]):
        if (a ^ b) & int(bit):
            path.append(path[-1] ^ int(bit))
    return path


def home(at):
    """From any corner down to the floor, round it, and up the near post."""
    path = [at] if not at & 2 else [at, at ^ 2]
    floor = [5, 4, 0, 1]
    k = floor.index(path[-1])
    while len(path) < 3 or path[-1] != 5:
        k = (k + 1) % 4
        path.append(floor[k])
    return path + [HOME]


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, m["rng"]
    green, rose = m["hands"]
    if f.discontinuity:
        m["hands"][:] = green, rose = new_hand(HOME), new_hand(0)
        m["prints"][:], m["thrown"] = 0, False
    alive = min(1.0, 5 * f.energy)
    raging = bool(s.drops) and s.storm > 0.45
    song = f.track
    late = s.drops > 2 or bool(song and song.duration and song.elapsed > 0.55 * song.duration)
    scene = (s.scene + late) % 4 if raging else -1
    calm = not raging and s.drive < 0.45

    # --- letting go and slapping -----------------------------------------------------------
    if s.togo < 0.95 and s.since > 19 and not m["thrown"]:
        m["thrown"] = True                     # it leaves early, so that it lands on the hit
        m["prints"][green["at"]] = 1.0
        throw(green, home(green["at"]), max(0.25, s.togo))
    if s.togo > 4 and s.since > 2:
        m["thrown"] = False
    if s.drop:
        if not m["thrown"]:
            m["prints"][green["at"]] = 1.0
            green["path"] = home(green["at"])
        full = (len(green["path"]) - 1) * SIDE
        green.update(at=HOME, fly=None, slap=0.0, head=full, tail=max(0.0, full - 2 * SIDE))
        m["thrown"] = False
        m["count"] = 0
    elif ear.beat:
        m["count"] += 1
        n = m["count"]
        ready = green["fly"] is None
        # it leaves a beat early, so that it lands on one
        if raging and ready and n > 2:
            at = green["at"]
            if scene == 2:  # tumbling, a corner a beat
                back = green["path"][-2]
                turns = [at ^ b for b in (1, 2, 4) if at ^ b != back]
                throw(green, [at, turns[int(rng.integers(len(turns)))]], 0.6)
            elif scene == 3 and n % 8 == 3 or scene < 2 and n % 4 == 3:
                to = at ^ (int((3, 5, 6)[int(rng.integers(3))]))
                throw(green, way(rng, at, to), 0.92)
                m["prints"][at] = 1.0
            if scene == 3 and n % 8 == 5 or scene == 1 and green["fly"] == 0.0 and rose["fly"] is None:
                goal = green["at"] ^ 4 if scene == 3 else green["path"][-1] ^ 7
                if goal != rose["at"]:
                    m["prints"][rose["at"]] = 1.0
                    throw(rose, way(rng, rose["at"], goal), 0.92)
        elif not raging and ready and s.drive > 0.45:
            m["tap"][n % 5] = 0.0  # drumming its fingers
            if n % 32 == 31:
                m["prints"][green["at"]] = 1.0
                throw(green, way(rng, green["at"], (green["at"] ^ 5) | 2), 0.92)
    if not raging and green["fly"] is None and not green["at"] & 2:
        throw(green, [green["at"], green["at"] ^ 2], 1.5)  # home to a top corner to hang
    if calm and green["fly"] is None and green["slap"] > 2 and (len(green["path"]) != 3 or green["path"][1] != green["at"] ^ 2):
        at = green["at"]  # the arm starts to sag
        green.update(path=[at ^ 2 ^ 4, at ^ 2, at], head=2 * SIDE, tail=2 * SIDE - 0.4)

    rose["on"] += ((scene in (1, 3)) - rose["on"]) * (1 - np.exp(-beats / 0.4))
    green["on"] = 1.0
    m["tap"] += beats
    peel = np.ones(5)
    if calm and s.togo < 20:  # one finger every four beats, the last holds till the end
        peel = np.clip(s.togo - np.array([15, 11, 7.5, 4.5, 0.5]) + 0.5, 0, 1)
    m["stick"] += (peel - m["stick"]) * (1 - np.exp(-beats / 0.12))
    m["prints"] *= np.exp(-beats / (9 if raging else 5))
    m["pull"] += beats

    # On the hit it's at full level at once, and in the dark before it you see only the whip
    show = max(s.hero_light, float(s.since < 2), 0.8 * (m["thrown"] and green["fly"] is not None)) * alive
    stain = c["goo"] * 1.1 if not raging else 0.62 * c["jelly"]
    for corner in np.flatnonzero(m["prints"] > 0.06):
        mark = m["prints"][corner] * alive * max(s.light, float(s.since < 2))
        rgb[m["palm"][corner]] += stain * mark
        for bit in (1, 2, 4):  # a whole handprint, wiped back as it dries
            idx, along, _, side = m["routes"][corner, corner ^ bit]
            smear = (along > 0.3) & (along < 0.35 + (0.75 + 0.2 * side) * min(1.0, 1.6 * m["prints"][corner]))
            rgb[idx[smear]] += stain * mark

    # --- the hands -------------------------------------------------------------------------
    for hand, tone, white in ((green, c["jelly"], c["gloss"]), (rose, c["pink"], c["blush"])):
        path = hand["path"]
        full = (len(path) - 1) * SIDE
        if hand["fly"] is not None:
            hand["fly"] += beats
            q = min(1.0, hand["fly"] / hand["last"])
            hand["head"] = full * q**1.15
            if hand is green and m["thrown"]:
                hand["tail"] = max(0.0, hand["head"] - 2.0)      # a tight whip, not a wall of light
            if q >= 1:
                hand.update(at=path[-1], fly=None, slap=0.0, head=full)
        hand["slap"] += beats
        age, flying = hand["slap"], hand["fly"] is not None
        if not flying:  # the arm snaps after it, jiggles, and sags when nothing's going on
            jiggle = 0.35 * np.cos(TAU * age / 0.9) * np.exp(-age / 1.3)
            hang = full if not raging and age > 2 else (4.6 if raging else 2.2) + jiggle + 0.35 * h.level
            goal = max(0.0, full - hang)
            hand["tail"] += (goal - hand["tail"]) * (1 - np.exp(-beats / (0.22 if goal > hand["tail"] else 3.5)))
        if hand["on"] < 0.05:
            continue
        goo, shine = m["goo"], m["shine"]
        goo[:], shine[:] = 0, 0
        head, tail = hand["head"], hand["tail"]
        long = max(0.3, head - tail)
        if h.note and not flying:
            hand["beads"] = hand["beads"][-3:] + [0.0]
        hand["beads"] = [b + beats * 1.5 for b in hand["beads"] if b < long]
        fat = np.clip(1.9 / long, 0.22, 1.0)
        for i in range(len(path) - 1):
            idx, along, rank, _ = m["routes"][path[i], path[i + 1]]
            pos = along + i * SIDE
            on = (pos > tail) & (pos < head)
            if not on.any():
                continue
            rel = (pos - tail) / long
            wide = (max(fat, 0.55) if raging else fat) + (1 - fat) * np.abs(2 * rel - 1) ** 5
            if calm:                              # one strand, that trembles
                wide = 0.06 + 0.08 * (np.sin(9 * pos - 5.0 * f.t) > 0.8) * (h.level > 0.3)
            lit = (on & (rank < wide)) * ((0.62 if calm else 0.86 if raging else 0.38) + 0.30 * h.level)
            if flying:
                lit = lit * (0.8 + 0.9 * rel**2)
            for b in hand["beads"]:
                near = on & (np.abs(head - 0.3 - b - pos) < 0.17)
                lit = np.where(near, 0.9, lit)
                shine[idx[near & (rank < 0.5)]] = 0.35
            goo[idx] = np.maximum(goo[idx], lit)
        if flying:  # a balled fist at the end of the arm
            i = min(int(head / SIDE), len(path) - 2)
            idx, along, _, _ = m["routes"][path[i], path[i + 1]]
            fist = np.abs(along + i * SIDE - head) < 0.24
            goo[idx[fist]] = 1.0
            shine[idx[fist]] = 0.8
        else:
            at, arm = hand["at"], path[-2]
            splash = np.exp(-age / 0.55)
            palm = m["palm"][at]
            goo[palm] = np.maximum(goo[palm], (0.40 if calm else 0.80) + 0.3 * max(h.level, splash))
            shine[palm] = 0.55 * splash + 0.25 * h.level * (1 - splash)
            finger = 0
            for bit in (1, 2, 4):
                there = at ^ bit
                idx, along, rank, side = m["routes"][at, there]
                if there == arm:
                    pairs = ((4, along < 9),)  # the thumb lies along the arm
                else:
                    pairs = ((finger, side), (finger + 1, ~side))
                    finger += 2
                for j, strip in pairs:
                    lift = np.exp(-np.square((m["tap"][j] - 0.25) / 0.16)) * 0.6
                    stuck = (m["stick"][j] if hand is green else 1.0) * (1 - lift)
                    reach = 0.3 + ((0.55 if j == 4 else 0.62 + 0.16 * (j % 2)) + 0.12 * h.level) * stuck * (0.6 if calm else 1)
                    on = strip & (along < reach) & (along > 0.3) & (reach > 0.36)
                    goo[idx[on]] = np.maximum(goo[idx[on]], 0.30 if calm else 0.85)
                    tip = on & (along > reach - 0.13)
                    goo[idx[tip]], shine[idx[tip]] = (0.6, 0.2) if calm else (1.0, 0.55)
                if age < 3:  # the splat: goo shoots out along all three edges, then draws back in
                    star = (2.2 if raging else 1.3) * np.clip(0.6 + age / 0.12, 0, 1) * np.exp(-max(0.0, age - 0.12) / (1.3 if raging else 0.75))
                    wet = (along < star) & (along > 0.3)
                    goo[idx[wet]] = np.maximum(goo[idx[wet]], 0.95)
                    for k, far in enumerate((1.5, 2.2)):  # and drops fly on ahead
                        spot = 0.4 + far * (1 - np.exp(-age / 0.3))
                        drop = np.abs(along - spot) < 0.075
                        shine[idx[drop]] = np.maximum(shine[idx[drop]], 0.9 * np.exp(-age / (0.8 + 0.3 * k)))
        level = show * hand["on"] if hand is green else show * hand["on"] * s.light
        rgb += tone * (goo * level)[:, None] + white * (shine * level)[:, None]

    # --- stuck to each other ------------------------------------------------------------------
    if scene == 3 and green["fly"] is None and rose["fly"] is None and green["at"] ^ rose["at"] in (1, 2, 4):
        idx, along, rank, _ = m["routes"][green["at"], rose["at"]]
        tug = 0.5 + 0.30 * np.sin(TAU * m["pull"] / 2) * (0.5 + 0.5 * ear.rumble)
        mine = along < tug * SIDE
        thick = 0.35 + 0.65 * max(ear.thump, h.level)
        band = (rank < thick) * 0.8 * show
        rgb[idx] = np.where(mine[:, None], c["jelly"], c["pink"]) * band[:, None]
        rgb[idx] += c["gloss"] * ((np.abs(along - tug * SIDE) < 0.12) * show)[:, None]
