"""An ant on a twisted loop of paper. A ribbon runs round six of the cube's beams, rust on one face and pearl on the
other, with one half twist where it pinches to a line and turns over. A black ant walks the middle of it, always
forwards, a step for every note of the lead, and its steps glow behind it. At first there's only the paper under its
feet, then more each act. In a breakdown the ribbon turns edge-on, a single line with the ant on it. The first drop
runs a white cut down the middle, and instead of two loops it falls open as a single thin one, twice as long, over the
rest of the cube. The second drop cuts that too, and it comes apart as two linked rings, one rust and one pearl,
sliding against each other. The ant still walks."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "One Way (Original Mix)", "artist": "Technimatic", "bpm": 175, "seconds": 312}
SWATCHES = {"rust": "#ff4208", "pearl": "#dfe6ff", "step": "#ffc46a", "cut": "#ffffff"}
FIRST = (7, 6, 2, 0, 1, 5)   # one lap of the ribbon, corner to corner
SECOND = (7, 3, 2, 6, 4, 5)  # where the other half falls when it's cut
LAP = 6


def ribbon(cube, walk):
    """One lap: which lights, how far along (in edges), how far off the middle line, and which face of the beam."""
    xyz = np.asarray(cube.xyz, np.float32)
    diagonal, corner = np.zeros(cube.n, bool), np.zeros(cube.n, bool)
    diagonal[np.flatnonzero(cube.diagonals)] = True
    corner[np.flatnonzero(cube.corners)] = True
    axes = [(4, 2, 1).index(walk[k] ^ walk[(k + 1) % LAP]) for k in range(LAP)]
    plus = (axes[0] + 1) % 3
    where, off, out = np.full(cube.n, -9.0), np.zeros(cube.n), np.zeros(cube.n)
    for k in range(LAP):
        axis, before = axes[k], axes[k - 1]
        if k and plus == axis:
            plus = before  # the same side of the paper carries on round the corner
        idx, along = cube.route(walk[k], walk[(k + 1) % LAP])
        minus = 3 - axis - plus
        a, b = np.abs(xyz[idx, plus]) - 1.15, np.abs(xyz[idx, minus]) - 1.15
        keep = ~diagonal[idx]
        mine = keep & ~(corner[idx] & (along < 0.5))
        where[idx[mine]] = k + along[mine]
        off[idx[mine]], out[idx[mine]] = ((a - b) / np.sqrt(2))[mine], (a + b)[mine]
    # A corner belongs to the beam that arrives there, spread as far as the one that leaves
    idx = np.flatnonzero(where > -1)
    return {"idx": idx, "u": where[idx].astype(np.float32), "w": off[idx].astype(np.float32),
            "face": np.where(out[idx] > 0, 1, -1).astype(np.float32)}


def setup(cube):
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "one": ribbon(cube, FIRST), "two": ribbon(cube, SECOND),
            "ant": 0.4, "goal": 0.4, "twist": 3.2, "steps": [], "open": 1.0, "paper": 0.8, "slide": 0.0, "cut": False, "mode": 0}


def gap(u, at, long):
    """How far ahead of a point, the short way round a closed loop."""
    return (u - np.float32(at) + long / 2) % long - long / 2


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats, thump = f.dt / s.span, s.ear.thump
    if f.discontinuity:
        st["steps"], st["mode"], st["paper"] = [], 0, 0.8
        st["ant"] = st["goal"] = st["ant"] % LAP
    if s.drop:
        st["mode"], st["steps"] = 1 if s.drops % 2 else 2, []
        st["ant"] = st["goal"] = st["ant"] % LAP
    elif st["mode"] and s.storm < 0.45:
        st["mode"], st["paper"] = 0, 1.5  # glued together again
        st["steps"] = []
        st["ant"] = st["goal"] = st["ant"] % LAP
    mode, since = st["mode"], s.since
    long = 2 * LAP if mode == 1 and since > 4 else LAP

    # --- the ant: always forwards, a step for every note
    pause = mode and since < 4  # it waits while the cut goes by
    if h.note:
        st["goal"] += 0.0 if pause else 0.16
        st["steps"] = st["steps"][-9:] + [[st["ant"] - 0.13, 0.0]]
    st["goal"] += 0.0 if pause else beats * (0.05 + 0.07 * (mode > 0))
    st["ant"] += (st["goal"] - st["ant"]) * (1 - np.exp(-beats / 0.12))
    st["twist"] += beats / 40
    ant = st["ant"]
    for one in st["steps"]:
        one[1] += beats
    st["steps"] = [one for one in st["steps"] if one[1] < 6]
    st["open"] += (np.clip(1.6 * s.drive - 0.3, 0.0, 1) - st["open"]) * (1 - np.exp(-beats / 2))
    if s.drop:
        st["open"] = 1.0
    st["paper"] = min(4.6, st["paper"] + beats / 44 * (f.energy > 0.05))
    st["slide"] += beats * 0.35

    def strip(part, start, side, tail, ahead, light, tone=None, walker=True, dashed=False):
        """Draw one lap of paper. side 0 is the whole width, 1 or -1 only that half of it."""
        u = part["u"] + np.float32(start)
        d = gap(u, ant, long)
        behind = (np.float32(ant) - u) % long
        # Rust faces out until the twist, where it narrows to a line and comes back pearl
        t = np.clip(gap(part["u"], st["twist"], LAP) / 1.3 + 0.5, 0, 1)
        lie = np.cos(np.pi * t * t * (3 - 2 * t))
        half = np.maximum(0.27 * np.abs(lie) * np.float32(st["open"]), 0.05)
        on = np.abs(part["w"]) < half
        if side:
            on = part["w"] * side > 0
        rust = (lie * part["face"] > 0) if tone is None else np.full(len(u), tone)
        if walker:
            seen = (behind < tail) | (d > 0) & (d < ahead)
            shade = np.where(d > 0, 1.0, (0.55 if mode else 0.32) + (0.45 if mode else 0.68) * np.exp(-behind / np.float32(1.5)))
        else:  # a ring with nobody on it: a length of paper sliding the other way
            seen, shade = (part["u"] + np.float32(st["slide"])) % LAP < tail, np.float32(0.8)
        if dashed:
            seen = seen & ((u * 4) % 1.0 < 0.55)
        glow = on * np.where(seen, shade * light, 0.035)
        if walker:
            for at, age in st["steps"]:  # the hero's own marks, kept for last
                mark = np.clip(1.5 - np.abs(gap(u, at, long)) / 0.035, 0, 1) * on
                steps[part["idx"]] = np.maximum(steps[part["idx"]], mark * np.float32(np.exp(-age / 1.8)))
            body = (d > -0.13) & (d < 0.10) & (np.abs(d + 0.04) > 0.009) & (np.abs(d - 0.045) > 0.009)
            glow = glow * ~body
            near = np.clip(1.5 - np.abs(np.abs(d + 0.015) - 0.17) / 0.05, 0, 1) * on
            steps[part["idx"]] = np.maximum(steps[part["idx"]] * ~body, near * np.float32(0.25 + 0.75 * h.level))
        colour = np.where(rust[:, None], c["rust"], c["pearl"] * np.float32(0.72))
        rgb[part["idx"]] += colour * glow[:, None].astype(np.float32)
        return u, on

    steps = np.zeros(f.cube.n, np.float32)
    beat = 0.70 + 0.30 * thump * s.drive
    if not mode:
        calm = 1 - st["open"]
        strip(st["one"], 0, 0, st["paper"] + 1.2 * calm, 0.8, 0.72 * beat)
    elif since < 4:  # the cut: all of the ribbon at once, and a white blade that goes round it once
        blade = 1.5 * since + 0.2
        u, on = strip(st["one"], 0, 0, LAP, 1.0, 1.0)
        gone = (u - np.float32(ant)) % LAP
        if mode == 2:  # the second time, two blades set off and meet on the far side
            gone, blade = np.minimum(gone, LAP - gone), blade / 2
        idx = st["one"]["idx"]
        rgb[idx] *= np.where((gone < blade) & (np.abs(st["one"]["w"]) < 0.1), 0.0, 1.0)[:, None].astype(np.float32)
        rgb[idx] += c["cut"] * (np.clip(1.5 - np.abs(gone - blade) / 0.07, 0, 1))[:, None]
    elif mode == 1:  # one thin loop, twice as long. The second half drops away from the first
        fall = min(1.0, (since - 4) / 2)
        tail = 4.4 + 3.0 * np.exp(-(since - 4) / 24) + 1.0 * thump
        dashed = s.scene % 2 == 1
        strip(st["one"], 0, 1, tail, 1.2, 1.10 * beat, dashed=dashed)
        strip(st["two"], LAP, -1, tail, 1.2, 1.10 * beat * fall, dashed=dashed)
    else:  # cut again: two rings, linked, sliding against each other
        fall = min(1.0, (since - 4) / 2)
        dashed = s.scene % 2 == 1
        strip(st["one"], 0, 1, 3.4 + 0.4 * thump, 0.9, 1.10 * beat, tone=True)
        strip(st["two"], 0, -1, 1.0 + 2.6 * fall, 0.9, 1.20 * beat * fall, tone=False, walker=False, dashed=dashed)
    rgb *= s.light
    tint = c["step"] * 1.15
    rgb += tint * (steps * s.hero_light)[:, None]
