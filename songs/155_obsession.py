"""A pattern someone can't stop tracing: one square, drawn in ballpoint, over and over, tighter every time.

The truss has four squares nested in each face, a rail inside a rail. A bone-white pen (the lead: every
note shoves it on) walks the outer one, comes back round, and goes over it again one rail further in.
Each lap takes half as long as the last: 16 beats, 8, 4, 2, 1, 1. The line it leaves is wet red and
dries to blue. That's the whole intro: one pen, one side of the cube, everything else black.
Breakdown: the hand lifts and the square drifts loose off the page, a tilted blue outline that shrinks
and never quite closes. First drop: the square is scored in, one hard red side on each beat, one rail tighter
each bar, then the box closes on a single corner in four jerks, again and again. Second drop: the
square won't close any more. It buckles into a six-sided loop bent round the cube, traced from both
ends at once, red against blue.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "01 Obsession", "artist": "", "bpm": 174, "seconds": 254}
SWATCHES = {"ballpoint": "#1626ff", "wet": "#ff1420", "bone": "#fff1dc"}
KNOBS = {"pen": Knob(1.0, 0.3, 1.5), "ink": Knob(1.0, 0.2, 1.5), "memory": Knob(1.0, 0.3, 2.5)}
PADS = {"score": Pad("fire", "wet"), "fixate": Pad("hold", "bone")}

LAPS = np.array([16, 8, 4, 2, 1, 1.0])  # beats for each time round, 32 in all
STARTS = np.concatenate(([0], np.cumsum(LAPS)))
FACES = (5, 0, 4, 1, 3, 2)  # the order it fixates on the sides of the cube
BENT = (0, 1, 3, 7, 6, 4)   # six corners, never three edges in one flat square
GRIP = (2.75, 1.9, 1.05, 0.42)  # how far the closing box still reaches from its corner


def _rail(m):
    return np.where(m > 1.305, 0, np.where(m > 1.15, 1, np.where(m > 1.0, 2, 3)))


def _loops(cube):
    """For each loop: how far round each light is (in sides, -1 off it), and which rail."""
    out = []
    for face in range(6):
        axis, sign = face // 2, 2 * (face % 2) - 1
        a, b = (cube.xyz[:, j] for j in range(3) if j != axis)
        m = np.maximum(np.abs(a), np.abs(b))
        w = np.maximum(m, 0.1)
        side = np.where(b >= m - 1e-4, 0, np.where(a >= m - 1e-4, 1, np.where(-b >= m - 1e-4, 2, 3)))
        go = np.choose(side, (a, -b, -a, b)) / w
        u = (side + np.clip(0.5 + 0.5 * go, 0, 0.9999)).astype(np.float32)
        u[cube.xyz[:, axis] * sign < 0.9] = -1
        out.append((u, _rail(m), 4))
    u, best = np.full(cube.n, -1, np.float32), np.full(cube.n, 9.0)
    rail = np.zeros(cube.n, int)
    for i in range(6):
        a, b = BENT[i], BENT[(i + 1) % 6]
        idx, far = cube.route(a, b)
        axis = (4, 2, 1).index(a ^ b)
        others = [j for j in range(3) if j != axis]
        off = np.abs(cube.xyz[idx][:, others] - cube.corner_xyz[a][others])
        gap = off.sum(axis=1)
        new = gap < best[idx]
        best[idx[new]] = gap[new]
        u[idx[new]] = i + np.clip(far[new], 0, 0.9999)
        rail[idx[new]] = np.minimum(3, (off.max(axis=1)[new] > 0.15) * 2 + (off.min(axis=1)[new] > 0.02))
    out.append((u, rail, 6))
    return out


def setup(cube):
    return {
        "hero": Hero("lead", 300, 950), "score": Score(), "at": Place(cube), "loops": _loops(cube),
        "reach": [np.abs(cube.xyz - c).max(axis=1).astype(np.float32) for c in cube.corner_xyz],
        "wet": np.zeros(cube.n, np.float32), "dry": np.zeros(cube.n, np.float32),
        "clock": 0.0, "shove": 0.0, "shoved": 0.0, "last": None, "jab": 0.0, "float": 0.0, "slam": 0.0,
        "lift": 0.0, "acts": 0, "age": 0.0,  # acts: big drops, not the kick coming back after a gap
    }


def _behind(u, tip, sides):
    """How far each light is behind the pen, in sides."""
    return np.where(u >= 0, (tip - u) % sides, 99.0)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["wet"][:] = st["dry"][:] = 0
        st["last"], st["clock"], st["acts"], st["age"] = None, 0.0, 0, 0.0
    st["age"] += beats
    if s.drop and (not st["acts"] or st["age"] > 192):
        st["acts"], st["age"] = st["acts"] + 1, 0.0
    if s.drop or f.pad["score"].pressed:
        st["wet"][:] = st["dry"][:] = 0
        st["clock"], st["last"], st["slam"] = 0.0, None, 1.0
        st["lift"] = 0.0  # the hand comes down at once
    if f.freeze:
        beats = 0.0
    old = st["clock"]
    st["clock"] += beats
    # Stay on the beat: a beat heard near a whole number pulls the clock to it
    if s.ear.beat and beats:
        st["clock"] += 0.3 * (round(st["clock"]) - st["clock"])
        st["clock"] = max(st["clock"], old)
    clock = st["clock"]
    now, phrase = clock % 32, int(clock // 32)
    storm, calm = s.storm, s.drive < 0.5 and s.storm < 0.5
    st["lift"] += (calm - st["lift"]) * (1 - np.exp(-beats / 2))
    lift = st["lift"]

    # Where the hand is: laps that halve, plus a shove for every note
    lap = min(5, int(np.searchsorted(STARTS, now, "right")) - 1)
    part = (now - STARTS[lap]) / LAPS[lap]
    if h.note:
        st["shove"] += 0.5
        st["jab"] = 1.0
    st["shoved"] += (st["shove"] - st["shoved"]) * (1 - np.exp(-beats / 0.12))
    st["jab"] *= np.exp(-beats / 0.6)
    st["slam"] *= np.exp(-beats / 1.2)

    raging = storm > 0.45
    broken = raging and st["acts"] >= 2
    act = min(2, s.opened // 32) if not s.drops else 2
    scene = phrase % 4 if raging else -1
    if broken:
        which = 6 if scene % 2 == 0 else FACES[phrase % 6]
    else:
        which = FACES[(phrase if not raging else int(clock // 16)) % 6]
    u, rail, sides = st["loops"][which]
    ring = min(3, lap) if not raging else int(clock // 4) % 4
    if f.pad["fixate"].held:
        ring = 3
    turn = 0.0 if part < 0 else part
    tip = (phrase * 6 + lap + turn) * sides + st["shoved"]
    if raging:
        tip = clock * 0.5 + st["shoved"]

    # --- the ink ---------------------------------------------------------------
    keep = k["memory"]
    st["wet"] *= np.exp(-beats / ((0.75 if raging else 1.6) * keep))
    st["dry"] *= np.exp(-beats / ((2.0 if raging else 9.0) * keep))
    here = (which, ring, sides)
    last, st["last"] = st["last"], (here, tip)
    if last and last[0] == here and tip > last[1] and not lift > 0.6:
        # The pen's own line, all the way from where it was, so nothing is skipped
        line = (_behind(u, tip, sides) <= min(sides, tip - last[1] + 0.01)) & (rail == ring)
        st["dry"][line] = 1.0
        if not raging:
            st["wet"][line] = 1.0

    hard, blue = np.zeros_like(st["wet"]), np.zeros_like(st["wet"])
    hot = 0.0  # how bone-white the landing still is
    if raging:
        step = clock % 1
        beat = int(clock)
        punch = 0.35 + 0.65 * np.exp(-step / 0.35)
        closing = scene in (1, 3)
        if closing:
            # A box shut on one corner in four jerks. In the last two bars it can't wait for the beat.
            quick = 2 if now >= 24 else 1
            jerk = int(clock * quick)
            grip = GRIP[jerk % 4]
            spots = [(jerk // 4 * 3 + 1) % 8]
            if scene == 3 or broken:
                spots.append(7 - spots[0])
            for spot in spots:
                gap = st["reach"][spot] - grip
                # Its near side is solid, its arms are only a rail, so it reads as a cage closing
                front = np.clip(1.4 - np.abs(gap + 0.2) / 0.22, 0, 1)
                hard = np.maximum(hard, inside(gap) * (0.34 + 0.2 * (jerk % 4 == 3)) * (st["at"].run % 3 == 0))
                hard = np.maximum(hard, front)
                if jerk % 4 == 3:
                    hard = np.maximum(hard, inside(gap))
            hard *= punch
        else:
            # One side of the square on each beat, scored in
            loops = [(u, rail, sides, 1)]
            if scene == 2 and not broken:
                loops.append((*st["loops"][which ^ 1], -1))  # the far side, the other way round
            for u_, rail_, n_, way in loops:
                sidle = np.floor(u_)
                a = (way * beat) % n_
                on = (u_ >= 0) & (sidle == a)
                if broken:  # from both ends at once
                    other = (u_ >= 0) & (sidle == (n_ - 1 - beat) % n_) & ~on
                    blue = np.maximum(blue, other * (rail_ >= ring - 1) * punch * 1.3)
                sharp = on & (rail_ >= ring)  # each bar the outer rail is given up
                if ring == 3:
                    sharp = on & (rail_ >= 2)
                st["wet"][sharp] = np.maximum(st["wet"][sharp], punch)
                st["dry"][sharp] = 1.0
        # The landing: all four nested squares at once, pressed so hard they go bone-white for a beat,
        # then red, eaten from the outside in
        if s.since < 4:
            edge = int(s.since)
            hot = float(np.clip(1.25 - s.since * 0.75, 0, 1)) * 0.85
            hard = np.maximum(hard, (u >= 0) * (rail >= edge) * (0.45 + 0.55 * np.exp(-(s.since % 1) / 0.3)))

    wet = np.maximum(st["wet"] ** 1.3, hard)
    show = k["ink"] * alive * (1 - 0.8 * lift)
    rgb += c["ballpoint"] * (np.clip(st["dry"] - 2 * wet, 0, 1) * (0.6 if not raging else 0.75) * show + blue * alive)[:, None]
    red = c["wet"] + (c["bone"] - c["wet"]) * hot
    rgb += red * (wet * (1.0 if raging else 0.75) * show)[:, None]
    # Kicks press down on the page: the corners of tonight's square, one after another
    if not raging and s.drive > 0.4 and act:
        press = s.ear.thump * s.drive * alive
        turnx = s.ear.beats % 4
        near = (u >= 0) & (np.abs((u - turnx + 2) % 4 - 2) < (0.12 if act == 1 else 0.2)) & (rail != ring)
        rgb += c["wet"] * (near * press * 0.8)[:, None]

    # --- the breakdown: the square comes off the page --------------------------------
    st["float"] += beats / 32
    if lift > 0.02:
        q = st["float"] * 2 * np.pi
        p = turned(f.cube.xyz, yaw=0.6 * q, pitch=0.62 + 0.25 * np.sin(q), roll=0.3 * np.cos(0.7 * q))
        sheet = np.abs(p[:, 1] - 0.55 * np.sin(1.3 * q))
        round_ = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) % 1
        gap = (round_ - st["float"] * 2) % 1
        line = np.clip(1.4 - sheet / 0.15, 0, 1) * (gap > 0.14)  # never quite closed
        echo = np.clip(1.3 - np.abs(sheet - 0.42) / 0.08, 0, 1) * (gap > 0.5)
        rgb += c["ballpoint"] * ((line + 0.45 * echo) * lift * alive)[:, None]
        rgb += c["wet"] * (line * (gap > 0.9) * lift * alive)[:, None]
    rgb *= s.light

    # --- the pen, last and brightest ----------------------------------------------------
    loud = max(h.level * h.on, st["jab"])
    long_ = 0.10 + 0.5 * st["jab"]
    back = _behind(u, tip, sides)
    nib = np.clip((long_ - back) / 0.04, 0, 1) * (rail >= min(ring, 2) if raging else np.abs(rail - ring) <= 1)
    nib = nib * (0.35 + 0.75 * loud) * k["pen"] * alive * s.hero_light
    rgb *= (1 - np.clip(nib, 0, 1))[:, None]
    rgb += c["bone"] * nib[:, None]
