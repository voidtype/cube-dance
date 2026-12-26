"""A seventies game-show tug of war. A gold knot sits on a top edge with a striped rope over both
corners, an orange team hauling down one post and a cream team down the other, white flared
trousers stomping at the bottom. Every "na" in the song jerks the knot: three pulls one way, then
the rope slips back. Each chorus somebody lets go. The knot whips right round the frame on the
winners' rope and the losers fall down their post into a heap of dots, then two new teams step up
on the next side. In the chorus a second match is pulled on the opposite side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Give It Up", "artist": "KC & The Sunshine Band", "bpm": 124.95, "seconds": 253}
SWATCHES = {"orange": "#ff5200", "cream": "#ffdc9a", "gold": "#ffb400", "flare": "#fff6e8", "floor": "#5a1200"}
KNOBS = {"strength": Knob(1.0, 0.3, 1.8), "crowd": Knob(0.7, 0, 1)}
PADS = {"let go": Pad("fire", "gold")}

TEAM = 0.86 + 0.19 * np.arange(4)      # where the four pullers stand, in edges from the middle of the rope
LAPS = ([3, 7, 6, 2], [3, 7, 5, 4, 6, 2], [7, 5, 1, 3, 2, 6])  # ways round the frame for a loose knot


def setup(cube):
    at = Place(cube)
    sides = []
    for h, d in ((at.x, at.z), (-at.z, at.x), (-at.x, -at.z), (at.z, -at.x)):
        over = at.y > np.abs(h)
        u = np.where(over, h / 2, np.sign(h) * (0.5 + (1 - at.y) / 2))
        on = np.flatnonzero((d > 0.72) & ((at.y > 0.72) | (np.abs(h) > 0.72)))
        sides.append((on, u[on].astype(np.float32)))
    laps = []
    for way in LAPS:
        u = np.full(cube.n, -50.0, np.float32)
        for i, a in enumerate(way):
            px, p = cube.route(a, way[(i + 1) % len(way)])
            u[px] = i + p
        px = np.flatnonzero(u > -9)
        laps.append((px, u[px], len(way)))
    return {"hero": Hero("voice", 300, 1150), "score": Score(), "at": at, "sides": sides, "laps": laps,
            "rng": cube.rng, "knot": 0.0, "aim": 0.0, "speed": 0.0, "way": 1, "count": 0, "side": 0, "free": 99.0,
            "round": 0, "lost": 1, "act": 0, "yank": 0.0, "foot": 0, "dots": np.ones(18), "fall": np.zeros(18),
            "clap": 0.0, "last": 99.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(free=99.0, knot=0.0, aim=0.0, speed=0.0, act=s.scene, last=99.0)
    st["free"] += beats
    st["last"] += beats

    # Somebody lets go: at a drop, and every eight bars while the band is going
    turn = s.scene != st["act"]
    st["act"] = s.scene
    if s.drop or f.pad["let go"].pressed or (turn and s.drive > 0.5 and st["last"] > 16):
        st.update(free=0.0, last=0.0, lost=-1 if st["knot"] > 0 else 1)
        st["round"] += 1
        st["dots"] = 0.95 - 0.85 * st["rng"].random(18)
        st["fall"] = 0.35 * st["rng"].random(18)
    free = st["free"]

    # Three pulls and a slip
    st["yank"] *= np.exp(-beats / 0.45)
    if h.note and free > 5:
        st["count"] += 1
        if st["count"] % 4:
            st["aim"] = float(np.clip(st["aim"] + 0.15 * st["way"] * f.knob["strength"], -0.4, 0.4))
        else:
            st["way"] = -st["way"]
            st["aim"] = 0.08 * st["way"]
        st["yank"] = 1.0
    if ear.beat:
        st["foot"] += 1
    push = 260 * (st["aim"] - st["knot"]) - 20 * st["speed"]
    st["speed"] += push * min(dt, 0.03)
    st["knot"] += st["speed"] * min(dt, 0.03)
    k = float(np.clip(st["knot"], -0.47, 0.47))
    heave = 0.05 * ear.thump

    orange, cream = c["orange"], c["cream"]
    busy = float(np.clip(s.storm, 0, 1))
    # The step-up of a new pair of teams, one puller at a time
    ready = float(np.clip((free - 4.5) / 2, 0, 1))
    first = (st["round"]) % 4
    for twin, much in ((0, 1.0), (2, busy)):
        if much < 0.03 or ready <= 0:
            continue
        on, u = st["sides"][(first + twin) % 4]
        knot = -k if twin else k
        off = u - knot
        left = u < knot
        away = np.abs(u)
        paint = np.where(left[:, None], orange, cream)
        rope = ((off * 9) % 1 < 0.5) & (away < 0.72)
        light = rope * (0.10 + 0.14 * s.drive + 0.3 * h.level)
        pull = np.where(left, st["way"] * (-1 if twin else 1) < 0, st["way"] * (-1 if twin else 1) > 0)
        gap = np.abs(away[:, None] - (TEAM[None] + heave + 0.03 * st["yank"] * 1.0)).min(axis=1)
        folk = (gap < 0.052) & (away < 0.72 + 0.8 * ready)
        light = light + folk * (0.34 + 0.25 * ear.thump + 0.5 * st["yank"] * pull)
        # White flares, one leg a beat, wider at the hem
        leg = np.where(left, st["foot"] % 2 == 0, st["foot"] % 2 == 1)
        hem = np.clip((away - 1.36) * 25, 0, 1) * leg * ear.thump * s.drive
        rgb[on] += (paint * light[:, None] + c["flare"] * (0.95 * hem)[:, None]) * much

    # The crowd claps from the posts nobody is pulling on
    st["clap"] = 1.0 if ear.snap and s.drive > 0.5 else st["clap"] * np.exp(-beats / 0.25)
    if st["clap"] > 0.05 and f.knob["crowd"] > 0 and busy < 0.9:
        seat = (g.y < -0.86) & (((g.x + g.z) * 11).astype(int) % 3 == 0)
        rgb += (seat * 0.35 * st["clap"] * f.knob["crowd"] * s.drive)[:, None] * c["orange"]

    # A loose knot, the winners' rope cracking behind it, and the losers in a heap
    if free < 12:
        beat_side = st["lost"]
        winner, loser = (orange, cream) if beat_side > 0 else (cream, orange)
        road, lap, size = st["laps"][(st["round"] - 1) % 3]
        head = size * min(1.0, free / 4.5) ** 0.8
        for shift in (0, size / 2) if free < 5.2 else ():
            tail = (head + shift - lap) % size
            gone = float(np.clip((5.2 - free) / 0.7, 0, 1))
            whip = np.clip(1 - tail / 1.9, 0, 1) * ((lap * 6) % 1 < 0.55) * (tail > 0.12)
            glow = (whip * 0.95 * gone)[:, None] * winner
            rgb[road] += glow + ((tail < 0.17) * gone)[:, None] * c["flare"]
        # They let go at the top and drop, each a moment after the last
        t = np.maximum(0, free - 0.3 - 3 * st["fall"])
        y = st["dots"] * 2 - 1 - 0.55 * t * t
        old = float(np.clip((11.5 - free) / 3, 0, 1))
        for q in (0, 2):
            on, u = st["sides"][(first + 3 + q) % 4]
            mine = np.sign(u) == beat_side
            px, high = on[mine], 2 - 2 * np.abs(u[mine])
            hit = (np.abs(high[:, None] - y[None]) < 0.042).any(axis=1)
            rgb[px] += (hit * 0.85 * old)[:, None] * loser
        pile = float(np.mean(y < -0.9))
        near = g.gaps[:, 5 if beat_side > 0 else 1], g.gaps[:, 2 if beat_side > 0 else 6]
        heap = np.minimum(*near) < 0.42 * pile * (0.75 + 0.5 * g.lane)
        rgb += (heap * (g.grain > 0.45) * 0.8 * old)[:, None] * loser

    rgb *= s.light
    # The knot, on top of everything
    if free > 4.5:
        glow = (0.5 + 0.5 * h.shine) * s.hero_light
        for twin, much in ((0, 1.0), (2, busy)):
            on, u = st["sides"][(first + twin) % 4]
            off = np.abs(u - (-k if twin else k))
            size = 0.085 + 0.05 * st["yank"]
            rgb[on[off < size + 0.045]] *= 1 - 0.95 * much
            rgb[on] += ((off < size) * glow * much)[:, None] * c["gold"]
            rgb[on] += ((off < size * 0.45) * h.shine * glow * much)[:, None] * c["flare"]
