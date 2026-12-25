"""AlterCast: cast again. One pool of living metal that can't settle on what it is.

It knows four shapes: a cube (eight brackets), a cross, a tilted ring, a spiral. Each one sets hard and
green for a moment, then the bass melts it: the metal sags, glows sulphur along its edge, and runs into
the next shape, leaving the empty violet mould behind. The bass is the hero: its notes choose when to melt,
its growl fattens the metal and heats it.

Intro: darkness and one bead of metal walking the frame; the mould only shows where the bead is near.
More beads arrive as the beat builds. Breakdown: no shape at all, blobs drift, touch and part.
Drop: the four shapes are stamped one a beat, twice round. Then the bass takes over the casting.
The second drop pours two metals at once, green and pink, dark where they overlap. Later scenes are hollow
castings with drops of metal running down the posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, turned

API = 1
SONG = {"title": "AlterCast", "artist": "KOAN Sound", "bpm": 130, "seconds": 273}
SWATCHES = {"patina": "#00b884", "sulphur": "#e2ff2e", "mould": "#5a14ff", "alloy": "#ff2f6d"}
KNOBS = {"metal": Knob(1.0, 0.5, 1.6), "melt": Knob(1.0, 0.0, 2.0)}
PADS = {"recast": Pad("fire", "sulphur"), "two metals": Pad("hold", "alloy")}
CUBE, CROSS, RING, SPIRAL = range(4)


def setup(cube):
    rng = cube.rng
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "beads": Walkers(cube, 4), "rng": rng, "bead_gap": None,
            "now": (CUBE, 0.0, 0.0, 1), "old": (SPIRAL, 0.4, 0.0, 1), "morph": 1.0, "pace": 1.0,
            "heat": 0.0, "age": 9.0, "turn": 0.0, "drip": 0.0, "stamp": 0, "two": 0.0, "hollow": 0.0,
            "full": 0.0, "flow": 0.0, "punch": 0.0, "was": 0.0}


def shape(st, cast, p):
    """Metres from each light to the metal of one casting."""
    kind, tilt, yaw, hand = cast
    g = st["at"]
    if kind == CUBE:  # brackets on the eight corners
        return g.arm * 1.3 - 0.66 + (st["xyz"][:, 1] - p[:, 1]) * 0.5
    if kind == CROSS:  # two crossed sheets, rolled
        q = turned(p, yaw, 0.0, tilt)
        return np.minimum(np.abs(q[:, 0]), np.abs(q[:, 1])) - 0.24
    if kind == RING:  # one hoop, always leaning
        q = turned(p, yaw, 0.62 * hand, 0.0)
        return np.abs(q[:, 1]) - 0.25
    turn = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * hand + yaw / 6.283 + p[:, 1] / 1.75) % 1.0
    return (np.abs(turn - 0.5) - 0.13) * 1.5


def recast(st, pace, order=None):
    rng = st["rng"]
    kind = (st["now"][0] + 1) % 4 if order is None else order
    st["old"], st["morph"], st["pace"], st["age"], st["heat"] = st["now"], 0.0, pace, 0.0, 1.0
    st["now"] = (kind, rng.uniform(-0.35, 0.35), rng.integers(0, 4) * 1.571 + 0.35, int(rng.choice((-1, 1))))


def edge(d, soft):
    return np.clip(0.5 - d / soft, 0, 1)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(morph=1.0, heat=0.0, full=0.0, stamp=0, two=0.0, hollow=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, beats):
        st[name] += (to - st[name]) * (1 - np.exp(-step / beats))

    # --- when to melt -------------------------------------------------------
    st["age"] += step
    st["heat"] *= np.exp(-step / 1.1)
    st["punch"] = 1.0 if ear.beat and s.drive > 0.4 else st["punch"] * np.exp(-step / 0.3)
    # a chorus that comes in without a breakdown before it still gets its eight stamps
    surge = st["was"] < 0.6 <= s.storm and s.since > 32
    st["was"] = s.storm
    if s.drop or surge:
        st["stamp"] = 8
        recast(st, 0.12, CUBE)
        st["full"] = 1.0
    elif st["stamp"] > 0:
        if st["age"] > 0.6 and ear.beat or st["age"] > 1.12:
            st["stamp"] -= 1
            recast(st, 0.15)
    elif f.pad["recast"].pressed or alive > 0.2 and (h.note and st["age"] > (1.7 if s.storm > 0.6 else 3.7)
                                                     or st["age"] > 8):
        recast(st, 0.9 if s.storm > 0.6 else 2.4)
    st["morph"] = min(1.0, st["morph"] + step / st["pace"])
    m = st["morph"] ** 2 * (3 - 2 * st["morph"])
    st["turn"] += step * (0.03 + 0.16 * h.level * s.drive)
    st["flow"] += step * (0.10 + 0.25 * h.level)
    scene = ((0, 1, 2) if s.drops < 2 else (1, 2, 0))[s.scene % 3]
    raging = s.storm > 0.6
    ease("two", float(raging and scene == 1 or f.pad["two metals"].held), 0.4)
    ease("hollow", float(raging and scene == 2), 0.4)
    # how much of the frame may show metal: a bead's surroundings, then everything
    ease("full", 1.0 if s.storm > 0.8 and s.drops else 0.0, 0.6)

    # --- the metal, sagging while it's hot ------------------------------------
    liquid = 4 * m * (1 - m)
    p = st["xyz"].copy()
    p[:, 1] += k["melt"] * (0.10 + 0.55 * g.lane) * liquid + 0.05 * h.level * np.sin(9 * g.x + 7 * g.z + 6.283 * st["flow"])
    q = turned(p, st["turn"] * 1.571)
    new = shape(st, st["now"], q)
    ghosts = st["two"] <= 0.01 and st["age"] < 5
    old = shape(st, st["old"], q) if m < 1 or ghosts else new  # only while it can be seen
    fat = k["metal"] * (0.09 * h.level * s.drive + 0.05 * st["punch"]) - 0.02
    d = old + (new - old) * m - fat
    hot = min(1.0, 0.75 * st["heat"] + 0.55 * h.level * h.pitch + 0.25 * liquid)
    body = edge(d, 0.05)
    rim = np.clip(1.4 - np.abs(d + 0.035) / 0.045, 0, 1)

    # --- beads: they walk the frame, and show the mould around them --------------
    beads = st["beads"]
    calm = 1 - s.drive
    beads.move(step * np.array([0.22, 0.16, 0.12, 0.19]) * (0.6 + 0.9 * h.level))
    count = 4 if s.drops or s.opened > 96 else 1 + s.opened // 32
    away = np.full(len(rgb), 9.0, np.float32)
    r = 0.26 + 0.16 * h.level + 0.08 * calm * (s.opened > 32)
    blob = np.zeros(len(rgb), np.float32)
    for spot in beads.at[:count] if st["full"] < 0.99 else ():
        gap = ball(st["xyz"] - spot.astype(np.float32), 0)
        blob += np.square(r / (gap + 0.03))  # metaballs: near ones reach out and join
        np.minimum(away, gap, out=away)
    reach = 0.65 + 0.12 * min(4, s.opened / 32) + 0.3 * h.level + 1.1 * h.held * alive
    near = np.clip((reach - away) / 0.12, 0, 1)
    show = np.maximum(near * (0.45 + 0.55 * max(s.drive, h.held)), st["full"])
    bead = np.clip((blob - 0.8) * 3, 0, 1) * (1 - st["full"])

    # --- paint ----------------------------------------------------------------
    whole = 1 - 0.8 * st["hollow"]
    metal = c["patina"] * (1 - hot) + c["sulphur"] * hot
    glow = alive * (0.30 + 0.45 * h.level + 0.35 * st["heat"])
    a = body * show * (whole * glow)
    seam = rim * show * alive * (0.35 + 0.65 * max(hot, h.level, 0.8 * st["hollow"]))
    if st["two"] > 0.01:  # the second metal is the casting before, still standing. Overlap goes dark.
        other = edge(shape(st, st["old"], turned(st["xyz"], -st["turn"] * 1.571, 0.5)) - fat, 0.05)
        both = body * other * st["two"]
        a = a * (1 - both)
        seam = seam * (1 - both)
        rgb += c["alloy"] * (other * (1 - body) * st["two"] * show * alive * (0.35 + 0.65 * h.level))[:, None]
    elif ghosts:  # the empty mould the metal just left
        ghost = np.clip(1 - np.abs(old) / 0.11, 0, 1) * np.exp(-st["age"] / 1.3) * (1 - body)
        rgb += c["mould"] * (ghost * show * alive * 0.9)[:, None]
    if st["hollow"] > 0.01:  # drops of metal running off the casting, down the posts
        st["drip"] += step * (0.25 + 0.5 * h.level)
        fall = (g.up + st["drip"] * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
        tail = np.clip(1 - fall / 0.22, 0, 1) * g.post * (1 - body)
        rgb += c["alloy"] * (tail * st["hollow"] * alive * 0.8)[:, None]
    rgb *= s.light
    lit = s.hero_light
    rgb += metal * (a * lit)[:, None]
    rgb += (c["sulphur"] * (0.4 + 0.6 * hot) + c["patina"] * 0.6 * (1 - hot)) * (seam * lit)[:, None]
    rgb += (c["patina"] * (1 - h.level) + c["sulphur"] * h.level) * (bead * alive * (0.5 + 0.5 * h.level) * lit)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
