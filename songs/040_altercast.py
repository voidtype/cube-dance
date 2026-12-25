"""AlterCast: cast again. One pool of living metal that can't settle on what it is.

It knows four shapes: a cube (eight brackets), a cross, a tilted ring, a spiral. Each one sets hard and
green for a moment, then the bass melts it: the metal sags, glows sulphur along its edge, and runs into
the next shape, leaving the empty violet mould behind. The bass is the hero: its notes choose when to melt,
its growl fattens the metal and heats it.

Every bass note strikes the casting at one corner, and a white-hot front runs from there through the metal.
Intro: darkness and one bead of metal hopping along the frame, a hop a note; the mould only shows where the
bead is near. More beads arrive as the beat builds. Breakdown: no shape at all, one great green bubble
of thin skin rolls about, a violet one joins it, and what's inside both is lit alloy pink.
Each drop is a pour: one beat of swollen, white-hot metal out of black, then the shapes are stamped one a
beat. The first drop starts from the cube. The second starts from the ring and pours green and pink at once,
dark where they overlap. The third starts from the spiral and splits the cube along a turning cut: green
metal on one side, a different shape in pink on the other. Later scenes are hollow castings: two opposite
posts stand as solid ingots, poured across into the other two at each melt, while pink drops run down those.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, skin, turned

API = 1
SONG = {"title": "AlterCast", "artist": "KOAN Sound", "bpm": 130, "seconds": 273}
SWATCHES = {"patina": "#00b884", "sulphur": "#e2ff2e", "mould": "#5a14ff", "alloy": "#ff2f6d"}
KNOBS = {"metal": Knob(1.0, 0.5, 1.6), "melt": Knob(1.0, 0.0, 2.0)}
PADS = {"recast": Pad("fire", "sulphur"), "two metals": Pad("hold", "alloy")}
CUBE, CROSS, RING, SPIRAL = range(4)
SWELL = (0.10, 0.24, 0.20, 0.08)  # metres each shape swells by as it's poured
ACTS = ((0, 1, 2), (1, 2, 0), (3, 1, 2))  # after each drop: 0 one metal, 1 two, 2 hollow, 3 split


def setup(cube):
    rng, at = cube.rng, Place(cube)
    for name in ("x", "y", "z", "up", "arm", "lane"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {"hero": Hero("bass", 45, 260), "bell": Hero("lead", 330, 1100), "score": Score(), "at": at, "far": at.gaps.T.astype(np.float32).copy(), "xyz": cube.xyz.astype(np.float32),
            "beads": Walkers(cube, 4), "rng": rng, "bead_gap": None,
            "now": (CUBE, 0.0, 0.0, 1), "old": (SPIRAL, 0.4, 0.0, 1), "morph": 1.0, "pace": 1.0,
            "heat": 0.0, "age": 9.0, "turn": 0.0, "drip": 0.0, "stamp": 0, "two": 0.0, "hollow": 0.0,
            "split": 0.0, "splash": 0.0, "hop": 0.0, "roll": 0.0, "ring": 0.0, "bubble": 0.0, "quiet": 0.0, "join": 0.0, "hits": [], "corner": 0,
            "full": 0.0, "flow": 0.0, "punch": 0.0, "was": 0.0, "pair": 0, "press": 0.0, "cast": 0.0}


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
    st["pair"] ^= 1
    st["now"] = (kind, rng.uniform(-0.35, 0.35), rng.integers(0, 4) * 1.571 + 0.35, int(rng.choice((-1, 1))))


def scene_now(s):
    return ACTS[(max(s.drops, 1) - 1) % 3][s.scene % 3]


def edge(d, soft):
    return np.clip(0.5 - d / soft, 0, 1)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(morph=1.0, heat=0.0, full=0.0, stamp=0, two=0.0, hollow=0.0, split=0.0, splash=0.0, bubble=0.0, cast=0.0, hits=[])
    alive = min(1.0, 3 * f.energy)
    # a chorus whose drums thin out for a bar is still a chorus, and so is not a breakdown
    phrase = getattr(f.track, "phrase", None)
    chorus = bool(phrase and phrase.kind == "chorus")
    storm = max(s.storm, 0.7) if chorus and s.drops else s.storm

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
        recast(st, 0.05, (CUBE, RING, SPIRAL)[(max(s.drops, 1) - 1) % 3])
        st.update(full=1.0, splash=1.0, bubble=0.0, hits=[])
    elif f.pad["recast"].pressed:  # the whole new casting shows for a moment, wherever we are
        recast(st, 0.25)
        st.update(splash=max(st["splash"], 0.6), cast=1.0)
    elif st["stamp"] > 0:
        if st["age"] > 0.6 and ear.beat or st["age"] > 1.12:
            st["stamp"] -= 1
            recast(st, 0.12)
            st["splash"] = 0.6 if scene_now(s) == 3 else 0.35
    elif alive > 0.2 and (h.note and st["age"] > (1.7 if storm > 0.6 else 3.7) or st["age"] > 8):
        recast(st, 0.9 if storm > 0.6 else 2.4)
    st["morph"] = min(1.0, st["morph"] + step / st["pace"])
    m = st["morph"] ** 2 * (3 - 2 * st["morph"])
    st["turn"] += step * (0.03 + 0.16 * h.level * s.drive)
    st["flow"] += step * (0.10 + 0.25 * h.level)
    st["splash"] *= np.exp(-step / 0.7)
    st["cast"] *= np.exp(-step / 1.2)
    ease("press", float(f.pad["two metals"].held), 0.08)
    ease("join", float(st["quiet"] > 16 or f.pad["two metals"].held), 0.4 if f.pad["two metals"].held else 2.0)
    st["quiet"] = st["quiet"] + step if ear.drive < 0.5 else 0.0
    scene = scene_now(s)
    raging = storm > 0.6
    ease("two", float(raging and scene == 1 or f.pad["two metals"].held), 0.4)
    ease("hollow", float(raging and scene == 2), 0.4)
    ease("split", float(raging and scene == 3 and not f.pad["two metals"].held), 0.15)
    ease("bubble", float(st["quiet"] > (3 if phrase else 10) and not chorus and s.drops > 0), 1.5)
    if s.drop or surge:  # no easing into a drop
        st.update(two=float(scene == 1), hollow=float(scene == 2), split=float(scene == 3))
    # how much of the frame may show metal: a bead's surroundings, then everything
    ease("full", 1.0 if storm > 0.6 and s.drops else 0.0, 0.6)

    # each bass note strikes the metal at the next corner along
    st["hop"] *= np.exp(-step / 0.25)
    for hit in st["hits"]:
        hit[0] += step
    st["hits"] = [hit for hit in st["hits"] if hit[0] < 1.6][-3:]
    if h.note and alive > 0.2 and (not st["hits"] or st["hits"][-1][0] > 0.4):
        st["corner"] = (st["corner"] + 3) % 8
        st["hits"].append([0.0, st["corner"]])
        st["hop"] = 1.0

    # --- the metal, sagging while it's hot ------------------------------------
    liquid = 4 * m * (1 - m)
    p = st["xyz"].copy()
    p[:, 1] += k["melt"] * (0.10 + 0.55 * g.lane) * liquid + 0.05 * h.level * np.sin(9 * g.x + 7 * g.z + 6.283 * st["flow"])
    q = turned(p, st["turn"] * 1.571)
    new = shape(st, st["now"], q)
    ghosts = st["two"] <= 0.01 and st["age"] < 5
    old = shape(st, st["old"], q) if m < 1 or ghosts else new  # only while it can be seen
    fat = k["metal"] * (0.09 * h.level * s.drive + 0.05 * st["punch"] + SWELL[st["now"][0]] * st["splash"] * (1 - 0.5 * st["split"])) - 0.02
    if s.togo < 16 and s.since > 20:  # the metal draws in before it's poured
        fat -= 0.009 * (16 - s.togo)
    d = old + (new - old) * m - fat
    hot = min(1.0, 0.75 * st["heat"] + 0.55 * h.level * h.pitch + 0.25 * liquid + st["splash"])
    body = edge(d, 0.05)
    rim = np.clip(1.4 - np.abs(d + 0.035) / 0.045, 0, 1)

    # --- beads: they walk the frame, and show the mould around them --------------
    beads = st["beads"]
    calm = 1 - s.drive
    beads.move(step * np.array([0.22, 0.16, 0.12, 0.19]) * (0.4 + 0.6 * h.level + 4.0 * st["hop"]))
    count = 4 if s.drops or s.opened > 96 else 1 + s.opened // 32
    away = np.full(len(rgb), 9.0, np.float32)
    r = 0.26 + 0.16 * h.level + 0.08 * calm * (s.opened > 32)
    blob = np.zeros(len(rgb), np.float32)
    for spot in beads.at[:count] if st["full"] < 0.99 else ():
        gap = ball(st["xyz"] - spot.astype(np.float32), 0)
        blob += np.square(r / (gap + 0.03))  # metaballs: near ones reach out and join
        np.minimum(away, gap, out=away)
    reach = 0.65 + 0.12 * min(4, s.opened / 32) + 0.3 * h.level + 0.8 * h.held * alive
    near = np.clip((reach - away) / 0.12, 0, 1)
    show = np.maximum(near * (0.45 + 0.55 * max(s.drive, h.held)), max(st["full"], min(1.0, 1.6 * st["cast"])))
    bead = np.clip((blob - 0.8) * 3, 0, 1) * (1 - st["full"])

    # the front of each strike, only where there's metal to carry it
    front = np.zeros(len(rgb), np.float32)
    for age, corner in st["hits"]:
        np.maximum(front, np.clip(1.6 - np.abs(st["far"][corner] - 1.15 * age) / 0.07, 0, 1) * min(1.0, 3.2 - 2 * age), out=front)

    # --- paint ----------------------------------------------------------------
    whole = 1 - 0.8 * st["hollow"]
    metal = c["patina"] * (1 - hot) + c["sulphur"] * hot
    glow = alive * min(1.0, 0.24 + 0.36 * h.level + 0.30 * st["heat"] + st["splash"])
    a = body * show * (whole * glow)
    seam = rim * show * alive * (0.35 + 0.65 * max(hot, h.level, 0.8 * st["hollow"]))
    strike = body * front * show * alive
    if st["split"] > 0.01:  # a turning cut: this casting on one side, the one before it on the other
        spin = 0.5 + 6.283 * st["flow"] * 0.35 + 0.25 * st["hop"]
        side = np.cos(spin) * g.x + np.sin(spin) * g.z + 0.35 * g.y
        here = np.clip(0.5 + side / 0.04, 0, 1)
        other = edge(shape(st, st["old"], turned(st["xyz"], -st["turn"] * 1.571, 0.5)) - fat, 0.05)
        keep = 1 - st["split"] * (1 - here)
        a, seam, strike = a * keep, seam * keep, strike * keep
        rgb += c["alloy"] * (other * (1 - here) * st["split"] * show * alive * np.minimum(1, 0.65 + 0.3 * h.level + 0.5 * st["splash"] + 0.6 * front))[:, None]
        rgb += c["sulphur"] * (np.clip(1.5 - np.abs(side) / 0.05, 0, 1) * st["split"] * alive * 0.9)[:, None]
    elif st["two"] > 0.01:  # the second metal is the casting before, still standing. Overlap goes dark.
        other = edge(shape(st, st["old"], turned(st["xyz"], -st["turn"] * 1.571, 0.5)) - fat, 0.05)
        both = body * show * other * st["two"]
        a = a * (1 - both)
        seam = seam * (1 - both)
        strike = strike * (1 - both)
        rgb += c["alloy"] * (other * (1 - body * show) * st["two"] * np.maximum(show, st["press"]) * alive * min(1.0, 0.45 + 0.55 * max(h.level, st["press"]) + 0.6 * st["splash"]))[:, None]
    elif ghosts:  # the empty mould the metal just left
        ghost = np.clip(1 - np.abs(old) / 0.11, 0, 1) * np.exp(-st["age"] / 1.3) * (1 - body)
        rgb += c["mould"] * (ghost * show * alive * 0.9 * (1 - st["hollow"]))[:, None]
    if st["hollow"] > 0.01:  # drops of metal running off the casting, down the posts
        st["drip"] += step * (0.25 + 0.5 * h.level)
        fall = (g.up + st["drip"] * (0.6 + 0.8 * g.lane) + g.lane * 7) % 1.0
        # two opposite posts are solid; at each melt they empty into the other two
        mine = (g.x * g.z > 0) == bool(st["pair"])
        poured = np.clip((m * 1.04 - 0.02 - g.up) / 0.02 + 0.5, 0, 1)
        ingot = g.post * np.where(mine, poured, 1 - poured) * st["hollow"] * alive
        tail = np.clip(1 - fall / 0.22, 0, 1) * g.post * (1 - body) * (1 - ingot)
        a, seam = np.maximum(a * (1 - 0.6 * st["hollow"]), ingot * (0.55 + 0.45 * max(h.level, st["heat"]))), seam * (1 - 0.6 * st["hollow"])
        rgb += c["alloy"] * (tail * st["hollow"] * alive * 0.8)[:, None]
    lit = s.hero_light
    if st["bubble"] > 0.01:  # the breakdown: two bubbles, a clear note swells and lights one of them
        bell = st["bell"].hear(f.audio, ear, f.dt, s.span)
        st["ring"] = 1.0 if bell.note or f.pad["recast"].pressed else st["ring"] * np.exp(-step / 0.6)
        st["roll"] += step * (0.028 + 0.05 * st["ring"])
        w, up = 6.283 * st["roll"], 0.25 * np.sin(4.1 * st["roll"])
        way = np.array([np.cos(w), 0.0, np.sin(w)]) * 0.5
        one = ball(st["xyz"] - (way + [0, up, 0]).astype(np.float32), 1.70 + 0.14 * st["ring"])
        two = ball(st["xyz"] + (way * 0.8 + [0, up, 0]).astype(np.float32), 1.68 + 0.12 * bell.level)
        there = st["bubble"] * alive
        rgb *= 1 - st["bubble"]
        bead = bead * (1 - st["bubble"])
        a, seam, strike = a * (1 - st["bubble"]), seam * (1 - st["bubble"]), strike * (1 - st["bubble"])
        lens = np.maximum(edge(np.maximum(one, two), 0.04), edge(two + 0.06, 0.04) * st["press"])
        rgb += c["alloy"] * (lens * there * st["join"] * (0.22 + 0.55 * max(st["ring"], f.pad["two metals"].held)))[:, None]
        rgb += c["mould"] * (skin(two, 0.06) * there * st["join"] * 0.85)[:, None]
        rgb += (c["patina"] + (c["sulphur"] - c["patina"]) * st["ring"]) * (skin(one, 0.07) * there * (0.6 + 0.4 * st["ring"]))[:, None]
    if s.togo < 1 and s.since > 4:  # the beat before a drop is black
        lit = min(lit, s.light ** 2)
    rgb *= s.light
    rgb += metal * (a * lit)[:, None]
    rgb += (c["sulphur"] * (0.4 + 0.6 * hot) + c["patina"] * 0.6 * (1 - hot)) * (seam * lit)[:, None]
    rgb += (c["sulphur"] * 0.75 + 0.25) * (strike * lit)[:, None]
    rgb += (c["patina"] * (1 - h.level) + c["sulphur"] * h.level) * (bead * alive * (0.5 + 0.5 * h.level) * lit)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
