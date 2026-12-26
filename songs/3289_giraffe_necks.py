"""Two bull giraffes settle it with their necks. They stand on the floor as two patched columns, one burnt
toffee crazed with cream and one cream crazed with toffee, dead polite, looking the other way. The siren stabs draw a neck back like a bow, its
tip shaking on the top rail. When the beat is on they swing: on each beat one whole neck whips over the top
and slams down the other's post, thock, the other buckles to the floor rail, comes up under and swings back.
Each blow drags a great arc of tan dust that breaks up grain by grain. Every eight bars the fight changes:
blow for blow, then both at once so the heads crack together overhead, then one
pounding the other flat, blow after blow. From the
second drop another pair fights down the sides of the cube as well. In the quiet they sway, blink, and go back
to eating the tree along the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ruffneck (FULL Flex)", "artist": "Skrillex", "bpm": 140, "seconds": 226}
SWATCHES = {"toffee": "#c23c00", "cream": "#ffe6b4", "dust": "#a8521a", "leaf": "#3f9a1c", "siren": "#ff2a12"}
REACH = 1.5  # radians from standing up to lying along the floor


def ramp(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def setup(cube):
    at = Place(cube)
    H = 1.3
    x, y, z = (np.asarray(v, np.float32) * H for v in (at.x, at.y, at.z))
    foot = 0.92 * H
    side = (z > 0.72 * H).astype(np.float32)
    necks = []
    # 0 left and 1 right, fighting across the front. 2 and 3 fight down the sides, from the front posts back.
    for dx, weight in ((x + foot, side), (foot - x, side),
                       (foot - z, (np.abs(x) > 0.72 * H) * 0.8), (z + foot, (np.abs(x) > 0.72 * H) * 0.5)):
        dy = y + foot
        r = np.hypot(dx, dy)
        near = np.flatnonzero(weight > 0)  # only the lights this neck can reach
        necks.append((near, np.arctan2(dx, dy)[near].astype(np.float32), r[near].astype(np.float32),
                      weight[near].astype(np.float32)))
    seeds = cube.xyz[cube.rng.choice(cube.n, 170, replace=False)]
    gap = np.sort(np.linalg.norm(cube.xyz[:, None] - seeds[None], axis=2), axis=1)[:, :2]
    seam = np.clip(1.6 - (gap[:, 1] - gap[:, 0]) / 0.028, 0, 1).astype(np.float32)
    return {"hero": Hero("stab", 480, 1500), "score": Score(), "at": at, "necks": necks, "seam": seam,
            "x": x, "y": y, "z": z, "dust": np.zeros(cube.n, np.float32), "gone": [9.0, 9.0], "turn": 0,
            "bow": 0.0, "shock": [], "sway": 0.0, "half": 9.0, "coat": None, "thump": 0.0,
            "leaves": ((at.up > 0.9) & (np.sin(at.x * 9 + 2 * at.z) + np.sin(at.z * 11 - at.x * 4) > 0.1))}


def swing(u):
    """Over in under half a beat, a moment on the floor, then back up."""
    return REACH * ramp(u / 0.42) * (1 - ramp((u - 0.62) / 0.7))


def buckle(u):
    return 1.4 * ramp(u / 0.16) * (1 - ramp((u - 0.22) / 0.45))


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["dust"][:] = 0
        st["shock"].clear()
        st["gone"], st["half"] = [9.0, 9.0], 9.0
    if st["coat"] is None:
        m = st["seam"][:, None]
        st["coat"] = ((c["toffee"] * (1 - m) + c["cream"] * m).astype(np.float32),
                      (c["cream"] * (1 - m) + c["toffee"] * 0.8 * m).astype(np.float32))
    alive = min(1.0, 3 * f.energy)
    fight = s.drive > 0.45
    fresh = float(np.exp(-max(0.0, s.since - 16) / 40)) if s.since < 900 else 0.0
    hold = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0  # they tense before a drop
    mode = s.scene % 3 if s.drops else 0

    # --- who swings ---------------------------------------------------------------
    st["gone"] = [u + beats for u in st["gone"]]
    st["half"] += beats
    blow = ear.beat and fight
    if blow:
        st["half"] = 0.0
        st["thump"] = 1.0
    if blow:
        if mode != 2 or ear.beats % 8 == 0:
            st["turn"] ^= 1
        st["gone"][st["turn"]] = 0.0
        if mode == 1:
            st["gone"] = [0.0, 0.0]
        st["shock"] = st["shock"][-2:] + [[-0.36, st["turn"], mode == 1]]
    st["thump"] *= np.exp(-beats / 0.5)
    st["bow"] += ((h.level if h.on else 0.0) - st["bow"]) * (1 - np.exp(-f.dt / (0.03 if h.on else 0.12)))
    st["sway"] += beats
    st["dust"] *= np.exp(-beats / (0.24 + 0.08 * fresh))

    # --- the necks -----------------------------------------------------------------
    wide = (0.25 + 0.06 * fresh) * (0.45 + 0.55 * hold)
    pairs = 4 if fight and s.drops >= 2 else 2
    bodies = [np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)]
    head = np.zeros(g.n, np.float32)
    shake = np.sin(2 * np.pi * 7 * f.t)
    for i in range(pairs):
        near, phi, r, weight = st["necks"][i]
        me = i % 2
        far = r / 2.7
        lag = 0.16 * far  # the tip comes last, like a whip
        mine, other = st["gone"][me] - lag, st["gone"][1 - me] - 0.34 - lag
        if mode == 1:
            bend = 0.44 * swing(mine)  # they meet over the middle
        else:
            bend = np.maximum(swing(mine), buckle(other))
        if not fight:
            bend = bend + 0.07 * np.sin(st["sway"] * np.pi / 8 + 2.2 * me) * far + 0.05
        if me != st["turn"] or not fight:  # the one waiting its turn is drawn back by the siren
            bend = bend + st["bow"] * (0.52 + 0.07 * shake) * far * far
        off = np.minimum(np.abs(phi - bend), 1.2) * r
        reach = 2.15 + 1.4 * np.clip(2.2 * bend, 0, 1)  # standing, the head stops short of the roof
        lit = np.clip((wide - off) / 0.05 + 0.5, 0, 1) * np.clip((reach - r) / 0.05, 0, 1) * weight
        bodies[me][near] = np.maximum(bodies[me][near], lit)
        head[near] = np.maximum(head[near], lit * (r > reach - 0.4))
        if fight:
            if st["gone"][me] < 0.6:
                st["dust"][near] = np.maximum(st["dust"][near], lit)

    # --- the world: dust in the air, hanging as grains ---------------------------------
    grains = np.clip((st["dust"] * 1.1 - 0.25 - g.grain * 0.8) * 5, 0, 1)
    rgb += c["dust"] * (grains * (0.30 + 0.30 * st["dust"]) * (0.8 + 0.2 * fresh))[:, None]
    ground = np.clip((0.24 * st["thump"] - g.up) * 14, 0, 1) * (g.grain < 0.5)
    rgb += c["dust"] * (ground * (0.12 + 0.42 * st["thump"]) * s.drive * hold)[:, None]
    # The tree they were eating
    calm = 1 - s.drive
    if calm > 0.05:
        nibble = 0.5 + 0.5 * np.sin(st["sway"] * np.pi / 2 + 14 * g.lane)
        rgb += c["leaf"] * (st["leaves"] * calm * (0.35 + 0.4 * nibble))[:, None]

    # --- thock: the crack runs out from where the head landed -------------------------------
    for one in st["shock"]:
        one[0] += beats
        if 0 < one[0] < 1.1:
            px = 0.0 if one[2] else 1.2 if one[1] == 0 else -1.2
            py = 1.2 if one[2] else 0.1
            d = np.sqrt(np.square(st["x"] - px) + np.square(st["y"] - py) + np.square(st["z"] - 1.2))
            ring = np.clip(1.4 - np.abs(d - 3.0 * one[0]) / 0.13, 0, 1)
            rgb += c["cream"] * (ring * (1 - one[0] / 1.1) * (0.4 + 0.5 * ear.crack))[:, None]
    st["shock"] = [one for one in st["shock"] if one[0] < 1.1]

    # --- the giraffes themselves, last -----------------------------------------------------
    blink = 0.15 if (not fight and st["sway"] % 8 < 0.35) else 1.0
    rgb *= (1 - 0.85 * np.maximum(*bodies))[:, None]
    rgb *= s.light * alive
    show = alive * max(s.hero_light, 0.0) * (0.72 + 0.35 * fresh) * (0.6 + 0.4 * hold)
    for coat, body in zip(st["coat"], bodies):
        rgb += coat * (body * show)[:, None]
    rgb += c["cream"] * (head * show * (0.25 + 0.5 * st["thump"]) * blink)[:, None]
    rgb += c["siren"] * (head * st["bow"] * alive * s.hero_light * 1.1)[:, None]
