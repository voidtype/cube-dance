"""A grappling hook. A three-pronged steel claw swings at the foot of the nearest corner, is flung up
the post with a cobalt rope behind it, scrapes back along the top rail notch by notch, slides off and
is reeled in to be thrown again. In a breakdown it's only lowered down a far post on a slow line.
On the drop it bites: the rope snaps rigid and scarlet, and the whole far side of the cube is hauled
over towards us, a heave a beat, hinged along the floor, until it slams flat. The rope is always
exactly as long as what's left to pull. Later both far sides come over, and then the roof comes down.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "9085793_I_Want_You_Original_Mix", "artist": "", "bpm": 125, "seconds": 248}
SWATCHES = {"steel": "#d6e6f2", "cobalt": "#0a3cff", "scarlet": "#ff1408", "spark": "#ffb14a", "iron": "#28506e"}
KNOBS = {"claw": Knob(1.0, 0.3, 1.5), "rope": Knob(1.0, 0.2, 1.4)}
W = 2.6
QUARTER = np.pi / 2
HEAVES = np.array([0.0, 0.16, 0.31, 0.47, 0.64, 0.80, 1.0, QUARTER, QUARTER])  # how far over, beat by beat


def _path(cube, stops):
    """How far along a walk between corners every light is, in edges. Lights off it get 99."""
    u = np.full(cube.n, 99.0, np.float32)
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        idx, along = cube.route(a, b)
        u[idx] = np.minimum(u[idx], i + along)
    return u


def _spot(cube, stops, u):
    u = float(np.clip(u, 0, len(stops) - 1.001))
    i = int(u)
    a, b = cube.corner_xyz[stops[i]], cube.corner_xyz[stops[i + 1]]
    return a + (b - a) * (u - i)


def setup(cube):
    p = cube.xyz
    high = p[:, 1] + 1.3
    # The two far sides: distance out from the hinge, and the angle each light has about it
    sides = []
    for axis, stops in ((0, (5, 7, 3)), (2, (5, 7, 6))):
        out = p[:, axis] + 1.3
        sides.append((np.hypot(out, high).astype(np.float32), np.arctan2(np.maximum(out, 0), np.maximum(high, 0)).astype(np.float32),
                      _path(cube, stops), stops))
    throws = [(5, 7, 3), (5, 7, 6), (5, 1, 3), (5, 4, 6)]
    # An unrolled line through the foot of the near corner, for the swing
    left, right = _path(cube, (5, 1)), _path(cube, (5, 4))
    return {"hero": Hero("voice"), "score": Score(), "at": Place(cube), "sides": sides, "high": high,
            "throws": [(_path(cube, t), t) for t in throws], "left": left, "right": right,
            "posts": [_path(cube, t) for t in ((7, 5), (3, 1), (6, 4), (2, 0))],
            "lower": [(_path(cube, t), t) for t in ((6, 4), (3, 1), (7, 5))],
            "clock": 0.0, "flare": 0.0, "slam": 9.0, "slammed": 0, "began": 0.0, "hum": 0.0}


def _claw(xyz, at, flare):
    """A steel knuckle and three prongs standing off it. In a corner each prong has its own edge."""
    d = xyz - np.asarray(at, np.float32)
    d = np.sqrt((d * d).sum(axis=1))
    tip = 0.27 + 0.20 * flare
    return np.maximum(np.clip((0.11 - d) * 30, 0, 1), np.clip((0.075 - np.abs(d - tip)) * 30, 0, 1))


def _sheet(side, lean):
    """The far side of the cube, this far over (radians), and the dull iron that drags behind it."""
    reach, angle = side[0], side[1]
    off = reach * np.sin(np.clip(angle - lean, -QUARTER, QUARTER))
    face = np.clip((0.21 - np.abs(off)) * 25, 0, 1)
    wake = (angle < lean) * np.clip(1 - (lean - angle) / 0.30, 0, 1) * (reach > 0.3)
    return face, wake


def _left_to_pull(lean):
    t = np.tan(min(lean, 1.55))
    return 2 - t if t < 1 else 1 / t


def _heave(b):
    """Each beat: a hard pull in the first third, then it holds and slips back a hair."""
    i = int(b) % 8
    x = b % 1.0
    pull = 1 - (1 - min(1.0, x / 0.35)) ** 3
    if i == 6:  # past the balance point it falls by itself
        pull = x ** 2.4
    slip = 0.03 * max(0.0, x - 0.4) * (i < 6) * (i > 0)
    return HEAVES[i] + (HEAVES[i + 1] - HEAVES[i]) * pull - slip


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz, high = s.ear, f.cube.xyz, st["high"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(clock=0.0, slam=9.0, slammed=0, flare=0.0)
    # A clock in beats that leans on what's heard to stay on them
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    if s.drop:
        st["clock"], st["slammed"], st["slam"] = 0.0, 0, 9.0
    clock = max(0.0, st["clock"])
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.45)
    st["slam"] += beats
    st["hum"] += beats * 2
    flare = max(st["flare"], 0.6 * h.level)
    steel, claw_at, claw, rope, tone = c["steel"], None, None, None, c["cobalt"]
    hauling = s.drops > 0 and (s.since < 16 or s.storm > 0.45)
    resting = not hauling and s.calm > 5

    if hauling:
        scene = (0, 1, 2, 3)[s.scene % 4] if s.drops < 2 else (2, 3, 0, 1)[s.scene % 4]
        fast = 2.0 if scene == 1 else 1.0  # the second act pulls twice as hard
        turn = clock * fast
        pulls = [(int(turn // 8) % 2, turn % 8)] if scene != 2 else [(0, turn % 8), (1, (turn + 4) % 8)]
        world = np.zeros(g.n, np.float32)
        drag = np.zeros(g.n, np.float32)
        cable = np.zeros(g.n, np.float32)
        blue = np.zeros(g.n, np.float32)
        claw = np.zeros(g.n, np.float32)
        if scene == 3:  # four ropes and the roof
            lean = _heave(turn % 8) / QUARTER
            level = W * (1 - lean)
            world = np.clip((0.17 - np.abs(high - level)) * 25, 0, 1)
            drag = (high > level) * np.clip(1 - (high - level) / 0.6, 0, 1)
            for i, u in enumerate(st["posts"][:3]):
                cable = np.maximum(cable, (u < 9) * (high < level - 0.17) * (g.grain > 0.35))
            claw = np.maximum(claw, _claw(xyz, (1.3, level - 1.3, 1.3), flare))
            slam_now = int((turn + 1) // 8)
        else:
            slam_now = 0
            for which, b in pulls:
                side = st["sides"][which]
                lean = _heave(b)
                face, wake = _sheet(side, lean)
                left = _left_to_pull(lean)
                u = side[2]
                if b < 7:
                    world, drag = np.maximum(world, face), np.maximum(drag, wake)
                    cable = np.maximum(cable, (u < left) * 1.0)
                    claw = np.maximum(claw, _claw(xyz, _spot(f.cube, side[3], left), flare))
                else:  # flat on the floor. The rope goes slack and the hook is flung at the other side
                    other = st["sides"][1 - which] if scene != 2 else side
                    fly = min(1.0, (b - 7) * 1.5)
                    blue = np.maximum(blue, (other[2] < 2 * fly) * 1.0)
                    claw = np.maximum(claw, _claw(xyz, _spot(f.cube, other[3], 2 * fly), 0.2))
                slam_now += int((turn + (4 if which and scene == 2 else 0) + 1) // 8)
        if slam_now > st["slammed"]:
            st["slam"] = 0.0
        st["slammed"] = slam_now
        # The rigid rope sings: hard nodes along it, wider as the voice opens
        node = 0.5 + 0.5 * np.cos(9.42 * (g.x + g.y + g.z) + 3.1 * st["hum"])
        sing = 0.62 + 0.38 * (node < 0.25 + 0.75 * max(h.level, 0.5 * ear.thump))
        rgb += c["iron"] * (drag * 0.95)[:, None]
        rgb += (c["iron"] * 0.2 + steel * 0.8) * (world * (0.72 + 0.28 * ear.thump))[:, None]
        rgb += c["scarlet"] * (cable * sing * k["rope"] * 1.1)[:, None]
        rgb += c["cobalt"] * (blue * k["rope"])[:, None]
        if st["slam"] < 1.6:  # the slam: floor square, and dust that jumps up the posts
            age = st["slam"]
            floor = (high < 0.2) * np.exp(-age / 0.45)
            dust = (np.abs(high - 0.2 - 1.1 * age ** 0.6) < 0.10 * (1 - age / 1.6)) * (g.grain > 0.45)
            rgb += steel * (floor * 0.8)[:, None] + c["spark"] * (dust * (1 - age / 1.6) * 0.9)[:, None]
        rgb *= s.light
    elif resting:  # lowered on a slow line, down one post and then another
        b = clock % 16
        u, stops = st["lower"][int(clock // 16) % 3]
        pay = 0.92 * np.sin(np.pi * min(1.0, b / 15)) ** 0.8
        rope = (u < pay) * (0.35 + 0.65 * h.level)
        claw = _claw(xyz, _spot(f.cube, stops, pay), flare)
        rgb += c["cobalt"] * (rope * k["rope"] * alive)[:, None]
        # only the brink of the far side shows, as a dull line where it will be bitten
        rgb += c["iron"] * ((g.y > 0.9) * (g.x < -0.75) * (0.25 + 0.75 * h.held) * alive * 0.9)[:, None]
        rgb *= s.light
    else:  # the throws: eight beats each
        b = clock % 8
        u, stops = st["throws"][int(clock // 8) % 4]
        scrape = 0.0
        if b < 3:  # swinging, wider each time
            sway = (0.16 + 0.14 * b) * np.sin(np.pi * (b + 0.5))
            line = st["left"] if sway < 0 else st["right"]
            at = _spot(f.cube, (5, 1) if sway < 0 else (5, 4), abs(sway))
            rope = (line < abs(sway)) * 1.0
        else:
            if b < 3.7:
                pos = 1.85 * (1 - (1 - (b - 3) / 0.7) ** 2)
            elif b < 6.5:  # notch by notch, dragging sparks
                x = (b - 3.7) * 2
                step = int(x) + min(1.0, (x % 1.0) * 3)
                pos, scrape = 1.85 - 0.145 * step, 1.0 - 0.8 * min(1.0, (x % 1.0) * 1.5)
            else:
                pos = max(0.0, 1.0 - ((b - 6.5) / 1.1) ** 2)
            at = _spot(f.cube, stops, pos)
            rope = (u < pos) * 1.0
            if scrape > 0.05:
                sparks = (u > pos) * (u < pos + 0.32) * (g.grain > 0.80)
                rgb += c["spark"] * (sparks * scrape * alive * 1.2)[:, None]
                rgb += c["iron"] * ((u > pos) * (u < 1.85) * 0.9 * alive)[:, None]  # the scratch it leaves
        # A braided rope: long hard dashes that run with the line
        braid = 0.45 + 0.55 * (((u if b >= 3 else g.x) * 9 - 2 * clock) % 1.0 < 0.55)
        rgb += c["cobalt"] * (rope * braid * k["rope"] * alive)[:, None]
        foot = (g.gaps[:, 5] < 0.13) * ear.thump * s.drive
        rgb += c["cobalt"] * (foot * 0.9)[:, None]
        claw = _claw(xyz, at, flare)
        rgb *= s.light
    # The claw goes on last and cuts out whatever is behind it
    shown = np.clip(claw * k["claw"] * alive * s.hero_light, 0, 1)[:, None]
    rgb *= 1 - 0.9 * shown
    rgb += steel * shown * (0.75 + 0.5 * flare)
