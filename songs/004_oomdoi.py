"""A lump of wet clay on a potter's wheel that was never centred. Say the title: OOM is a thumb, DOI is the spring back.

The clay is a skin of 96 heavy, springy columns going round the cube. Each OOM of the bass digs a
thumb into the near side: the clay under it squashes flat, bulges up on both sides and glistens, and the
wheel smears that wet mark away round the frame. Each DOI in the middle of the mix pinches a tall peak on the
far side, which wobbles, droops and sags back. Nothing here is level, and nothing stops dead.

Intro: just the wet rim of a low slab, tilting as it turns. Drop: a solid lump is slapped onto one side of
the wheel and five gobs fly off along the frame, slowing as they go. The lump rides round off-centre,
squashed by each OOM and lit only where the frame cuts it, with darkness everywhere else. Every eight beats
the potter's cutting wire slices through and half the lump is gone, its cut face wet, until it oozes back.
The potter tries a shape every eight bars: a lump, a wall pulled up beat by beat until it collapses, a leaning
stack of coils, a two-lobed jug. In the breakdown the wheel coasts, the clay goes dark but for its rim and
one hard thumb mark, and beads of slip run down the posts. On the second drop a green glazed block slams
down from the top, and where it bites into the clay both turn to pale fire. Eight bars later a second,
smaller block is on the wheel too, circling low on the bare side.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, ball, box, inside, skin as shell, turned

API = 1
SONG = {"title": "Christoph El Truento - LWMP18 - 10 - oomdoi", "artist": "", "bpm": 161.97, "seconds": 142}
SWATCHES = {"clay": "#c4431a", "slip": "#ffd9b0", "shade": "#4a1420", "glaze": "#18c9a0"}
KNOBS = {"wonk": Knob(1.0, 0, 2), "wheel": Knob(1.0, 0, 2.5)}
PADS = {"slap": Pad("fire", "slip"), "glaze": Pad("hold", "glaze")}
N = 96  # columns of clay round the wheel
RING = np.arange(N) / N


def bump(at, wide):
    gap = np.abs((RING - at + 0.5) % 1.0 - 0.5)
    return np.exp(-np.square(gap / wide))


def away(xyz, *at):
    return xyz - np.array(at, np.float32)


def setup(cube):
    at = Place(cube)
    for name in ("x", "z", "up", "around", "lane", "post"):
        setattr(at, name, np.asarray(getattr(at, name), np.float32))
    return {
        "oom": Hero("bass"), "doi": Hero("stab", 320, 950), "score": Score(), "at": at,
        "high": np.full(N, 0.1), "speed": np.zeros(N), "wet": np.zeros(N), "pinch": np.zeros(N),
        "spin": 0.0, "thumb": 0.0, "peak": 0.0, "splat": 9.0, "drip": 0.0, "glaze": 0.0, "where": 0.375,
        "flat": np.where(at.post, 0.0, 1.0), "xyz": cube.xyz.astype(np.float32),
        "gobs": Walkers(cube, 5), "fling": 0.0, "squash": 0.0, "give": 0.0, "pace": 0.6 + 0.8 * at.lane,
    }


def render(f, rgb):
    st, g, c, k = f.state, f.state["at"], {n: np.asarray(v, np.float32) for n, v in f.colour.items()}, f.knob
    oom, doi = st["oom"], st["doi"]
    s = st["score"].follow(f, oom)
    dt, beats = f.dt, f.dt / s.span
    doi.hear(f.audio, s.ear, dt, s.span)
    if f.discontinuity:
        for name in ("wet", "pinch", "speed"):
            st[name][:] = 0
        st["splat"] = 9.0
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm, second = s.storm, s.drops >= 2
    scene = (s.scene + 2 * second) % 4 if s.drops else 0
    calm = float(np.clip(s.calm / 8, 0, 1)) if s.drops else 0.0
    st["glaze"] += (max(f.pad["glaze"].held, float(second)) - st["glaze"]) * (1 - np.exp(-beats / 0.5))

    # The wheel lurches: quick over the light side, slow heaving the heavy side round
    lurch = 1 + 0.55 * np.sin(TAU * st["spin"])
    st["spin"] += way * beats * k["wheel"] * lurch * (0.045 + 0.05 * storm + 0.03 * storm * (scene == 3)) * (1 - 0.6 * calm)
    turn = st["spin"] % 1.0
    high, speed, wet, pinch = st["high"], st["speed"], st["wet"], st["pinch"]

    # --- the shape the potter is after ----------------------------------------------
    fat = np.cos(TAU * RING)  # one side is always heavier
    wonk = 0.13 * k["wonk"]
    act = min(3, s.opened // 16)
    rest = 0.13 + 0.05 * act + wonk * (0.5 + 0.15 * act) * fat
    if storm > 0.02:
        if scene == 1:  # pulled up a bit each beat, and on the last two it gives way
            step = s.ear.beats % 16
            want = 0.30 + 0.048 * step if step < 13 else 0.22
            goal = want + wonk * (0.6 + 0.07 * step) * fat
        elif scene == 2:
            goal = 0.78 + 1.2 * wonk * fat
        elif scene == 3:
            goal = 0.48 + 2.4 * wonk * np.cos(2 * TAU * RING) + 0.4 * wonk * fat
        else:
            goal = 0.46 + 1.7 * wonk * fat
        rest = rest + (goal - rest) * storm

    # --- hands on the clay ------------------------------------------------------------
    if oom.note and alive > 0.1:
        st["thumb"] = 1.0
        st["where"] = (st["where"] + 0.25 * (s.ear.beats % 8 < 2) + 0.03) % 1.0  # the potter shuffles round
        spot = st["where"] - turn
        push = 0.55 + 0.45 * storm
        speed += push * (1.0 * bump(spot + 0.15, 0.06) + 1.0 * bump(spot - 0.15, 0.06) - 1.1 * bump(spot, 0.075))
        wet[:] = np.maximum(wet, bump(spot, 0.085))
        st["give"] += 1.1
        st["fling"] = max(st["fling"], 0.35)
    if doi.note and alive > 0.1:
        spot = st["where"] + 0.5 - turn
        speed += (0.8 + 0.7 * storm) * bump(spot, 0.055 + 0.03 * storm)
        pinch[:] = np.maximum(pinch, bump(spot, 0.05))
    if s.drop or f.pad["slap"].pressed:
        st["splat"] = 0.0
        st["squash"], st["give"], st["fling"] = 0.35, 1.5, 1.5
        high[:] = 0.05
        speed[:] = 0.9 + 0.8 * np.cos(TAU * 6 * RING) + 0.5 * fat  # the crown
        wet[:] = 0.5 * (0.5 + 0.5 * np.cos(TAU * 6 * RING)) ** 2  # only its points are wet
    st["splat"] += beats
    st["thumb"] *= np.exp(-beats / 0.8)

    # Springy when worked, slack in the breakdown. Neighbours drag each other along.
    if beats > 0:
        stiff, damp = (2.6 if st["splat"] > 2 else 1.6), 0.75 + 0.6 * calm
        lap = np.roll(high, 1) + np.roll(high, -1) - 2 * high
        speed += beats * (stiff * (rest - high) - damp * speed + 9.0 * lap)
        high += beats * speed
        st["give"] += beats * (-7.0 * st["squash"] - 1.3 * st["give"])  # the lump is a slow spring too
        st["squash"] = float(np.clip(st["squash"] + beats * st["give"], -0.35, 0.8))
        st["fling"] *= np.exp(-beats / 1.3)
        np.clip(high, 0.02, 1.25, out=high)
        mix = min(0.24, 1.0 * beats)
        for skin, life in ((wet, 1.9 - 0.5 * calm), (pinch, 1.5)):  # smears wider as it dries
            skin += mix * (np.roll(skin, 1) + np.roll(skin, -1) - 2 * skin)
            skin *= np.exp(-beats / life)

    # --- clay on the frame --------------------------------------------------------------
    tilt = 0.10 * k["wonk"] * (0.5 + 0.5 * storm + 0.6 * calm)
    lean = tilt * (g.x * np.cos(TAU * turn * 2) + g.z * np.sin(TAU * turn * 2))  # the wheel head isn't flat
    angle = (g.around - turn - 0.10 * g.up * storm) % 1.0  # tall clay twists
    cell = angle * N
    low = cell.astype(int) % N
    after = (low + 1) % N
    part = (cell % 1.0).astype(np.float32)

    def on(skin):
        paint = skin.astype(np.float32)
        return paint[low] * (1 - part) + paint[after] * part

    top = on(high) + lean
    depth = top - g.up
    body = np.clip(depth * 11, 0, 1)
    if storm < 0.97:
        groove = np.clip(1.5 * np.sin(TAU * (3 * g.up + g.around - 3 * st["spin"])) - 0.1, 0, 1)  # finger marks, spiralling
        heavy = 0.55 + 0.45 * np.cos(TAU * angle)
        amount = (0.10 + 0.05 * act) * (1 - storm) * (1 - 0.55 * calm) * (0.8 + 0.35 * s.ear.rumble)
        lit = body * np.exp(-np.maximum(depth, 0) / 0.6) * amount * groove * np.clip(1.7 * heavy - 0.45, 0, 1)
        deep = np.clip(depth * 1.8, 0, 1)[:, None]
        rgb += (c["clay"] * (1 - 0.65 * deep) + c["shade"] * (0.8 * deep)) * lit[:, None] * 1.5
        rim = np.exp(-np.square(depth / (0.030 + 0.012 * storm)))
        rgb += (0.7 * c["clay"] + 0.3 * c["slip"]) * (rim * 0.45 * (1 - storm))[:, None]

    # --- the solid lump, lit only where the frame cuts it --------------------------------
    xyz, glaze, splat = st["xyz"], st["glaze"], st["splat"]
    slam = float(np.exp(-max(splat - 1.0, 0) / 0.6))  # full for one beat, then the clay settles
    if storm > 0.02:
        swing, press = TAU * st["spin"], st["squash"]
        out = np.array([np.cos(swing), 0.0, np.sin(swing)])
        flat = np.array([1 - 0.35 * press, 1 + 0.9 * press, 1 - 0.35 * press], np.float32)  # squashed is wider
        if scene == 1:  # one wall, a bit taller each beat, that gives way on the last three
            step = s.ear.beats % 16
            tall = 0.7 + 0.15 * step if step < 13 else 0.5
            lump = turned(xyz, -swing, at=out * 1.3 + [0, -1.4, 0])
            solid = box(lump * flat, 0.65, tall, 1.6)
        elif scene == 2:  # three fat coils, each slid further off the one below
            solid = np.full(len(xyz), 9.0, np.float32)
            for i in range(3):
                way_out = np.array([np.cos(swing + 1.1 * i), 0, np.sin(swing + 1.1 * i)])
                q = away(xyz, 0.75 * way_out[0], -1.15 + 0.85 * i * (1 - 0.3 * press), 0.75 * way_out[2])
                solid = np.minimum(solid, np.maximum(np.abs(q[:, 1]) - 0.24, np.hypot(q[:, 0], q[:, 2]) - 1.4))
        elif scene == 3:  # two lobes that never agree, one low and one high
            a = ball(away(xyz, 1.5 * out[0], -0.9, 1.5 * out[2]) * flat, 1.2)
            solid = np.minimum(a, ball(away(xyz, -1.5 * out[0], 0.9, -1.5 * out[2]) / flat, 1.0))
        else:
            solid = ball(away(xyz, 1.3 * out[0], -0.75, 1.3 * out[2]) * flat, 1.65)

        solid = solid - (0.12 if glaze > 0.5 else 0.32) * slam  # it lands fat, then draws in

        # The cutting wire: through in a beat, the gap holds, then the clay oozes back
        cut = s.since % 8 if s.since > 8 else 7.99
        edge = 1.9 * (1 - min(cut, 1.0)) if cut < 5 else 1.9 * (cut - 5) / 3
        tip_over = 0.7 + 1.9 * (int(s.since // 8) % 5)
        blade = np.array([np.cos(tip_over) * 0.8, 0.6, np.sin(tip_over) * 0.8], np.float32)
        side = away(xyz, 0.9 * out[0], -0.6 + 0.5 * (scene > 1), 0.9 * out[2]) @ blade - edge
        clay = np.maximum(solid, side)
        marks = np.sin(TAU * (3.5 * g.up + g.around - 3 * st["spin"])) > -0.25  # hard finger marks
        flesh = inside(clay) * (0.10 + 0.9 * np.maximum(marks, slam)) * (0.8 + 0.3 * s.ear.rumble)
        crust = shell(clay, 0.07)
        wire = shell(side, 0.05) * (1.0 if cut < 1.3 else 0.9 * (solid < 0) * (cut < 5))
        paint = np.zeros((len(xyz), 3), np.float32)  # how much clay, slip and glaze on each light
        paint[:, 0] = flesh + 0.75 * crust
        paint[:, 1] = 0.35 * crust + wire + 0.8 * slam * inside(clay)  # soaking wet as it lands

        # The fired block hangs overhead, turning the other way. Both glow where they bite
        if glaze > 0.01:
            hung = turned(xyz, 0.7 * swing, 0.35, at=out * 1.2 + [0, 1.35 - 0.5 * press, 0])
            fired = box(hung, 0.95, 0.65, 0.95) - 0.35 * slam
            if second and s.since > 32:  # a second piece on the wheel, low on the bare side
                small = turned(xyz, -1.3 * swing, 0.5, at=out * -1.3 + [0, -0.7 + 0.4 * press, 0])
                fired = np.minimum(fired, box(small, 0.6, 0.6, 0.6))
            pour = np.sin(TAU * (5 * g.around + 0.7 * g.up + st["spin"])) > -0.1
            block = inside(fired)
            both = inside(np.maximum(fired, clay)) * glaze
            paint[:, :2] *= (1 - block * glaze)[:, None]
            paint[:, 1] += 1.0 * both
            paint[:, 2] = (block * (0.06 + 0.7 * np.maximum(pour, slam)) + shell(fired, 0.06)) * glaze + 0.4 * both

        # Gobs of clay thrown off the wheel. Each OOM shoves them on, then they stick
        st["gobs"].move(beats * abs(way) * (0.03 + 0.75 * st["fling"]))
        spots = st["gobs"].light(0.18 + 0.24 * min(1.0, st["fling"])).max(axis=1)
        spots = np.minimum(2.5 * spots, 1)
        paint[:, 0] += 0.6 * spots
        paint[:, 1] += 0.55 * spots
        rgb += (paint @ np.stack((c["clay"], c["slip"], c["glaze"]))) * np.float32(storm)
    if glaze > 0.01:  # between drops only its wet lip is left
        lip = np.exp(-np.square((g.up - 0.97) / 0.03)) * (np.sin(TAU * (4 * g.around + st["spin"])) > 0.2)
        rgb += c["glaze"] * (lip * 0.3 * glaze * (1 - storm))[:, None]

    # Slip runs down the posts while the wheel coasts
    if calm > 0.01:
        st["drip"] += beats * 0.07 * way
        fall = (st["drip"] * st["pace"] + g.lane + g.up) % 1.0
        drop = ((fall < 0.07) + 0.35 * ((fall > 0.11) & (fall < 0.14))) * g.post  # a bead and its tail
        drop = drop * (g.up > top) * (g.lane < 0.6)
        rgb += (c["slip"] * 0.6 + c["clay"] * 0.2) * (drop * calm * 0.9)[:, None]

    rgb *= (alive * s.light) * (1 - 0.25 * st["thumb"])

    # --- OOM and DOI, always on top -----------------------------------------------------
    grip = on(wet)
    thumb = np.clip(grip * 5 - 1.6, 0, 1) * np.clip(grip * 1.5, 0, 1)  # hard sides
    under = np.clip(depth * 8 + 0.9, 0, 1)
    fresh = 0.45 + 0.75 * st["thumb"]
    bright = alive * s.hero_light
    peak = np.clip(on(pinch) * 1.3, 0, 1) ** 2
    tip = peak * np.exp(-np.square(np.minimum(depth, 0) / 0.05)) * np.exp(-np.maximum(depth, 0) / 0.30)
    thumb *= (0.6 + 0.4 * storm) * np.where(depth > 0.45 + 0.8 * storm, 0.25, 1)  # just a print while it's quiet
    tone = c["slip"] * (1 - glaze) + (0.35 * c["slip"] + 0.8 * c["glaze"]) * glaze
    hands = np.stack((thumb * under * bright, tip * bright), 1).astype(np.float32)
    rgb += hands @ np.stack((c["slip"] * fresh * 0.85 + c["clay"] * (0.5 - 0.2 * st["thumb"]), tone)).astype(np.float32)
    f.light("slap", c["slip"], 0.2 + 0.8 * st["thumb"])
    f.light("glaze", c["glaze"], 0.2 + 0.8 * glaze)
