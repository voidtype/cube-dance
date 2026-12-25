"""A hospital fever chart that turns into a hot pink dance.

The hero is the voice, and it's the pen on the chart: every syllable jerks a white-hot point further
along a square-wave path (floor, up a post, ceiling, down a post...), and the line it leaves cools from
pink to nothing. The posts are thermometers with a bulb in each bottom corner and cold blue tick marks.

Verses are the ward: one thermometer climbing a notch a beat, two patients trading temperatures, a cold
flannel (a hard blue sheet) being pressed down the frame, spilt beads of mercury wandering off.
A breakdown is the flannel alone, tilting slowly, with drips. On a drop the mercury shoots up all four
posts, breaks out of the top and runs along the ceiling. Then delirium: the bedroom itself (a box cut by
the frame) lurches round on each beat with blue double vision behind it, the thermometers dance, and the
pen sees double. On the second drop fever and flannel crash into each other halfway up instead,
spring apart and crash again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, box, inside, skin, slab, turned

API = 1
SONG = {"title": "My Delirium", "artist": "Ladyhawke", "bpm": 149.98, "seconds": 254}
SWATCHES = {"fever": "#ff1470", "burn": "#ff4a38", "flannel": "#2478ff", "ward": "#103c9c", "pen": "#ffe2ea"}
KNOBS = {"fever": Knob(1.0, 0.3, 1.4), "flannel": Knob(1.0, 0.2, 1.4), "lurch": Knob(1.0, 0.2, 2.0)}
PADS = {"spill": Pad("fire", "fever"), "flannel": Pad("hold", "flannel")}
CHART = (0, 4, 6, 7, 5, 1, 3, 2, 0)  # floor, up, ceiling, down, and again on the far side


def setup(cube):
    g = Place(cube)
    y = cube.xyz01[:, 1]
    legs = [cube.route(a, b) for a, b in zip(CHART[:-1], CHART[1:])]
    side = np.abs(cube.xyz[:, [0, 2]])
    column = side.min(axis=1) > 1.12                      # a post and the ends of its corners
    ends = np.array([0, 4, 5, 1])                         # bottom corners, going round
    flat = np.linalg.norm(cube.xyz[:, None, [0, 2]] - cube.corner_xyz[ends][None][:, :, [0, 2]], axis=2)
    which = flat.argmin(axis=1)
    floor_gap = np.linalg.norm(cube.xyz - cube.corner_xyz[ends][which], axis=1)
    ceiling = (y > 0.93) & ~column
    # How far mercury has run from a bulb: up the post is 0-1, then along the ceiling to the middle
    run = np.where(column, y, np.where(ceiling, 1 + flat.min(axis=1) / 2.6, 9.0))
    return {
        "hero": Hero("voice", 380, 1100), "score": Score(), "at": g, "y": y, "column": column, "which": which,
        "bulb": np.clip((0.34 - floor_gap) * 20, 0, 1), "rail": np.where(column, 9.0, flat.min(axis=1) / 1.3), "tick": column & (y * 8 % 1.0 < 0.20) & (y > 0.12), "run": run,
        "pix": np.concatenate([i for i, _ in legs]), "along": np.concatenate([p + n for n, (_, p) in enumerate(legs)]).astype(np.float32),
        "odd": np.concatenate([np.full(len(i), n % 2 == 1) for n, (i, _) in enumerate(legs)]),
        "ink": np.zeros(sum(len(i) for i, _ in legs), np.float32), "pen": 0.5, "goal": 0.5,
        "level": np.full(4, 0.15), "beads": Walkers(cube, 5), "turn": 0.0, "ghost": 0.0, "to": 0.0,
        "clock": 0.0, "big": 0.0, "pulse": 0.0, "spill": 9.0, "count": 0, "cloth": 0.9,
    }


def on_chart(st, part):
    """Light along the chart, put onto the cube. Neighbouring legs share a corner, so keep the brighter."""
    lit, pix, odd = np.zeros(len(st["y"]), np.float32), st["pix"], st["odd"]
    lit[pix[~odd]] = part[~odd]
    lit[pix[odd]] = np.maximum(lit[pix[odd]], part[odd])
    return lit


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, y = st["hero"], st["y"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = dt / s.span
    if f.discontinuity:
        st["ink"][:] = 0
        st.update(spill=9.0, big=0.0, cloth=0.9)
    alive = min(1.0, 4 * f.energy)

    def near(now, goal, slow):
        return now + (goal - now) * (1 - np.exp(-beats / slow))

    if ear.beat:
        st["count"] += 1
        st["pulse"] = 1.0
        st["to"] += np.pi / 8 * k["lurch"]
    st["pulse"] *= np.exp(-beats / 0.4)
    st["clock"] += beats
    st["spill"] += beats
    if s.drop or f.pad["spill"].pressed:
        st["spill"] = 0.0
    n, pulse = st["count"], st["pulse"]
    st["big"] = near(st["big"], float(s.storm > 0.72), 0.3 if s.storm > 0.72 else 1.5)
    big, calm = st["big"], float(np.clip((s.calm - 2) / 4, 0, 1))
    ward = (1 - big) * (1 - calm) * alive
    wild = big * (1 - calm) * alive
    fever, blue = c["fever"] * k["fever"], c["flannel"] * k["flannel"]
    scene = int(s.scene + s.drops) % 4
    # Delirium has its own order: the room, the dance, the floor tipping, the spill
    trip = int(s.scene + 2 * max(0, s.drops - 1)) % 4
    twice = s.drops > 0 and s.drops % 2 == 0

    # --- the thermometers: which post is ill, and how ill
    if wild > 0.5:  # they dance: neighbours swap high and low on each beat
        goal = np.where((np.arange(4) + n) % 2 == 0, 0.92, 0.22)
        shown = np.ones(4) if trip in (1, 3) or s.drops > 2 else np.zeros(4)
    elif scene == 0:  # one patient, a notch a beat, then the next bed
        goal, shown = np.full(4, 0.12), np.zeros(4)
        goal[n // 8 % 4], shown[n // 8 % 4] = 0.2 + 0.1 * (n % 8), 1.0
    elif scene == 1:  # two across the room trade temperatures every two beats
        goal = np.where(np.arange(4) // 2 == n // 2 % 2, 0.80, 0.25)
        shown = np.array([1.0, 0, 1.0, 0])
    else:
        goal, shown = np.full(4, 0.15), np.zeros(4)
        shown[(n // 16 + 2) % 4] = 1.0
        goal[(n // 16 + 2) % 4] = 0.35 + 0.3 * h.held
    st["level"] = near(st["level"], goal, 0.16)
    level, on = st["level"][st["which"]], shown[st["which"]]
    mercury = st["column"] * np.clip((level - y) * 40, 0, 1)
    top = st["column"] * np.clip(1.5 - np.abs(level - y) * 30, 0, 1)
    glass = max(ward, wild) * on
    rgb += c["ward"] * (st["tick"] * (0.9 * ward + 0.2 * calm * alive))[:, None]
    rgb += fever * (np.maximum(mercury * 0.7, st["bulb"] * (0.55 + 0.45 * pulse)) * glass)[:, None]
    rgb += c["burn"] * (top * glass)[:, None]

    # --- the cold flannel: pressed down a step a beat in the ward, adrift in a breakdown
    held = float(f.pad["flannel"].held)
    st["cloth"] = near(st["cloth"], 1.15 - 2.3 * (0.5 - 0.5 * np.cos(np.pi * (n % 16) / 8)), 0.2)
    wipe = max(ward * (scene == 2), held)
    if wipe > 0.01:
        cloth = inside(np.abs(xyz[:, 1] - st["cloth"]) - 0.17)
        rgb *= (1 - cloth * wipe)[:, None]
        rgb += blue * (cloth * wipe * (0.65 + 0.35 * pulse))[:, None]
    if calm > 0.01:
        slow = st["clock"] / 16 * 2 * np.pi
        p = turned(xyz, 0.5 * slow, 0.55 * np.sin(slow * 0.5) + 0.25, 0, (0, 0.55 * np.sin(slow), 0))
        rgb += blue * (inside(slab(p, 0.13)) * calm * alive * 0.75)[:, None]
        fall = (y + st["clock"] / 6 + st["which"] * 0.29) % 1.0
        rgb += c["flannel"] * (st["column"] * (fall < 0.05) * calm * alive * 0.9)[:, None]

    # --- spilt mercury
    loose = max(ward * (scene == 3), 0.9 * wild * (trip == 3))
    st["beads"].move(beats * (0.25 + 0.35 * big))
    if loose > 0.01:
        dots = st["beads"].light(0.34 + 0.10 * pulse).max(axis=1)
        rgb += (fever + 0.25 * c["pen"]) * (dots * loose)[:, None]

    # --- delirium: the bedroom lurches, with double vision
    st["turn"] = near(st["turn"], st["to"], 0.14)
    st["ghost"] = near(st["ghost"], st["to"], 0.75)
    if wild > 0.01 and trip in (0, 2):
        after = float(np.clip((st["spill"] - 2.5) * 2, 0, 1)) * wild
        for turn, tint, much in ((st["ghost"] - 0.16, blue, 0.75), (st["turn"], fever, 1.0)):
            if trip == 0:  # the walls of the room
                p = turned(xyz, turn, 0.45 * np.sin(turn * 0.7), 0.35)
                lit = skin(box(p, 1.12, 0.85, 1.12), 0.13)
            else:  # the floor of it, tipping right over
                p = turned(xyz, turn * 0.5, turn, 0.3)
                lit = inside(slab(p, 0.16))
            rgb *= (1 - 0.8 * lit * after)[:, None]
            rgb += tint * (lit * after * much * (0.7 + 0.3 * pulse))[:, None]

    # --- the drop
    gone = st["spill"]
    crash = 0.0
    if gone < 4:
        fade = float(np.clip((4 - gone) / 1.5, 0, 1))
        rgb *= 1 - 0.85 * fade
        crash = fade * twice
        if twice:  # fever from the floor and flannel from the ceiling crash, and spring apart
            meet = 0.28 * abs(np.sin(np.pi * gone / 2))
            # They hit so hard that both splash out along the rails, and draw back into the corners
            splash = st["rail"] < 0.5 * np.exp(-max(0.0, gone - 0.6) / 1.1)
            hot, cold = (st["column"] | splash) * (y < 0.5 - meet), (st["column"] | splash) * (y > 0.5 + meet)
            hit = (np.abs(y - 0.5) < 0.13) * st["column"] * np.exp(-(gone % 2) / 0.4)
            rgb += (fever * hot[:, None] + blue * cold[:, None]) * fade
            rgb += c["pen"] * (hit * fade)[:, None]
        else:
            front, run = 1.55 * min(1.0, 0.4 + gone / 1.8) ** 0.8, st["run"]
            wet = np.clip((front - run) * 30, 0, 1) * (run > 1.6 * max(0.0, gone - 2.2) / 1.8)
            tip = np.clip(1.5 - np.abs(run - front) * 14, 0, 1) * (gone < 1.7)
            rgb += fever * (wet * fade)[:, None] + c["pen"] * (tip * fade)[:, None]

    rgb *= (1 - 0.5 * h.shine * (1 - crash)) * s.light

    # --- the hero: the pen on the chart
    if h.note:
        st["goal"] += 0.42
    st["goal"] += beats * 0.12 * h.on
    was = st["pen"]
    st["pen"] = pen = near(was, st["goal"], 0.11)
    ink, along = st["ink"], st["along"]
    ink *= np.exp(-beats / (2.2 + 2.5 * calm))
    ink[(along - was) % 8 <= max(pen - was, 1e-6)] = 1.0
    gap = np.abs((along - pen + 4) % 8 - 4)
    dot = np.clip(1.6 - gap / 0.085, 0, 1) * (0.3 + 0.7 * h.shine)
    line = np.where(ink > 0.12, ink, 0) * 0.85 * (1 - crash)
    show = alive * s.hero_light
    for part, tint, much in ((line, fever, 1.0), (dot, c["pen"], 1.3)):
        lit = on_chart(st, part)
        rgb += tint * (lit * much * show)[:, None]
    if big > 0.05:  # seeing double: the same pen in blue, straight across the room
        lit = on_chart(st, np.clip(1.6 - np.abs((along - pen) % 8 - 4) / 0.13, 0, 1))
        rgb += (blue + 0.3 * c["pen"]) * (lit * big * show * h.shine)[:, None]
    f.light("spill", c["fever"], 0.3 + 0.7 * pulse)
