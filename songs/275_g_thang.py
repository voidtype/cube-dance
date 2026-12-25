"""A lowrider on a sunny boulevard. The whining synth is a gold wire bent by its pitch: it grows out of a
floor corner, along three edges, and its tip slides up and down as the note does. Under it a candy-red car
lies flat on the floor square and hops on its hydraulics, each corner on its own spring, with chrome sliding
over its roofline. Along the top, low sun is cut by the hard shadows of passing palms.

The intro is the parked car and the wire, then the palms start to roll by. A chorus slams the car down
and it pulls away with two huge wire wheels spinning on its left and right sides. Then it goes round on
three wheels, cruises on slow spokes, and hops. Every second chorus is at night: violet paint, and street
lamps sweep back over the roof instead of palms.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nuthin' But A \"G\" Thang", "artist": "Dr. Dre/Snoop Dogg", "bpm": 189.22, "seconds": 238}
SWATCHES = {"gold": "#ffb000", "candy": "#ff0a30", "chrome": "#d4ecff", "sun": "#ff5a12", "violet": "#6a12ff",
            "lamp": "#ff9a50"}
KNOBS = {"wire": Knob(1.0, 0, 1.4), "hop": Knob(1.0, 0, 1.6)}
PADS = {"hop": Pad("fire", "candy"), "wheels": Pad("hold", "chrome")}
# Which corners of the car jump: front left, front right, back left, back right
HOPS = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0],
                 [0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 0], [1, 1, 1, 1]], np.float32)
FLOOR = -0.90


def setup(cube):
    at = Place(cube)
    first = {}
    for i in range(len(cube.runs)):  # every other strip of an edge, so the wire is thin
        first.setdefault(int(at.edge[cube.runs[i].start]), []).append(i)
    fine = np.isin(at.run, [r for runs in first.values() for r in runs[::2]]) & ~cube.diagonals
    wires = []
    for start, turns in ((0, (4, 2, 1)), (5, (4, 2, 1)), (1, (1, 2, 4)), (4, (1, 2, 4))):
        far = np.full(cube.n, 9.0, np.float32)
        here = start
        for i, turn in enumerate(turns):
            idx, along = cube.route(here, here ^ turn)
            far[idx] = np.minimum(far[idx], (along + i) / 3)
            here ^= turn
        wires.append(far)
    x, z = at.x, at.z
    seats = np.stack([(1 - x) * (1 + z), (1 + x) * (1 + z), (1 - x) * (1 - z), (1 + x) * (1 - z)], 1) / 4
    return {"hero": Hero("lead", 650, 2000), "score": Score(fade=False), "at": at, "fine": fine, "wires": wires,
            "seats": np.clip(seats, 0, 1).astype(np.float32), "roof": at.y > 0.86, "side": np.abs(x) > 0.86,
            "turn": np.arctan2(at.y, z) / (2 * np.pi), "rim": np.hypot(at.y, z),
            "lift": np.full(4, FLOOR), "speed": np.zeros(4), "hops": 0, "road": 0.0, "roll": 0.0, "sheen": 0.0,
            "tip": 0.0, "wire": 0, "since": 0, "rest": 0.0, "spark": 0.0, "lean": 0.0, "wheels": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    slow = 2.0 if s.span < 0.46 else 1.0  # the deck counts this groove double
    beats = dt / s.span / slow  # what a head nods to
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(lift=np.full(4, FLOOR), speed=np.zeros(4), tip=0.0, spark=0.0, wheels=0.0, since=0)
    night = s.drops >= 2 and s.drops % 2 == 0
    act = s.opened // 32 if not s.drops else 9
    burnout = s.since < 16  # a chorus pulls away with the wheels spinning
    look = s.scene % 3 if s.drops else -1  # 0 three wheels, 1 wire wheels, 2 cruising and hopping
    paint, light = (c["violet"], c["lamp"]) if night else (c["candy"], c["sun"])

    # --- the car: four springs with a sheet across them -------------------------------
    if s.drop:
        st["speed"][:] = -3.0
        st["lift"][:] = 0.75
    hop = ear.snap and s.drive > 0.4 and act >= 1 and look != 1
    if hop or f.pad["hop"].pressed:
        st["speed"] += HOPS[st["hops"] % 8] * (5.6 if s.drops else 3.6) * f.knob["hop"]
        st["hops"] += 1
    rest = np.full(4, FLOOR)
    if look == 0 and s.since > 3:  # three wheels: the raised corner goes slowly round the car
        st["lean"] += way * beats / 8
        ring = np.array([0, 0.25, 0.75, 0.5])
        rest += 1.15 * np.clip(np.cos(2 * np.pi * (ring - st["lean"])), 0, 1)
    step = min(beats, 0.12) / 3
    for _ in range(3):
        st["speed"] += ((rest - st["lift"]) * 42 - st["speed"] * 4.2) * step
        st["lift"] = st["lift"] + st["speed"] * step
    low = st["lift"] < FLOOR
    st["speed"][low] *= -0.25
    st["lift"] = np.clip(st["lift"], FLOOR, 0.8)
    deep = g.y - st["seats"] @ st["lift"].astype(np.float32)  # above or below the car's waist
    body = np.abs(deep) < 0.15
    trim = np.abs(deep - 0.10) < 0.05
    st["sheen"] += way * beats / 8
    slide = (0.36 * (g.x + g.z) + 0.15 * g.y - st["sheen"]) % 1.0
    glint = np.clip(1.6 - np.abs(slide - 0.5) * 13, 0, 1)  # one hard-sided highlight sliding over the paint
    st["wheels"] += (float(look == 1 or burnout or f.pad["wheels"].held) - st["wheels"]) * (1 - np.exp(-beats / 0.4))
    car = alive * (1 - (0.35 if burnout else 0.8) * st["wheels"])
    rgb += paint * (body * car * (0.42 + 0.38 * ear.thump))[:, None]
    rgb += c["chrome"] * (body * glint * car * 0.75 + trim * car * 0.16)[:, None]

    # --- overhead: sun cut by palms, or street lamps at night -------------------------
    st["road"] += way * beats / 4
    place = 0.5 * g.z + st["road"]
    if act >= 1 and look != 1 and not burnout:
        if night:
            lamp = np.abs(place % 1.0 - 0.5) < 0.09
            rgb += light * (st["roof"] * lamp * alive * 0.95)[:, None]
        else:
            # A crown with a gap either side of the trunk, and no two palms the same width
            palm = place % 1.0
            crown = np.abs(palm - 0.5) < 0.30 + 0.07 * np.sign(g.x)
            fronds = np.abs((palm * 9) % 1.0 - 0.5) < 0.13
            rgb += light * (st["roof"] * np.where(crown, 0.35 * fronds, 1.0) * alive * 0.62)[:, None]

    # --- two wire wheels, one on each side of the car ---------------------------------
    if st["wheels"] > 0.02:
        st["roll"] += way * beats * (0.1 + 0.22 * burnout * (1 - s.since / 16))
        spoke = (st["turn"] - st["roll"]) * 5 % 1.0
        wire = (np.abs(spoke - 0.5) < 0.13) & st["side"]
        cap = (np.abs(spoke - 0.5) < 0.045) & st["side"]
        on = st["wheels"] * alive
        rgb += paint * (wire * on * (0.55 + 0.45 * ear.thump))[:, None]
        rgb += c["chrome"] * (cap * on * 0.9)[:, None]
        # the axle blinks across between them on the backbeat
        axle = ~st["side"] & (g.y < -0.86)
        rgb += light * (axle * on * ear.crack * 0.6)[:, None]

    # Verses are parked low, a chorus is out on the street, and every third scene of it lies back
    push = 0.5 + 0.75 * s.storm * (0.45 if look == 2 else 1.0)
    rgb *= 1.6 if burnout else push

    # --- the gold wire -----------------------------------------------------------------
    rgb *= 1 - 0.5 * h.shine
    st["rest"] = 0.0 if h.on else st["rest"] + beats
    if h.note:
        if st["rest"] > 1.5 or ear.beats - st["since"] >= 16:  # a new phrase starts from another corner
            st["since"] = ear.beats
            st["wire"] = (st["wire"] + 1) % 4
            st["tip"] = 0.0
        st["spark"] = 1.0
    st["spark"] *= np.exp(-beats / 0.3)
    goal = 0.30 + 0.70 * h.pitch if h.on else st["tip"]
    st["tip"] += (goal - st["tip"]) * (1 - np.exp(-beats / 0.16))  # it glides, as the synth does
    shine = h.shine * f.knob["wire"] * alive
    if shine > 0.01:
        far = st["wires"][st["wire"]]
        behind = st["tip"] - far
        line = (behind > 0) & st["fine"]
        rgb[line] *= 0.15
        rgb += c["gold"] * (line * shine * (0.65 + 0.35 * st["spark"]))[:, None]
        tip = np.clip(1.6 - np.abs(behind) / (0.022 + 0.02 * st["spark"]), 0, 1)
        rgb += (0.6 * c["gold"] + 0.4 * c["chrome"]) * (tip * shine * 1.3)[:, None]
    f.light("hop", paint, 0.3 + 0.7 * ear.thump)
