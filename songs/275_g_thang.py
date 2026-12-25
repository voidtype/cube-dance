"""A lowrider on a sunny boulevard. The whining synth is a gold wire bent by its pitch: it grows out of a
floor corner, along three edges, and its tip slides up and down as the note does. Under it a candy-red car
lies flat on the floor square and hops on its hydraulics, each corner on its own spring, with chrome sliding
over its roofline. Along the top, low sun is cut by the hard shadows of passing palms.

Verses are the parked car with a hard shadow crossing it, and the wire. Two beats before a chorus it all goes
out but one tail light. Then each chorus lands its own way: the car is thrown nose up and slams flat, its
wire wheels spinning; two headlamp beams swing across the cube and turn chrome where they cross; the whole car
rolls over sideways, candy on top and gold beneath; and last a gold car with both beams and wheels. Later in a
chorus it goes round on three wheels, two cars out-hop each other, the beams cruise, the wheels swap sides.
Every second chorus is at night: violet paint, and street lamps over the roof instead of palms. Each note of the
synth also knocks a bead off the end of the wire, which runs on along the frame.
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
# A long chorus works through these: 0 three wheels, 1 wire wheels, 2 palms and hops, 3 headlamps, 4 two cars
LOOKS = (4, 1, 3, 0, 2)
BEADS = 5


def beam(xyz, apex, aim, spread):
    """Lights inside a hard-sided cone of light from ``apex``."""
    p = xyz - np.asarray(apex, np.float32)
    along = p @ np.asarray(aim / np.linalg.norm(aim), np.float32)
    return (along > 0) & (np.einsum("ij,ij->i", p, p) < (1 + spread * spread) * along * along)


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
            "tip": 0.0, "wire": 0, "since": 0, "rest": 0.0, "spark": 0.0, "lean": 0.0, "wheels": 0.0,
            "xyz": cube.xyz.astype(np.float32), "tail": at.gaps[:, 0] < 0.13, "street": False, "hush": 0.0,
            "swing": 0.0, "bead": np.full(BEADS, 9.0), "bead_wire": np.zeros(BEADS, int), "beads": 0}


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
        st.update(lift=np.full(4, FLOOR), speed=np.zeros(4), tip=0.0, spark=0.0, wheels=0.0, since=0,
                  hush=0.0, street=False, bead=np.full(BEADS, 9.0))
    night = s.drops >= 2 and s.drops % 2 == 0
    act = s.opened // 32 if not s.drops else 9
    burnout = s.since < 16  # the first four bars of a chorus belong to its own entrance
    entrance = (s.drops - 1) % 4 if burnout else -1  # 0 slam, 1 headlamps, 2 roll over, 3 everything in gold
    hit = float(np.clip(1 - s.since / 6, 0, 1))
    st["street"] = burnout or s.storm > (0.62 if st["street"] else 0.75)
    street = st["street"] and (s.drops > 0 or f.track is None and s.opened >= 96)
    look = -1 if burnout else LOOKS[(s.scene + s.drops) % 5] if street else (0 if s.scene % 2 else 2) if s.drops else -1
    late = s.scene >= 5  # far into a long chorus
    # Two beats of dark before a chorus
    st["hush"] = 0.0 if s.drop else 2.0 if s.togo < 2 and s.since > 19 else max(0.0, st["hush"] - dt / s.span)
    paint, light = (c["violet"], c["lamp"]) if night else (c["candy"], c["sun"])
    if entrance == 3:
        paint = c["gold"]

    # --- the car: four springs with a sheet across them -------------------------------
    if s.drop:
        st["speed"][:] = -1.0
        st["lift"][:] = (0.85, 0.75, 0.1, -0.5) if s.drops % 4 == 1 else (-0.8, -0.2, 0.1, 0.7)
        st["wheels"] = float(s.drops % 4 in (0, 1))
        st["swing"] = 0.0
    hop = ear.snap and s.drive > 0.4 and act >= 1 and look not in (1, 3) and not burnout
    if hop or f.pad["hop"].pressed:
        who = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])[st["hops"] % 2] if look == 4 else HOPS[st["hops"] % 8]
        st["speed"] += who * (9.0 if look == 4 else 5.6 if street else 3.6) * f.knob["hop"]
        st["hops"] += 1
    rest = np.full(4, FLOOR)
    if look == 0:  # three wheels: the raised corner goes slowly round the car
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
    if entrance in (0, 3):  # a solid block that is crushed flat as it lands
        body = (deep < 0.15) & (deep > -0.15 - (1.9 if entrance == 0 else 0.1) * hit)
    elif look == 4:  # two cars, with a gap between them
        body = (np.abs(deep) < 0.24) & (np.abs(g.x) > 0.2)
    trim = np.abs(deep - 0.10) < 0.05
    st["sheen"] += way * beats / 8
    slide = (0.36 * (g.x + g.z) + 0.15 * g.y - st["sheen"]) % 1.0
    glint = np.clip(1.6 - np.abs(slide - 0.5) * 13, 0, 1)  # one hard-sided highlight sliding over the paint
    spin = look == 1 or entrance in (0, 3) or f.pad["wheels"].held
    st["wheels"] += (float(spin) - st["wheels"]) * (1 - np.exp(-beats / 0.4))
    car = alive * (1 - (0.35 if burnout else 0.8) * st["wheels"])
    if look == 3 or entrance in (1, 2):
        car = car * 0.0 if entrance == 2 else car * 0.45
    if not street:  # parked: a hard shadow keeps half of it out of sight
        car = car * ((0.25 * (g.x - g.z) + 0.5 * st["sheen"]) % 1.0 < 0.55)
    punch = 0.42 + 0.38 * ear.thump + 0.4 * hit
    if look == 4:
        other = c["gold"] if night else c["violet"]
        rgb += np.where(g.x[:, None] > 0, paint, other) * (body * car * (punch + 0.15))[:, None]
    else:
        rgb += paint * (body * car * punch)[:, None]
    rgb += c["chrome"] * (body * glint * car * 0.75 + trim * car * (0.16 + 0.6 * hit if street else 0.3))[:, None]

    # --- headlamps: two beams from the front of the car, chrome where they cross ------
    if look == 3 or entrance in (1, 3):
        st["swing"] += way * beats / 8
        a = 2 * np.pi * st["swing"]
        wide = 0.20 + 0.08 * hit if entrance == 3 else 0.27 + 0.22 * hit
        one = beam(st["xyz"], (-1.2, -1.25, 1.5), np.array([0.65 + 0.6 * np.sin(a), 0.55 + 0.45 * np.cos(a), -1.0]), wide)
        two = beam(st["xyz"], (1.2, -1.25, 1.5), np.array([-0.65 + 0.6 * np.sin(a), 0.55 - 0.45 * np.cos(a), -1.0]), wide)
        glow = alive * (0.6 + 0.25 * ear.thump + 0.4 * hit)
        rgb += light * ((one & ~two) * glow)[:, None] + c["violet" if night else "candy"] * ((two & ~one) * glow)[:, None]
        rgb += c["chrome"] * ((one & two) * glow * 1.2)[:, None]

    # --- the roll-over: once round in four bars, candy on top and gold beneath --------
    if entrance == 2:
        a = 2 * np.pi * s.since / 16 + 0.5
        high = g.y * np.cos(a) + g.x * np.sin(a)
        thick = 0.28 + 0.28 * hit
        glow = alive * (0.65 + 0.3 * ear.thump + 0.4 * hit)
        rgb += paint * (((high >= 0) & (high < thick)) * glow)[:, None]
        rgb += c["gold"] * (((high < 0) & (high > -thick)) * glow)[:, None]
        rgb += c["chrome"] * ((np.abs(np.abs(high) - thick) < 0.045) * glow)[:, None]

    # --- overhead: sun cut by palms, or street lamps at night -------------------------
    st["road"] += way * beats / 4
    place = 0.5 * g.z + st["road"]
    if act >= 1 and look not in (1, 3, 4) and not burnout:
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
        side = st["side"]
        if late and look == 1:  # one wheel at a time, swapping every two bars
            side = side & (g.x > 0 if s.since % 16 < 8 else g.x < 0)
        wire = (np.abs(spoke - 0.5) < (0.24 if late and look == 1 else 0.15 + 0.08 * hit * (entrance == 0))) & side
        cap = (np.abs(spoke - 0.5) < 0.045) & side
        on = st["wheels"] * alive
        rgb += paint * (wire * on * (0.55 + 0.45 * ear.thump))[:, None]
        rgb += c["chrome"] * (cap * on * 0.9)[:, None]
        # the axle blinks across between them on the backbeat
        axle = ~st["side"] & (g.y < -0.86)
        rgb += light * (axle * on * ear.crack * 0.6)[:, None]

    # Verses are parked low, a chorus is out on the street, and the palms lie back in between
    rgb *= 1.6 if burnout else (1.0 if look == 2 else 1.35) if street else 0.62
    rgb *= np.clip(s.togo / 8, 0.4, 1)
    if st["hush"] > 0:
        rgb[:] = 0
        rgb += c["candy"] * (st["tail"] * 0.8 * alive)[:, None]

    # --- the gold wire -----------------------------------------------------------------
    rgb *= 1 - 0.5 * h.shine * (1 - hit)
    st["rest"] = 0.0 if h.on else st["rest"] + beats
    if h.note:
        if st["rest"] > 1.5 or ear.beats - st["since"] >= 16:  # a new phrase starts from another corner
            st["since"] = ear.beats
            st["wire"] = (st["wire"] + 1) % 4
            st["tip"] = 0.0
        st["spark"] = 1.0
        k = st["beads"] % BEADS  # and every note knocks a bead off the end
        st["bead"][k], st["bead_wire"][k] = st["tip"], st["wire"]
        st["beads"] += 1
    st["spark"] *= np.exp(-beats / 0.3)
    goal = 0.30 + 0.70 * h.pitch if h.on else st["tip"]
    st["tip"] += (goal - st["tip"]) * (1 - np.exp(-beats / 0.16))  # it glides, as the synth does
    shine = h.shine * f.knob["wire"] * alive * (st["hush"] <= 0)
    if shine > 0.01:
        far = st["wires"][st["wire"]]
        behind = st["tip"] - far
        line = (behind > 0) & st["fine"]
        rgb[line] *= 0.15
        rgb += c["gold"] * (line * shine * (0.65 + 0.35 * st["spark"]))[:, None]
        tip = np.clip(1.6 - np.abs(behind) / (0.022 + 0.02 * st["spark"]), 0, 1)
        rgb += (0.6 * c["gold"] + 0.4 * c["chrome"]) * (tip * shine * 1.3)[:, None]
    st["bead"] += way * beats * 0.45
    if st["hush"] <= 0:
        for where, k in zip(st["bead"], st["bead_wire"]):
            if 0 < where < 1:
                near = np.abs(st["wires"][k] - where) < 0.028
                rgb[near] = c["chrome"] * (alive * f.knob["wire"])
    f.light("hop", paint, 0.3 + 0.7 * ear.thump)
