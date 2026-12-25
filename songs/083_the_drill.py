"""A power drill takes the cube apart. The bit is a two-flute steel screw as wide as the frame.

The intro drills pilot holes: one edge of the frame at a time, a striped bit pecking a notch deeper
on every beat. Then the big bit leans on a face and only scratches it. In the breakdown it's pulled
out and coasts, corner to corner, shedding swarf; the build backs it off and it heats up. The first
drop is one huge screw, already clean through, jolting round a notch a beat and then wrenched back
out. After that each two bars is one hole from a new face, hammered in beat by beat; then two bits
turning against each other meet in the middle, a hammer drill works down the posts, a long bit bores
through the diagonal, and hole saws bite the posts out. The second drop is two screws crossing at
right angles, one red hot and one coolant blue, taking turns like pistons and white where they cut
through each other. Every note of the lead is one bite of the cutting lip: a white-hot chip at the
bottom of the hole, a quarter turn on from the last.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The Drill - 2015 Original", "artist": "The Drill", "bpm": 128, "seconds": 337}
SWATCHES = {"steel": "#00bccc", "hot": "#ff5a00", "spark": "#ffc62e", "red": "#ff1418",
            "white": "#fff2da", "coolant": "#48f0ff", "azure": "#0078ff"}
KNOBS = {"speed": Knob(1.0, 0.3, 2.0), "sparks": Knob(1.0, 0, 1.5)}
PADS = {"punch": Pad("fire", "white"), "rev": Pad("hold", "hot")}

HALF = 1.3
AXIS_BIT = np.array([4, 2, 1])
SPARKS = 22
# Which way each hole is drilled: numbers into the list of directions made in setup
HOLES = (0, 2, 1, 3)
FIRST = (0, 1, 2, 3, 4, 5)   # the order of the tools after an odd drop, and after an even one
SECOND = (5, 4, 3, 1, 0, 2)
STARTS = (0, 4, 5, 2)  # the corners the pilot holes start from


def _bit(xyz, d):
    """The lights as the bit sees them: depth from the face it enters, distance out, angle."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    u = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    along = xyz @ d
    a, b = xyz @ u, xyz @ v
    return ((along - along.min()).astype(np.float32), np.hypot(a, b).astype(np.float32),
            (np.arctan2(b, a) / TAU % 1.0).astype(np.float32), float(np.ptp(along)))


def setup(cube):
    way = [(1, 0, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0), (1, -1, 1), (-1, -1, 1)]
    return {
        "xyz": cube.xyz.astype(np.float32), "tops": np.asarray(cube.corner_xyz, np.float32),
        "hero": Hero("lead", 330, 1100), "score": Score(), "at": Place(cube),
        "bits": [_bit(cube.xyz, d) for d in way], "route": {(i, a): cube.route(i, i ^ int(AXIS_BIT[a])) for i in range(8) for a in range(3)},
        "spin": 0.0, "peck": 0.0, "bite": 0, "flare": 0.0, "lip": 0, "heat": 0.0, "dust": 0.0, "burst": 9.0, "plug": False, "lag": 0.4, "rev": 0.0,
        "hole": 0.0, "clock": 0.0, "rest": 0.0, "tip": 0.0,
        "from": np.zeros(SPARKS, int), "axis": np.zeros(SPARKS, int), "gone": np.zeros(SPARKS, np.float32),
        "pace": np.ones(SPARKS, np.float32), "age": np.full(SPARKS, 9.0, np.float32), "next": 0,
    }


def flutes(bit, spin, tip, hand=1, width=0.36, pitch=0.62):
    """The screw: two hard-sided flutes, only as deep as the bit has gone. Also metres to its nose."""
    t, r, turn, _ = bit
    nose = t - (tip - 0.45 * (r - HALF))
    phase = (2 * hand * turn + t * pitch - spin) % 1.0
    band = np.clip((width / 2 - np.abs(phase - 0.5)) * 22 + 0.5, 0, 1)
    return band * (nose < 0), nose


def throw(s, rng, spots):
    """Send a spark along the frame from each (corner, axis, along)."""
    for corner, axis, along in spots:
        i = s["next"]
        s["next"] = (i + 1) % SPARKS
        s["from"][i], s["axis"][i], s["gone"][i] = corner, axis, along
        s["pace"][i], s["age"][i] = 0.55 + 0.9 * rng.random(), 0.0


def rim(rng, bit_axis, forward, depth, count):
    """Places where the bottom of the hole crosses the frame, heading back out of the hole."""
    spots = []
    for _ in range(count):
        c = int(rng.integers(8))
        far = c | int(AXIS_BIT[bit_axis]) if forward else c & ~int(AXIS_BIT[bit_axis])
        spots.append((far, bit_axis, float(np.clip(1 - depth, 0, 0.95))))
    return spots


def render(f, rgb):
    st, k, c, g = f.state, f.knob, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, rng = s.ear, f.cube.rng
    if f.discontinuity:
        st["age"][:] = 9.0
        st.update(flare=0.0, heat=0.0, dust=0.0, burst=9.0, rest=0.0, hole=0.0)
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    # The big tools only come out for the chorus: a verse has the pilot holes to itself
    storm, drive = float(np.clip((s.storm - 0.6) / 0.3, 0, 1)), s.drive
    if s.drop or f.pad["punch"].pressed:
        st["burst"], st["hole"] = 0.0, 0.0
        st["plug"] = bool(f.pad["punch"].pressed or s.drops % 2)   # the crossed screws have no plug
        st["lag"] = 0.0 if f.pad["punch"].pressed else 0.4       # the pad answers at once
        s_new = True
    else:
        s_new = False
    st["burst"] += beats
    if ear.beat:
        st["peck"] = 1.0
        st["hole"] = np.floor(st["hole"] + 0.5) + 1 if not s_new else 0.0
    else:
        st["peck"] *= np.exp(-beats / 0.30)
    n = int(st["hole"])                      # beats drilled so far
    st["clock"] += beats
    coast = float(np.clip((s.calm - 2) / 4, 0, 1))
    st["rest"] += (coast - st["rest"]) * (1 - np.exp(-beats / 1.5))
    rest = st["rest"]
    near = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 32 else 0.0
    rev = max(near * (1 - storm), f.pad["rev"].held)
    st["heat"] += (rev - st["heat"]) * (1 - np.exp(-beats / 1.0))
    heat = st["heat"]
    # The motor: it labours on every beat, coasts in a breakdown and screams before the drop
    rate = 0.22 + 0.45 * drive + 0.35 * storm + 0.9 * heat**2 + 0.35 * h.shine
    st["spin"] += beats * rate * k["speed"] * (-1 if f.reverse else 1)
    spin = st["spin"]

    late = s.drops >= 2
    metal = c["red"] if late else c["steel"]
    glow = c["coolant"] if late else c["hot"]
    chip = c["coolant"] if late else c["spark"]
    dim = 1 - 0.45 * h.shine

    if h.note:
        st["flare"], st["lip"] = 1.0, (st["lip"] + 1) % 4
    elif not h.on:
        st["flare"] *= np.exp(-beats / 0.35)
    flare = st["flare"]
    lead = np.zeros(g.n, np.float32)         # where the hero will be drawn

    def lip(bit, nose, spread=0.13, deep=0.26):
        """One quarter of the cutting edge, at the bottom of the hole."""
        off = np.abs((bit[2] - st["lip"] / 4 - 0.125 + 0.5) % 1.0 - 0.5)
        return np.clip((deep - np.abs(nose)) * 16, 0, 1) * np.clip((spread - off) * 40, 0, 1)

    def big(which, tip, level, hand=1, width=0.36):
        """Draw one full-size bit and its glowing nose. Returns metres to the nose."""
        bit = st["bits"][which]
        band, nose = flutes(bit, spin, tip, hand, width)
        shade = 0.42 + 0.58 * np.clip(1 + nose / 1.6, 0, 1)       # brighter towards the cut
        rgb[:] += metal * (band * shade * level * dim)[:, None]
        cut = np.clip((0.075 - np.abs(nose)) * 30, 0, 1)
        rgb[:] += glow * (cut * level * (0.45 + 0.75 * st["peck"]) * dim)[:, None]
        return bit, nose

    def shaft(corner, axis, depth, level):
        """A pilot bit on a single edge."""
        idx, along = f.state["route"][corner, axis]
        band = np.clip((0.22 - np.abs((along * 5 - 2 * spin) % 1.0 - 0.5)) * 14 + 0.5, 0, 1) * (along < depth)
        rgb[idx] += metal * (band * level * dim)[:, None]
        nose = np.clip((0.045 - np.abs(along - depth)) * 60, 0, 1)
        rgb[idx] += glow * (nose * level * (0.6 + 0.8 * st["peck"]))[:, None]
        lead[idx] = np.maximum(lead[idx], np.clip((0.10 - np.abs(along - depth)) * 25, 0, 1))

    def through(which, turn, tip, level, paint, edge, hand=1, width=0.36):
        """A screw with a bright line along its cutting edge. Returns its lit part and its nose."""
        bit = st["bits"][which]
        t, r_, a, _ = bit
        nose = t - (tip - 0.45 * (r_ - HALF))
        phase = np.abs((2 * hand * a + t * 0.62 - turn) % 1.0 - 0.5)
        band = np.clip((width / 2 - phase) * 24 + 0.5, 0, 1) * (nose < 0)
        line = np.clip((0.035 - np.abs(phase - width / 2 - 0.05)) * 40, 0, 1) * (nose < 0)
        rgb[:] += paint * (band * level)[:, None] + edge * (line * level)[:, None]
        return bit, nose, band

    # --- the intro and outro: pilot holes, then the big bit leans on one face -------------
    bare = drive * (1 - storm) * alive * (1 - rest)
    if bare > 0.02:
        act = min(3, s.opened // 32) if not s.drops else 1
        step = n % 8
        depth = (step + 0.6 + 0.6 * (1 - st["peck"])) / 8.6
        if act < 2:
            a = STARTS[(n // 8) % 4]
            legs = [(a, (n // 8) % 3)] + ([(a ^ 7, (n // 8) % 3)] if act else [])
            for corner, axis in legs:
                shaft(corner, axis, depth, bare)
                if ear.beat:
                    far = corner ^ int(AXIS_BIT[axis])
                    throw(st, rng, [(far, axis, 1 - depth)] * 2)
        else:
            tip = 0.30 + 0.12 * st["peck"] + (0.07 * step if act == 3 else 0)
            bit, nose = big(HOLES[(n // 16) % 4], tip, 0.85 * bare, 1, 0.30)
            lead = np.maximum(lead, lip(bit, nose, 0.06, 0.12))
            if ear.beat:
                w = HOLES[(n // 16) % 4]
                throw(st, rng, rim(rng, (0, 2, 1, 0)[w], w == 0, tip / 2.6, 2))

    # --- the breakdown: out of the hole, coasting on the long diagonal ------------------------
    if rest > 0.01:
        bit = st["bits"][4]
        reach = bit[3] * (0.62 + 0.06 * np.sin(st["clock"] * TAU / 32)) * (1 - 0.35 * heat) + 0.2
        band, nose = flutes(bit, spin, reach, 1, 0.18 + 0.12 * heat, 0.45)
        tone = metal * (1 - heat) + c["red"] * heat
        rgb += tone * (band * rest * alive * (0.6 + 0.35 * heat) * dim)[:, None]
        warm = np.clip(1 + nose / (0.05 + 0.9 * heat), 0, 1) * (nose < 0)
        rgb += c["hot"] * (warm * rest * heat * alive * 0.9)[:, None]
        lead = np.maximum(lead, lip(bit, nose, 0.17) * (rest > 0.3))
        # Swarf: a few curls of metal drifting down the posts
        curl = (g.up * 1.0 + st["clock"] / 16 + g.lane) % 1.0
        rgb += c["spark"] * (g.post * (curl < 0.035) * (g.lane < 0.6) * rest * (1 - heat) * alive * 0.7)[:, None]

    # --- the drop: a new hole every two bars ----------------------------------------------------
    if storm > 0.02:
        even = s.drops >= 2 and s.drops % 2 == 0
        scene = (SECOND if even else FIRST)[int(s.scene) % 6]
        step, count = n % 8, n // 8
        deep = (step + 2.0 + 0.9 * (1 - st["peck"])) / 9.4      # 0 to 1, thrust by thrust
        level = 1.9 * storm * alive
        flash = np.exp(-st["burst"] / 0.3)                      # white hot as it lands
        jolt = n * 0.25 + 0.25 * (1 - st["peck"]) + 0.15 * spin   # a notch on every beat
        if scene == 0 and count == 0 and s.since < 9:           # the first drop: clean through, then out
            tip = 2.75 if step < 4 else 2.75 - 0.28 * (step - 3.4 - 0.6 * st["peck"])
            paint = metal * (1 - flash) + c["white"] * flash
            bit, nose, _ = through(0, jolt, tip + 0.8, 1.25 * storm * alive, paint, glow, 1, 0.34 + 0.04 * flash)
            lead = np.maximum(lead, lip(bit, bit[0] - min(tip, 2.45)))
            if ear.beat:
                throw(st, rng, rim(rng, 0, True, 0.9, 6))
        elif scene == 5:                                       # two screws cross at right angles, like pistons
            both = s.since < 1.9
            turn = 0.0 if both else st["peck"]
            a_in, b_in = (1, 1) if both else ((1, turn) if n % 2 == 0 else (turn, 1))
            red, blue = (c["red"], c["azure"]) if even else (c["steel"], c["hot"])
            wide = 0.22 + 0.08 * np.exp(-s.since / 3)              # the first bar is the widest
            level = (0.95 + 0.25 * st["peck"]) * storm * alive
            hot = 0.5 * flash
            _, nose, one = through(2, jolt, 0.7 + 2.8 * a_in, level, red * (1 - hot) + c["white"] * hot, c["hot"], 1, wide)
            bit, away, two = through(0 if count % 2 == 0 else 1, jolt, 0.6 + 2.9 * b_in, level, blue, c["coolant"], -1, 0.8 * wide)
            cross = np.minimum(one, two)[:, None]              # they light up where they cut each other
            rgb *= 1 - cross
            rgb += c["white"] * cross * level
            lead = np.maximum(lead, lip(bit, bit[0] - (2.45 if b_in > 0.5 else 0.9)))
            if ear.beat:
                throw(st, rng, rim(rng, 1, False, 0.9, 3) + rim(rng, 0, True, 0.9, 3))
        elif scene == 4:                                       # hole saws: two opposite posts bitten out, wider every beat
            bite, up = n % 4, 1 if (n // 4) % 2 == 0 else -1
            wide = 1.0 + 0.2 * (bite + 1 - st["peck"])
            floor = 0.6 - 0.5 * (bite + 1 - 0.8 * st["peck"])
            high = st["xyz"][:, 1] * up
            saws = []
            for j, (corner, paint) in enumerate((((0, 1, 5, 4)[(n // 4) % 4], metal), ((5, 4, 0, 1)[(n // 4) % 4], glow))):
                off = st["xyz"] - st["tops"][corner]
                gap = np.hypot(off[:, 0], off[:, 2]) - wide
                teeth = np.abs(((high + gap) * 1.5 + (spin if j else -spin)) % 1.0 - 0.5) < 0.36
                saw = teeth * np.clip(0.5 - gap * 25, 0, 1) * (high > floor)
                rgb += paint * (saw * level)[:, None]
                rgb += c["white"] * (np.clip((0.05 - np.abs(high - floor)) * 30, 0, 1) * (gap < 0) * level * st["peck"])[:, None]
                post, _ = st["route"][corner, 1]                # the post still to be cut stands solid under the saw
                rgb[post] += paint * ((high[post] <= floor) * 0.8 * level * dim)[:, None]
                saws.append(np.clip(0.5 - gap * 25, 0, 1) * (high > floor))
                if j == st["lip"] % 2:
                    lead = np.maximum(lead, np.clip((0.13 - np.abs(gap)) * 25, 0, 1) * (high > floor))
            both = (saws[0] * saws[1])[:, None]                # and white where the two cuts overlap
            rgb *= 1 - both
            rgb += c["white"] * both * level
            if ear.beat:
                throw(st, rng, [((0, 1, 5, 4)[(n // 4) % 4] ^ 2, 1, 0.3)] * 3)
        elif scene == 0:
            w = HOLES[count % 4]
            deep = 0.55 + 0.45 * deep                          # the first bite is already well in
            bit, nose = big(w, 2.75 * deep, level, 1, 0.42)
            lead = np.maximum(lead, lip(bit, nose if deep < 0.95 else bit[0] - 2.45))
            if ear.beat:
                throw(st, rng, rim(rng, (0, 2, 1, 0)[w], w == 0, min(deep, 1), 4))
        elif scene == 1:                                       # two bits, turning against each other
            p, q = ((0, 3), (3, 0))[count % 2]
            tip = 0.35 + 1.05 * deep
            bit, nose = big(p, tip, level, 1, 0.38)
            lead = np.maximum(lead, lip(bit, nose))
            bit, nose = big(q, tip, level, -1, 0.38)
            lead = np.maximum(lead, lip(bit, nose))
            if ear.beat:
                throw(st, rng, rim(rng, 0, True, tip / 2.6, 2) + rim(rng, 0, False, tip / 2.6, 2))
            if step >= 6:                                      # they touch: the middle burns
                meet = np.clip((0.10 - np.abs(g.x)) * 25, 0, 1)
                rgb += chip * (meet * level * st["peck"])[:, None]
        elif scene == 2:                                       # hammer drill: down two posts at a time
            pairs = ((2, 7), (3, 6))
            half = (n % 4 + 0.4 + 0.8 * (1 - st["peck"])) / 4.3
            for corner in pairs[(n // 4) % 2]:
                shaft(corner, 1, half, 1.15 * level)
            for corner in pairs[(n // 4 + 1) % 2]:             # the other two are pulled back out
                shaft(corner, 1, 1 - half, 0.8 * level)
            # and the last hole keeps turning in the plate it was drilled in
            bit = st["bits"][2]
            band, _ = flutes(bit, spin, 0.24, 1, 0.46, 0)
            rgb += metal * (band * level * dim)[:, None]
            if ear.beat:
                throw(st, rng, [(a ^ 2, 1, 1 - half) for a in pairs[(n // 4) % 2]] * 2)
        else:                                                  # corner to corner, the longest hole
            w = 4 + count % 2
            bit, nose = big(w, 0.5 + (st["bits"][w][3] + 0.2) * deep, level, 1, 0.34)
            lead = np.maximum(lead, lip(bit, nose if deep < 0.95 else bit[0] - bit[3] + 0.3, 0.18))
            if ear.beat:
                throw(st, rng, [(int(rng.integers(8)), int(rng.integers(3)), 0.2) for _ in range(4)])

    # --- sparks: they run along the frame, and take the way down when they reach a corner ----------
    age = st["age"]
    age += beats / 1.6
    st["gone"] += beats * st["pace"] * np.clip(1.2 - age, 0.2, 1)
    for i in np.flatnonzero((st["gone"] >= 1) & (age < 1)):
        at = st["from"][i] ^ AXIS_BIT[st["axis"][i]]
        st["from"][i], st["gone"][i] = at, 0.0
        st["axis"][i] = 1 if at & 2 and st["axis"][i] != 1 else rng.choice([0, 2])
    live = np.flatnonzero(age < 1)
    if len(live):
        hot = np.zeros(g.n, np.float32)
        for i in live:
            idx, along = st["route"][st["from"][i], st["axis"][i]]
            hot[idx] = np.maximum(hot[idx], np.clip((0.04 - np.abs(along - st["gone"][i])) * 90, 0, 1)
                                  * (1 - age[i]) ** 0.6)
        rgb += chip * (hot * k["sparks"] * alive)[:, None]

    rgb *= s.light
    # --- through! the plug flies off the far face ---------------------------------------------------
    if st["burst"] < 5 and st["plug"]:
        gone = st["burst"]
        bit = st["bits"][0]
        ring = np.abs(bit[1] - (1.25 + 0.4 * gone)) < 0.22
        back = np.clip((bit[0] - bit[3] * 0.55) * 20, 0, 1)
        rgb += c["white"] * (ring * back * (gone >= st["lag"]) * np.clip(1.9 - gone, 0, 1))[:, None]

    # --- the rev pad: two opposite posts turn into red-hot bits at full speed, in any section ---------------
    held = float(f.pad["rev"].held)
    if held > 0.01:
        st["rev"] += beats * 1.2 * (-1 if f.reverse else 1)
        for corner in (0, 5):
            idx, along = st["route"][corner, 1]
            band = np.clip((0.31 - np.abs((along * 3 - st["rev"]) % 1.0 - 0.5)) * 20 + 0.5, 0, 1)
            rgb[idx] = rgb[idx] * (1 - held) + c["hot"] * (band * 1.3 * held)[:, None]
    # --- the hero: one white-hot bite a note --------------------------------------------------------------
    size = 1.0 if storm > 0.3 else 0.75
    bite = (lead * flare * alive * s.hero_light * size)[:, None]
    rgb *= 1 - 0.9 * bite
    rgb += (c["white"] * flare + c["spark"] * (1 - flare)) * bite * 1.4
    f.light("punch", c["white"], 0.2 + 0.8 * heat)
    f.light("rev", c["hot"], 0.2 + 0.8 * f.pad["rev"].held)
