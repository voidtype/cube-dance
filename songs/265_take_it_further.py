"""Take It Further: a corridor of square door frames, and every bar takes you one step deeper.

1. Steps. The cube's four parallel edges are the corridor's rails. Square frames hang across them and
   stand dead still, then lunge one place towards you on the bar. At first there's a single door, walking
   up out of the dark. Later there are two, then the whole corridor, lime up close and blue far away.
2. The bass throws. Each bass note snaps orange brackets onto the door you stand in, wider the louder
   it is, and hurls an orange frame the other way, down to the far end: further than you are.
3. Breakdown. A violet frame comes loose and drifts in the dark. A thin blue one tumbles across it, and
   they burn pale wherever they touch.
4. Drop. The near half of the corridor is one solid lime block. On the next beat it has been slammed to
   the far end, then it breaks up into thick leaning doors that step on every beat. The second drop falls
   from the ceiling in pink with a lime bite out of its side, then the bite becomes the block.
5. Every eight bars you turn a corner: the new door blinks solid. Then the doors split into halves, left
   and right by turns, and after the second drop two corridors cross, pale where they meet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take it Further", "artist": "BAKEY", "bpm": 136, "seconds": 273}
SWATCHES = {"lime": "#c4ff00", "deep": "#0a28ff", "violet": "#6a14ff", "orange": "#ff4a00", "pink": "#ff0a78",
            "flare": "#c8fff0"}
KNOBS = {"throw": Knob(1.0, 0, 1.5), "twist": Knob(1.0, 0, 2.0)}
PADS = {"further": Pad("fire", "lime")}
TURNS = (2, 0, 2, 1)       # which way the corridor runs, scene by scene
FALLS = (1, 0, 1, 2)       # after the second drop


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    halls = []
    for axis in range(3):
        u, v = (p[:, j] for j in range(3) if j != axis)
        # How far along a side: 0 in its middle, 1 at the corners. On the rails it's always 1.
        halls.append({"w": p[:, axis], "u": u, "v": v, "side": np.minimum(np.abs(u), np.abs(v)),
                      "end": np.abs(p[:, axis]) > 0.88})
    return {"hero": Hero("bass"), "score": Score(), "halls": halls, "step": 0, "pos": 0.0,
            "step2": 0, "pos2": 0.0, "half": 9.0, "thrown": [], "way": 1, "loose": 0.0, "door": 0.0,
            "last": -9.0, "act": 0, "scene": 0, "turned": -9.0, "began": -999.0, "clock": 0.0}


def hard(d, width):
    """A bar of light with crisp sides."""
    return np.clip(2.5 - 2.5 * np.abs(d) / width, 0, 1)


def corridor(hall, pos, gap, tilt, way, near, far, rgb, power, count=5, every=1, width=0.17, split=False):
    """Draw the frames and return where they are. ``pos`` counts steps, and whole numbers are places to
    stand. ``every`` leaves out all but each second or fourth door, ``split`` keeps half of each."""
    w = hall["w"] * way
    first = int(np.floor(pos + 1e-3))
    everything = np.zeros(len(w), np.float32)
    for k in range(count):
        n = k + first                       # which frame this is, for good
        deep = k - (pos - first)            # 0 is the one you stand in, 4 has just appeared
        z = 0.78 - gap * (deep - 0.5)
        if n % every or z < -1.15 or z > 1.35:
            continue
        lean = tilt * (hall["u"] if n % 2 else hall["v"]) * (1 if n % 4 < 2 else -1)
        lit = hard(w - z - lean, width - 0.02 * deep)
        if z > 1.06:                        # passing through: it opens from the middle outwards
            lit = lit * (hall["side"] > np.clip((z - 1.06) / 0.25, 0, 1))
        if split:
            lit = lit * (hall["u"] * (1 if n % 2 else -1) > 0)
        shade = np.clip(deep / 3.6, 0, 1)
        colour = near * (1 - shade) ** 1.3 + far * shade ** 0.8
        rgb *= (1 - lit)[:, None]           # a frame hides what's behind it, so colours stay clean
        rgb += lit[:, None] * (colour * power * (1.0 - 0.25 * shade))
        np.maximum(everything, lit, out=everything)
    return everything


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["thrown"].clear()
        st["pos"], st["pos2"], st["loose"], st["door"] = float(st["step"]), float(st["step2"]), 0.0, 0.0
        st["act"], st["began"] = 0, -999.0
    st["clock"] += beats
    if s.drop and st["clock"] - st["began"] > 120:  # a short break inside a drop isn't a new act
        st["act"], st["began"] = st["act"] + 1, st["clock"]
    alive = min(1.0, 4 * f.energy)
    storm, second = s.storm > 0.5, st["act"] >= 2 and s.storm > 0.15
    hall = st["halls"][(FALLS if st["act"] >= 2 else TURNS)[s.scene % 4]]
    other = st["halls"][FALLS[(s.scene + 1) % 4]]
    if other is hall:
        other = st["halls"][0]
    way = -1 if s.scene % 2 else 1

    # One step a bar, or one a beat in the drop. It stands, then lunges.
    if ear.beat and (storm and s.since > 1.5 or ear.beats % 4 == 1 and s.drive > 0.3) or f.pad["further"].pressed:
        st["step"] += 1
        st["half"] = 0.0
    before, st["half"] = st["half"], st["half"] + beats
    if second and before < 0.5 <= st["half"]:
        st["step2"] += 1                    # the other corridor moves between the beats
    ease = 1 - np.exp(-beats / 0.16)
    st["pos"] += (st["step"] - st["pos"]) * ease
    st["pos2"] += (st["step2"] - st["pos2"]) * ease

    # The world: the corridor, telescoping out of one door on a drop
    stretch = 1 - np.exp(-max(0.0, s.since - 1.8) / 0.6) if s.since < 12 else 1.0
    gap = (0.8 if second else 0.52) * stretch  # fewer, further apart, once there are two
    tilt = (0.30 if storm else 0.0) * stretch * f.knob["twist"]
    walk = alive * np.clip((s.drive - 0.15) / 0.4, 0, 1)
    if s.since < 12:
        walk = alive
    if walk > 0.02:
        power = walk * (0.62 + 0.38 * ear.thump) * (1.0 if storm else 0.7)
        pos = st["pos"] if stretch > 0.98 else np.floor(st["pos"]) + (st["pos"] % 1) * stretch
        # One door in the dark, then two, then all of them. The chorus has thick ones.
        every = 1 if storm else 2 if st["act"] or s.opened >= 48 else 4
        if not st["act"] and s.opened >= 112:
            every = 1
        split = storm and s.scene % 2 == 1
        width = 0.25 if storm else 0.15
        first = corridor(hall, pos, gap, tilt, way, c["lime"], c["lime"] * 0.5 if second else c["deep"], rgb,
                         power, 3 if second else 5, every, width, split)
        if second:
            across = corridor(other, st["pos2"], 1.0, 0.0, -way, c["pink"], c["violet"], rgb, walk, 3,
                              1, 0.25, s.scene % 4 >= 2)
            meet = np.minimum(first, across)    # pale where the two corridors cut each other
            rgb *= (1 - meet)[:, None]
            rgb += meet[:, None] * c["flare"] * walk

    # Breakdown: one frame, loose in the dark
    st["loose"] += ((1 - s.drive if s.since > 12 else 0) - st["loose"]) * (1 - np.exp(-beats / 2))
    free = st["loose"] * alive
    if free > 0.03:
        t = st["clock"]
        z = 0.75 * np.sin(t * 0.13)
        a, b = 0.6 * np.sin(t * 0.19), 0.6 * np.cos(t * 0.15)
        loose = hard(hall["w"] - z - a * hall["u"] - b * hall["v"], 0.15)
        z, a = 0.6 * np.cos(t * 0.17), 0.8 * np.sin(t * 0.11)
        blue = hard(other["w"] - z - a * other["u"] + 0.5 * other["v"], 0.07)
        touch = np.minimum(loose, blue)
        rgb += (loose * free)[:, None] * c["violet"] + (blue * 0.55 * free)[:, None] * c["deep"]
        rgb += (touch * free)[:, None] * c["flare"]
    # Frames that share a light keep their colour instead of piling up to white
    rgb /= np.maximum(rgb.max(axis=1, keepdims=True), 1.0)
    rgb *= s.light

    # The drop: half the corridor is one solid block, and a beat later it's been slammed further
    if s.scene != st["scene"]:
        st["scene"], st["turned"] = s.scene, st["clock"]
    turn = st["clock"] - st["turned"] if storm and s.since > 8 else 9.0
    if s.since < 2:
        beat = int(s.since)
        near = hall["w"] * way > 0.12
        far = other["w"] * way > 0.12 if st["act"] >= 2 else hall["w"] * way < -0.12
        block = far if beat else near
        fade = 1.0 - 0.45 * (s.since % 1) ** 2
        rgb *= 0.0
        rgb[block] = c["pink" if st["act"] >= 2 else "lime"] * fade
        if st["act"] >= 2:                  # the other block bites into this one
            rgb[near & far] = c["lime"] * fade
            if beat:
                rgb[far & ~near] = c["lime"] * fade
                rgb[near & far] = c["pink"] * fade
    elif turn < 1:                          # round a corner: the new door, solid for a beat
        rgb[hall["w"] * way > 0.9] = c["pink" if second and s.scene % 2 else "lime"] * (1 - 0.6 * turn)

    # The hero: brackets on your door, and a frame thrown further than you can walk
    if h.note and st["clock"] - st["last"] > 0.22:
        st["thrown"] = st["thrown"][-4:] + [[0.0, 0.5 + 0.5 * h.level, h.pitch]]
        st["last"] = st["clock"]
    st["door"] = max(h.level if h.on else 0.0, st["door"] * np.exp(-beats / 0.25))
    loud = alive * s.hero_light * f.knob["throw"]
    w = hall["w"] * way
    glow = np.zeros(len(rgb), np.float32)
    reach = 0.12 + 0.55 * st["door"]
    bracket = (w > 0.9) & (hall["side"] > 1 - reach) | (w > 1 - 0.45 * reach) & (hall["side"] > 0.88)
    glow[bracket] = st["door"] ** 1.5
    for one in st["thrown"]:
        one[0] += beats / 0.9               # under a beat from one end to the other
        z = 1.0 - 2.1 * one[0] ** 0.8
        lit = hard(w - z, 0.17) * one[1]
        if z < -0.8:                        # it lands at the far end and shuts to the corners
            lit = lit * (hall["side"] > min(1.0, (-0.8 - z) / 0.3))
        np.maximum(glow, lit, out=glow)
    st["thrown"] = [one for one in st["thrown"] if one[0] < 1.05]
    glow *= loud * (s.since >= 1.8)        # the block is the first note of a drop
    rgb *= (1 - 0.85 * np.minimum(glow, 1))[:, None]
    rgb += glow[:, None] * c["orange"]
