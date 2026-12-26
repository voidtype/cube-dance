"""A milk tooth, a cotton thread and a door handle. One pearl dot sits in soft pink gum in a low front
corner. A thread hangs from it, looping loosely across the floor and up to the handle of an open door, and each
word tugs it. Over the build it's pulled dead straight while the room dims to bruise blue.

The drop is the slam: the door swings across the whole cube on its hinge, the tooth is whipped along behind it,
and a hot red bead wells up in the gap. Every bass note is a fat tongue going back to poke it, from a different
side each time, and every snare slams the door again. Then the cube is a mouth, two jaws of milk teeth, and the
bass wobbles them loose one after another. The second drop starts in the mouth.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Innocence 2025", "artist": "NERO/Taiki Nulight", "bpm": 140, "seconds": 170}
SWATCHES = {"pearl": "#fff6ea", "gum": "#ff5f86", "blood": "#ff0812", "bruise": "#2b2fd0", "brass": "#ffb03a"}
KNOBS = {"tongue": Knob(1.0, 0.3, 1.4), "room": Knob(1.0, 0.0, 1.6)}
PADS = {"slam": Pad("fire", "pearl")}
GAP = 5                                         # the low front corner
JAWS = (((2, 3), (3, 7), (7, 6)), ((0, 1), (1, 5), (5, 4)))
TEETH = 5                                       # to an edge


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    # The slack thread: across the front of the floor, then up the next post to the handle
    parts = []
    for n, (a, b) in enumerate(((5, 1), (1, 3))):
        idx, along = cube.route(a, b)
        # where each strip sits across the width of the truss, 0 to 1
        wide = (y[idx] + 1.33) / 0.36 if n == 0 else (x[idx] + 1.33) / 0.36
        front = z[idx] > 1.2
        keep = front & (along < (1.0 if n == 0 else 0.5))
        parts.append((idx[keep], along[keep] + n, np.clip(wide[keep], 0, 1)))
    thread = [np.concatenate(v) for v in zip(*parts)]
    # The way the tooth flies: after the handle, right round to where the door shuts
    flight = [(cube.route(a, b)[0], cube.route(a, b)[1] + n) for n, (a, b) in enumerate(((5, 7), (7, 3), (3, 2), (2, 6), (6, 4)))]
    teeth = []
    for j, jaw in enumerate(JAWS):
        for n, (a, b) in enumerate(jaw):
            idx, along = cube.route(a, b)
            outer = np.maximum(np.abs(x[idx]), np.abs(z[idx])) > 1.2 if j else y[idx] < 1.2
            place = along * TEETH
            bite = (np.abs(place % 1.0 - 0.5) < 0.36) & outer
            teeth.append((idx[bite], (place[bite]).astype(int) + n * TEETH + j * 3 * TEETH))
    # Seen from its hinge in the back left corner, the open door is at 1 and the shut one at 0
    swing = np.arctan2(z + 1.3, x + 1.3) / (np.pi / 2)
    far = np.hypot(x + 1.3, z + 1.3)
    shut = np.flatnonzero((z < -1.2) & (np.maximum(np.abs(x), np.abs(y)) > 1.2))
    ajar = np.flatnonzero((x < -0.95) & (np.maximum(np.abs(z), np.abs(y)) > 1.31))
    gap = np.linalg.norm(cube.xyz - cube.corner_xyz[GAP], axis=1)
    knob = np.linalg.norm(cube.xyz - np.array([-1.3, 0.0, 1.3]), axis=1)
    return {"hero": Hero("bass", 45, 260), "voice": Hero("voice", 300, 1400), "score": Score(), "thread": thread,
            "flight": flight, "teeth": (np.concatenate([t[0] for t in teeth]), np.concatenate([t[1] for t in teeth])),
            "swing": swing.astype(np.float32), "far": far > 0.5, "shut": shut, "ajar": ajar, "gap": gap.astype(np.float32),
            "knob": np.flatnonzero(knob < 0.36), "near": np.flatnonzero(gap < 0.64), "tight": 0.0, "sway": 0.0,
            "tug": 9.0, "door": 99.0, "side": 0, "poke": 0.0, "loose": np.zeros(6 * TEETH, np.float32), "next": 0, "dim": 0.0}


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    voice = st["voice"].hear(f.audio, ear, dt, s.span)
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    pearl, gum, blood, bruise = c["pearl"], c["gum"], c["blood"], c["bruise"]
    if f.discontinuity:
        st["door"], st["tight"], st["tug"] = 99.0, 0.0, 9.0
        st["loose"][:] = 0

    def put(idx, colour, amount):
        some = np.flatnonzero(amount > 0.004)
        rgb[idx[some]] += np.outer(amount[some], colour).astype(np.float32)

    chorus = f.track is None or not f.track.phrase or f.track.phrase.kind == "chorus"
    raging = s.storm > (0.42 if chorus else 0.72) or s.since < 8
    since = ear.beats - s._began
    st["door"] += beats
    st["tug"] += beats * 1.6
    if s.drop or f.pad["slam"].pressed or raging and ear.snap and st["door"] > 1.7:
        st["door"] = 0.0
    big = s.since < 6
    door = st["door"]

    # the bass: which side the tongue comes from, and which tooth is loose
    if h.note:
        st["side"] = (st["side"] + 1) % 3
        st["next"] = (st["next"] + 7) % (6 * TEETH)
        st["loose"][st["next"]] = 1.0
    st["loose"] *= np.exp(-dt / (0.9 * s.span))
    level = h.level * alive
    st["poke"] += (level - st["poke"]) * (1 - np.exp(-dt / (0.04 if level > st["poke"] else 0.12)))
    poke = st["poke"]

    if raging:
        mouth = (s.scene + (s.drops % 2 == 0)) % 2 == 1 and s.since > 3
        if mouth:
            # two jaws of teeth. They bite in turn, and the loose ones go out and show red
            idx, number = st["teeth"]
            loose = st["loose"][number]
            upper = number < 3 * TEETH
            bite = np.where(upper, 0.24 + 0.36 * ear.thump, 0.24 + 0.36 * ear.crack)
            gone = loose > 0.25
            put(idx, pearl, bite * ~gone * alive * s.light)
            put(idx, blood, gone * (0.4 + 0.8 * loose) * alive * s.hero_light)
        else:
            # the gap, wet and red, and the tongue that can't leave it alone
            near = st["near"]
            gap = st["gap"][near]
            put(near, gum, ((gap < 0.60) & (gap > 0.34 + 0.12 * poke)) * 0.40 * alive * s.light)
            put(near, blood, (gap < 0.22 + 0.14 * poke) * (0.65 + 0.5 * poke) * alive * s.hero_light)
            start = GAP ^ (1, 4, 2)[st["side"]]
            idx, along = cube.route(start, GAP)
            tip = 0.14 + 0.70 * poke * min(1.2, k["tongue"])
            tongue = (along < tip) & (along > tip - 0.52)
            put(idx, gum * np.array([1.0, 0.62, 0.62], np.float32), tongue * (0.45 + 0.65 * poke) * alive * s.hero_light)
            put(idx, pearl, (tongue & (along > tip - 0.05)) * 0.35 * poke * alive)
    else:
        # before it comes out: gum, tooth, thread, handle
        goal = np.clip(1.15 - s.togo / 40, 0, 1) if s.togo < 90 else min(0.6, s.calm / 100)
        st["tight"] += (goal - st["tight"]) * (1 - np.exp(-beats / 1.5))
        tight = st["tight"]
        st["sway"] += way * beats * (0.10 + 0.12 * ear.rumble) * (1 - tight)
        if voice.note:
            st["tug"] = 0.0
        sung = voice.level * voice.shine
        near = st["near"]
        gap = st["gap"][near]
        put(near, gum, ((gap < 0.62) & (gap > 0.24)) * (0.36 + 0.22 * ear.thump) * alive * s.light)
        idx, along, wide = st["thread"]
        # Slack, it wanders over the width of the truss in loops. Tight, it's one line that hums.
        loop = 0.5 + 0.5 * np.sin(9.0 * along + 5 * st["sway"]) * np.cos(4.3 * along - 3 * st["sway"])
        line = loop * (1 - tight) + 0.97 * tight
        on = np.abs(wide - line) < 0.20 - 0.06 * tight
        on &= along > 0.06
        pull = np.abs(along - st["tug"]) < 0.12
        hum = 1 + 0.35 * tight * np.sin(40 * along + 12 * st["tug"])
        put(idx, pearl, on * (0.30 + 0.45 * tight + 0.7 * pull) * hum * alive * s.hero_light)
        # the door it's tied to, standing open, as blue as a bruise
        put(st["ajar"], bruise, np.full(len(st["ajar"]), (0.14 + 0.50 * tight + 0.18 * ear.rumble) * k["room"] * alive * s.light))
        put(st["knob"], c["brass"], np.full(len(st["knob"]), (0.35 + 0.5 * tight) * alive * s.hero_light))
        # the tooth itself, rocking in its socket
        put(near, pearl, (gap < 0.19 + 0.07 * sung) * (0.55 + 0.65 * sung) * alive * s.hero_light)

    # the slam: the door sweeps the frame from its hinge, and shuts with a bang
    if door < 3:
        power = (1.0 if big else 0.55) * alive * s.light
        shut = 1 - np.clip(door / 0.45, 0, 1) ** 1.6
        if door < 0.5:
            behind = st["swing"] - shut
            blade = st["far"] * ((behind > -0.03) & (behind < (0.34 if big else 0.10)))
            edge = st["far"] * (np.abs(behind) < 0.04)
            put(np.arange(cube.n), bruise, blade * 1.1 * power)
            put(np.arange(cube.n), pearl, edge * 1.0 * power)
        else:
            ring = np.exp(-(door - 0.5) / (0.7 if big else 0.35))
            put(st["shut"], bruise + 0.25 * pearl, np.full(len(st["shut"]), 1.2 * ring * power))
        # and the tooth goes after it on its thread, right across the roof
        at = 5 * np.clip(door / (2.4 if big else 1.5), 0, 1) ** 0.8
        for idx, along in st["flight"]:
            if along[0] > at + 0.1 or along[-1] < at - 1.3:
                continue
            put(idx, pearl, (np.abs(along - at) < 0.075) * 1.2 * alive * s.hero_light)
            put(idx[::2], pearl, ((along < at) & (along > at - 1.2))[::2] * 0.22 * power)
    f.light("slam", pearl, 0.3 + 0.7 * st["tight"])
