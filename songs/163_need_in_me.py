"""A magnet is dragged about under the floor, and the cube is strewn with iron filings.

Every strip is cut into short filings. A real dipole field is worked out for each one: it only lights
if it lies along the field, and its hot head points at the pole. The deep bass is the hero and the
magnet's strength: each note tugs the magnet a step along under the floor and the filings around it
bristle, a hard-edged clump with a glowing rim. The intro is one corner of the floor stirring. In the
breakdowns the magnet lets go: loose filings hang in the dark as one thin sheet of cold steel that tilts
with the voice, and later as a hollow ball. Each drop is the magnet switched back on, a white-hot block
of iron: the first crashes from the roof to the floor and stands up in spikes, the second falls upwards,
in the third two poles burst from opposite corners and go white where they cross, the fourth slams
sideways into a wall. In between, the magnet rolls and its field lines open like ribs, a steel pole
fights it for the frame, and every bass note throws a ring of iron that travels out along the truss.
The magnet is dragged to and fro under the front edge. Each kick makes the filings bristle white-orange at the tips
and each snare flips the poles, so every needle turns end for end. Before a drop its grip weakens and they drop away.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "12 - Flashmob - Need in Me", "artist": "", "bpm": 120, "seconds": 433}
SWATCHES = {"rust": "#8c0f04", "dull": "#d01c06", "hot": "#ff6a1c", "steel": "#5f86b8", "white": "#ffd2a0"}
KNOBS = {"pull": Knob(1.0, 0.5, 1.6), "filings": Knob(1.0, 0.2, 1.5)}
PADS = {"yank": Pad("fire", "hot"), "let go": Pad("hold", "steel")}
FLOOR = -1.5
# Where the magnet is dragged: about under the front, a jump at a time, never just from side to side
STOPS = np.array([[1, 1], [0, 1], [-1, 1], [0.3, 0.7], [-0.4, 1], [1, 0.8], [-1, 0.8], [0, 1.1]], np.float32) * 1.15
# What the magnet does, eight bars each, after every drop: 0 clump, 1 ribs, 2 two poles, 3 thrown rings
ACTS = ((0, 1, 2), (3, 0, 2, 1), (2, 3, 1, 0), (1, 3, 2, 0))


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    which, along, mid, lie = np.zeros(cube.n, int), np.zeros(cube.n, np.float32), [], []
    for run in cube.runs:
        p = xyz[run]
        pieces = max(1, round(len(p) / 10))
        for part in np.array_split(np.arange(run.start, run.stop), pieces):
            which[part] = len(mid)
            along[part] = np.linspace(-1, 1, len(part)) if len(part) > 1 else 0
            way = xyz[part[-1]] - xyz[part[0]]
            mid.append(xyz[part].mean(axis=0))
            lie.append(way / (np.linalg.norm(way) + 1e-6))
    n = len(mid)
    return {"hero": Hero("bass", 45, 200), "voice": Hero("voice", 280, 900), "score": Score(),
            "which": which, "along": along, "mid": np.array(mid, np.float32), "lie": np.array(lie, np.float32),
            "grain": cube.rng.random(n).astype(np.float32), "pace": cube.rng.random(n).astype(np.float32),
            "at": np.array([1.15, FLOOR, 1.15], np.float32), "stop": 0, "tug": 0.0, "roll": 0.0, "loose": 0.0,
            "float": 0.0, "rib": 0.0, "yank": 99.0, "bar": 0.0, "glow": np.zeros(n, np.float32), "flip": 1.0, "flipped": 9.0,
            "tilt": 0.0, "ring": 0, "from": np.zeros((4, 3), np.float32), "age": np.full(4, 99.0)}


def field(mid, at, axis):
    """Direction of a dipole's field at each filing, its strength as a distance, and its field line."""
    d = mid - at
    r = np.sqrt(np.square(d).sum(axis=1)) + 1e-3
    d = d / r[:, None]
    c = d @ axis
    b = 3 * c[:, None] * d - axis
    return b / r[:, None] ** 3, r, r / (1.02 - c * c)


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h, s = v["hero"], v["score"].follow(f, v["hero"])
    ear, dt = s.ear, f.dt
    voice = v["voice"].hear(f.audio, ear, dt, s.span)
    beats = dt / s.span
    if f.discontinuity:
        v.update(yank=99.0, loose=0.0, tug=0.0)
        v["age"][:] = 99
        v["glow"][:] = 0
    alive = min(1.0, 6 * f.energy)
    mid, grain, pace = v["mid"], v["grain"], v["pace"]

    if s.drop or f.pad["yank"].pressed:
        v["yank"] = 0.0
    v["yank"] = min(99.0, v["yank"] + beats)
    v["bar"] += beats
    let_go = max(float(s.drive < 0.5 and s.calm > 2 or h.since > 3 * s.span), f.pad["let go"].held)
    v["loose"] += (let_go - v["loose"]) * (1 - np.exp(-beats / (2.5 if let_go else 0.25)))
    loose = v["loose"]
    grip = 1 - loose

    # --- the magnet: a bass note drags it one tug nearer the next stop ----------------------
    v["tug"] *= np.exp(-beats / 0.35)
    if h.note:
        v["tug"] = 1.0
    if v["bar"] >= 4:
        v["bar"] %= 4
        v["stop"] = (v["stop"] + 1) % 8
    kind = max(0, s.drops - 1) % 4  # which way this drop falls
    acts = ACTS[kind]
    scene = acts[s.scene % len(acts)] if s.drops else -1
    late = s.drops >= 2
    goal = np.array([STOPS[v["stop"]][0], FLOOR, STOPS[v["stop"]][1]], np.float32)
    if late and scene != 2:  # off its leash
        goal[1] = (-1.3, 0.0, 1.3, 0.2)[v["stop"] % 4]
    if s.drops and s.since < 8:
        goal[:] = ((goal[0], FLOOR, goal[2]), (goal[0], -FLOOR, goal[2]), (1.2, -1.2, 1.2), (-1.5, 0, 1.2))[kind]
    v["at"] += (goal - v["at"]) * (1 - np.exp(-beats * (0.12 + 2.6 * v["tug"])))
    v["roll"] += beats * (np.pi / 8 if scene == 1 else np.pi / 32) * (0.4 + 1.2 * v["tug"])
    lean = v["roll"] if scene == 1 else 0.5 * np.sin(v["roll"])
    axis = np.array([np.sin(lean) * 0.8, np.cos(lean), np.sin(lean) * 0.6], np.float32)
    pull, r, line = field(mid, v["at"], axis)

    # --- how much each filing is taken by it --------------------------------------------------
    power = (0.5 + 0.5 * h.level) * alive
    act = min(3, s.opened // 32) if not s.drops else 3
    reach = (0.85 + 0.17 * act + (0.65 + 0.45 * s.storm) * h.level + 0.35 * v["tug"] + 0.25 * s.storm) * k["pull"]
    cold = np.zeros(len(mid), np.float32)
    kick = ear.thump * s.drive
    reach = (reach + 0.35 * kick + (0.20 if s.drops else 0.80) * s.drive) * (0.55 + 0.45 * float(np.clip(s.togo / 12, 0, 1)))
    v["flipped"] += beats
    if ear.snap and s.drive > 0.5 and v["flipped"] > 0.6:
        v["flip"], v["flipped"] = -v["flip"], 0.0
    far = r
    early = not s.drops and act >= 1 and s.drive > 0.5  # while the intro builds, a weaker one hangs there already
    if scene == 2 or early:  # the other pole, hanging from the front roof corner opposite
        there = v["at"] * np.array([-1, -0.95, 1], np.float32)
        other, r2, _ = field(mid, there, -axis)
        pull = pull + other
        far, second = np.minimum(r, r2), r2 < r
        cold = second * np.float32(not early)
        # they take turns: the kick is one, the gap between is the other
        far = far + 0.45 * np.where(second, ear.thump, 1 - ear.thump)
        reach -= 0.25 if late else 0.35 if early else 0.05
    size = np.sqrt(np.square(pull).sum(axis=1)) + 1e-6
    to = (pull * v["lie"]).sum(axis=1) / size  # -1 to 1: along the field, and which way round
    to = to * v["flip"]
    lies = np.abs(to) > 0.25 + 0.40 * grain
    clump = lies * (far < reach)
    rim = np.clip(1 - np.abs(far - reach) / 0.16, 0, 1) * (np.abs(to) > 0.3)
    lit = clump * (0.62 + 0.5 * power) * (0.6 + 0.4 * grain)
    hot = clump * np.clip(1.15 - far / max(reach, 0.1), 0, 1) * (0.35 + 0.75 * h.level) + (0.25 + 0.9 * v["tug"]) * rim + 0.45 * kick * clump

    if scene == 1:  # its field lines, opening outwards like ribs as it rolls
        v["rib"] += beats * (0.10 + 0.45 * v["tug"])
        rib = (np.log2(np.maximum(line, 0.05)) * 1.5 - v["rib"]) % 1.0
        rib = (rib < 0.24) * (line < 9)
        lit = 0.35 * lit + rib * (0.45 + 0.5 * h.level)
        hot = 0.5 * hot + rib * (0.75 * v["tug"])
    white = np.zeros(len(mid), np.float32)
    if scene == 2 and late:  # a white-hot seam where neither pole will give way
        white = 0.9 * (np.abs(r - r2) < 0.12 + 0.16 * v["tug"]) * (r < reach + 0.4) * (0.2 + 0.8 * h.level)
    v["age"] += beats
    if h.note:
        v["ring"] = (v["ring"] + 1) % 4
        v["from"][v["ring"]], v["age"][v["ring"]] = v["at"], 0.0
    if scene == 3:  # each note throws a ring of iron, one hot, one cold, white where they cross
        lit, hot = lit * (r < 1.35), hot * (r < 1.35)
        shells = []
        for origin, age in zip(v["from"], v["age"]):
            gap = np.sqrt(np.square(mid - origin).sum(axis=1)) - 0.5 - 1.35 * age
            shells.append((np.abs(gap) < 0.27) * (age < 2.1) * (1.0 - 0.25 * age))
        warm, steel = np.maximum(shells[0], shells[2]), np.maximum(shells[1], shells[3])
        lit, hot = np.maximum(lit, np.maximum(warm, steel)), np.maximum(hot, 0.8 * np.maximum(warm, steel))
        cold = np.where(steel > warm, 1.0, cold)
        white = np.minimum(warm, steel) * 1.2
    lit, hot, white = lit * grip, hot * grip, white * grip

    # --- let go: weightless, each one tumbling, a few at a time ----------------------------------
    v["float"] += beats
    if loose > 0.01:
        if voice.note:
            v["tilt"] += 0.35
        v["tilt"] += beats * 0.05
        turn = v["float"] * (0.06 + 0.10 * pace) + grain
        q = v["float"] * 0.04 + v["tilt"] * 0.5
        drift = np.array([np.sin(q), 0.9 * np.cos(q * 0.7), np.cos(q)], np.float32)
        # both are tilted and placed so that the front posts and beams always cut through them
        if s.drops % 2:  # one thin sheet of filings, hanging in the dark and tilting
            drift[2] *= 0.35
            drift /= np.linalg.norm(drift)
            gap = np.abs(mid @ drift - 0.35 * np.sin(v["float"] * 0.09))
        else:  # a hollow ball of them, breathing with the voice
            drift[2] = 0.7 + 0.3 * drift[2]
            gap = np.abs(np.sqrt(np.square(mid - 1.1 * drift).sum(axis=1)) - 1.45 - 0.25 * voice.level)
        hang = (gap < 0.17 + 0.05 * voice.level) * (0.55 + 0.45 * voice.level)
        stray = (pace > 0.93) * np.clip(np.sin(2 * np.pi * turn) * 3 - 1, 0, 1)  # a few still warm
        lit = lit + (hang + 0.8 * stray) * loose * alive
        hot = hot + (hang * (0.15 + 0.7 * voice.level) + 0.5 * stray) * loose * alive
        cold = np.maximum(cold, loose * (hang > 0))
        to = np.where(grip > 0.5, to, np.cos(2 * np.pi * turn * 0.5))

    # --- the yank: a white-hot block of iron crosses the cube in a beat, then rebounds as spikes ---
    y = v["yank"]
    if y < 8:
        lit, hot, white = (x * (0.0 if y < 1 else min(1.0, 0.25 * y)) for x in (lit, hot, white))
        fade = np.clip((8 - y) / 3, 0, 1)
        if kind == 2:  # two poles burst from opposite corners and pass through each other
            a = np.sqrt(np.square(mid - np.array([1.3, -1.3, 1.3], np.float32)).sum(axis=1))
            b = np.sqrt(np.square(mid - np.array([-1.3, 1.3, -1.3], np.float32)).sum(axis=1))
            size = 1.5 + 1.0 * y**1.5
            thick = 1.5 - 0.75 * min(y, 1.0)
            if y < 2:
                one, two = ((x < size) & (x > size - thick) for x in (a, b))
                lit, hot = np.maximum(lit, one | two), np.maximum(hot, 1.2 * (one | two))
                heat = 1.3 * (one & two) + 1.2 * (one ^ two) * (np.minimum(np.abs(a - size), np.abs(b - size)) < 0.45)
                white, cold = np.maximum(white, heat), np.where(two & ~one, 1.0, cold * ~one)
            else:  # they stay locked: a white seam where the two are equal
                seam = np.abs(a - b) < 0.75 * np.exp(-(y - 2) / 3)
                white = np.maximum(white, seam * fade * (0.45 + 0.55 * h.level))
        else:
            high = (mid[:, 1], -mid[:, 1], None, mid[:, 0])[kind]
            stands = np.abs(v["lie"][:, 0 if kind == 3 else 1]) > 0.5
            if y < 1:
                gap = high - (1.35 - 2.7 * y**2.2)
                white = np.maximum(white, (np.abs(gap) < 0.55) * 1.2)
                hot = np.maximum(hot, ((gap > 0.55) & (gap < 0.75 + 0.7 * pace) & stands) * 1.0)
            else:
                flat = np.sqrt(np.maximum(np.square(mid - v["at"]).sum(axis=1) - np.square(high + 1.5), 0))
                tall = (0.5 + 2.1 * np.abs(np.sin(np.pi * (y - 1) / 2)) * np.exp(-(y - 1) / 5)) * (0.45 + 0.55 * pace)
                tall = tall * np.clip(1.25 - flat / 3.4, 0, 1)
                white = np.maximum(white, (high < -1.05) * 1.1 * np.clip(2.5 - y, 0, 1))
                lit = np.maximum(lit, (high + 1.32 < tall) * stands * 0.75 * fade)
                hot = np.maximum(hot, (np.abs(high + 1.32 - tall) < 0.13) * stands * fade)

    # Iron has some stick to it: it jumps to the magnet and lets go more slowly. Loose or thrown, it's clean
    stick = 0.08 if loose > 0.5 or scene == 3 else 0.22
    v["glow"] = np.maximum(lit, v["glow"] * np.exp(-beats / stick)).astype(np.float32)
    lit = v["glow"]

    # --- each filing is a needle: dark gap, dull body, hot head on the side of the pole ----------
    which, along = v["which"], v["along"]
    side = along * np.where(to >= 0, -1, 1)[which]
    body = (np.abs(along) < 0.9) * (0.45 + 0.55 * np.clip(0.5 + 0.7 * side, 0, 1))
    head = (np.abs(along) < 0.9) * np.clip(side * 2.2 + 0.2, 0, 1)
    ink = c["rust"] + (c["dull"] - c["rust"]) * np.clip(1.6 * lit, 0, 1)[:, None]
    ink = ink * (1 - cold[:, None]) + c["steel"] * cold[:, None]
    tip = c["hot"] * (1 - cold[:, None]) + np.array([0.75, 0.88, 1.0], np.float32) * cold[:, None]
    lamp = (lit * 2.3)[:, None] * ink
    fire = (np.clip(hot, 0, 1.3) * 1.15)[:, None] * tip
    glare = np.clip(white, 0, 1.3)[:, None] * (c["white"] * (1 - 0.35 * cold[:, None]))
    # Before a drop it all goes black, the few filings on the magnet last
    dim = (s.light + (s.hero_light - s.light) * (r < 0.6))[:, None] * k["filings"]
    needle = lamp[which] * body[:, None] + fire[which] * head[:, None] + (glare[which] * (np.abs(along) < 0.9)[:, None])
    rgb += needle * dim[which]
    f.light("yank", c["hot"], 0.3 + 0.7 * h.level)
