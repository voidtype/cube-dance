"""A magnet is dragged about under the floor, and the cube is strewn with iron filings.

Every strip is cut into short filings. A real dipole field is worked out for each one: it only lights
if it lies along the field, and its hot head points at the pole. The deep bass is the hero and the
magnet's strength: each note tugs the magnet a step along under the floor and the filings around it
bristle, a hard-edged clump with a glowing rim. The intro is one corner of the floor stirring. In the
breakdown the magnet lets go, and loose filings tumble weightless, turning with the voice. The drop is
the magnet switched back on: everything that floated is yanked to the floor in one beat and the pile
stands up in spikes. Then the magnet rolls and its field lines open like ribs, then a second pole, cold
steel, takes the opposite roof corner and the two fight over the frame. The second
drop falls upwards: the magnet is on the roof and the spikes hang. After that it's off its leash and
hauls its clump through the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "12 - Flashmob - Need in Me", "artist": "", "bpm": 120, "seconds": 433}
SWATCHES = {"rust": "#8c0f04", "dull": "#d01c06", "hot": "#ff6a1c", "steel": "#5f86b8"}
KNOBS = {"pull": Knob(1.0, 0.5, 1.6), "filings": Knob(1.0, 0.2, 1.5)}
PADS = {"yank": Pad("fire", "hot"), "let go": Pad("hold", "steel")}
FLOOR = -1.5
# Where the magnet is dragged: corners and the middles of sides, never just round the ring
STOPS = np.array([[1, 1], [1, 0], [-1, -1], [0, -1], [1, -1], [0, 1], [-1, 1], [-1, 0]], np.float32) * 1.15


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
            "float": 0.0, "rib": 0.0, "yank": 99.0, "bar": 0.0, "glow": np.zeros(n, np.float32)}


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
    scene = s.scene % 3 if s.drops else -1
    late = s.drops >= 2
    goal = np.array([STOPS[v["stop"]][0], FLOOR, STOPS[v["stop"]][1]], np.float32)
    if late and scene != 2:  # off its leash
        goal[1] = (-1.3, 0.0, 1.3, 0.2)[v["stop"] % 4]
    if s.drops and s.drops % 2 == 0 and s.since < 8:
        goal[1] = -FLOOR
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
    far = r
    if scene == 2:  # the other pole, hanging from the roof corner opposite
        there = -v["at"] * np.array([1, 0.95, 1], np.float32)
        other, r2, _ = field(mid, there, -axis)
        pull = pull + other
        far, cold = np.minimum(r, r2), (r2 < r).astype(np.float32)
        # they take turns: the kick is one, the gap between is the other
        far = far + 0.45 * np.where(cold > 0, ear.thump, 1 - ear.thump)
        reach += 0.2
    size = np.sqrt(np.square(pull).sum(axis=1)) + 1e-6
    to = (pull * v["lie"]).sum(axis=1) / size  # -1 to 1: along the field, and which way round
    lies = np.abs(to) > 0.25 + 0.40 * grain
    clump = lies * (far < reach)
    rim = np.clip(1 - np.abs(far - reach) / 0.16, 0, 1) * (np.abs(to) > 0.3)
    lit = clump * (0.40 + 0.6 * power) * (0.6 + 0.4 * grain)
    hot = clump * np.clip(1.15 - far / max(reach, 0.1), 0, 1) * (0.35 + 0.75 * h.level) + (0.25 + 0.9 * v["tug"]) * rim

    if scene == 1:  # its field lines, opening outwards like ribs as it rolls
        v["rib"] += beats * (0.10 + 0.45 * v["tug"])
        rib = (np.log2(np.maximum(line, 0.05)) * 1.5 - v["rib"]) % 1.0
        rib = (rib < 0.24) * (line < 9)
        lit = 0.35 * lit + rib * (0.45 + 0.5 * h.level)
        hot = 0.5 * hot + rib * (0.75 * v["tug"])
    lit, hot = lit * grip, hot * grip

    # --- let go: weightless, each one tumbling, a few at a time ----------------------------------
    v["float"] += beats
    if loose > 0.01:
        turn = v["float"] * (0.06 + 0.10 * pace) + grain
        swim = np.array([np.sin(v["float"] * 0.11), np.cos(v["float"] * 0.07), np.cos(v["float"] * 0.11)], np.float32)
        near = np.abs(v["lie"] @ swim) / np.linalg.norm(swim)
        height = (0.25 * v["float"] * (0.3 + 0.7 * pace) * 0.2 + grain * 3) % 1.0
        band = np.abs((mid[:, 1] / 2.7 + 0.5) - height) < 0.20 + 0.18 * voice.level
        drift = np.clip(np.sin(2 * np.pi * turn) * 2.5 - 0.6, 0, 1) * band
        lit = lit + drift * loose * (0.65 + 0.5 * near) * alive
        hot = hot + drift * loose * near**2 * (0.25 + 0.9 * voice.level) * alive
        cold = np.maximum(cold, loose * (pace > 0.72))
        to = np.where(grip > 0.5, to, np.cos(2 * np.pi * turn * 0.5))

    # --- the yank: the roof comes down in a beat, then the pile rebounds as spikes ---------------
    y = v["yank"]
    if y < 8:
        high = -mid[:, 1] if s.drops and s.drops % 2 == 0 else mid[:, 1]  # every other drop falls up
        flat = np.hypot(mid[:, 0] - v["at"][0], mid[:, 2] - v["at"][2])
        if y < 1:
            front = 1.4 - 3.0 * y**1.7 - 0.25 * flat * (1 - y)  # it sags towards the magnet
            above = high - front
            fall = (above > 0) * (above < 0.55 + 0.5 * pace)
            lit, hot = 0.15 * lit + fall * 0.9, 0.1 * hot + (above > 0) * (above < 0.22) * 1.3
        else:
            tall = (0.5 + 2.1 * np.abs(np.sin(np.pi * (y - 1) / 2)) * np.exp(-(y - 1) / 5)) * (0.45 + 0.55 * pace)
            spike = (high + 1.32 < tall * np.clip(1.25 - flat / 3.4, 0, 1)) * (np.abs(v["lie"][:, 1]) > 0.5)
            fade = np.clip((8 - y) / 2, 0, 1)
            tip = np.abs(high + 1.32 - tall * np.clip(1.25 - flat / 3.4, 0, 1)) < 0.13
            lit = np.maximum(lit, spike * 0.75 * fade)
            hot = np.maximum(hot, tip * (np.abs(v["lie"][:, 1]) > 0.5) * fade)

    # Iron has some stick to it: it jumps to the magnet and lets go more slowly
    v["glow"] = np.maximum(lit, v["glow"] * np.exp(-beats / 0.22)).astype(np.float32)
    lit = v["glow"]

    # --- each filing is a needle: dark gap, dull body, hot head on the side of the pole ----------
    which, along = v["which"], v["along"]
    side = along * np.where(to >= 0, -1, 1)[which]
    body = (np.abs(along) < 0.9) * (0.45 + 0.55 * np.clip(0.5 + 0.7 * side, 0, 1))
    head = (np.abs(along) < 0.9) * np.clip(side * 2.2 + 0.2, 0, 1)
    ink = c["rust"] + (c["dull"] - c["rust"]) * np.clip(1.6 * lit, 0, 1)[:, None]
    ink = ink * (1 - cold[:, None]) + c["steel"] * cold[:, None]
    tip = c["hot"] * (1 - cold[:, None]) + np.array([0.75, 0.88, 1.0], np.float32) * cold[:, None]
    lamp = (lit * 1.9)[:, None] * ink
    fire = (np.clip(hot, 0, 1.3) * 1.15)[:, None] * tip
    rgb += (lamp[which] * body[:, None] + fire[which] * head[:, None]) * (k["filings"] * s.hero_light)
    f.light("yank", c["hot"], 0.3 + 0.7 * h.level)
