"""A ball of sardines, and the one fish that won't join in.

Hundreds of steel-blue slivers stream round the frame as a single body with a clean edge, leaning from side to
side. On the snare every flank catches the light at the same instant. One red fish swims the front square the
other way, and the school parts to let it by; it darts on the bass. Before a drop the ball packs tight and low.
The drop is a charge: something huge and dark goes straight through, pushing a white bow wave and leaving a hole.
When the ball closes, the red one has turned blue and swims with the rest, until it can't any more. After
later drops it's the whole school that turns red, and the loner that stays blue.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Conformity", "artist": "InsideInfo", "bpm": 173.0, "seconds": 274}
SWATCHES = {"steel": "#2f7bd0", "silver": "#dcf2ff", "red": "#ff1626", "deep": "#0a2c6e", "blood": "#c01028"}
KNOBS = {"school": Knob(1.0, 0.3, 1.5), "speed": Knob(1.0, 0.2, 2.0)}
PADS = {"charge": Pad("fire", "silver")}
LAP, CELL = 9.6, 0.27     # metres round a square, metres from one fish to the next


def ring(a, b):
    """Metres round a square, by the nearest side."""
    a, b = a / 1.2, b / 1.2
    return (1.2 * (np.select([b < -np.abs(a), a >= np.abs(b), b >= np.abs(a)], [a + 1, 3 + b, 5 - a], 7 - b) % 8)).astype(np.float32)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    lane = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        lane[part] = i % 64
    front = np.flatnonzero(z > 0.95)
    return {"hero": Hero("bass"), "score": Score(), "xyz": xyz, "lane": lane,
            "stream": ((ring(x, z) + 0.9 * y) / CELL + cube.rng.random(64)[lane]).astype(np.float32),
            "fish": cube.rng.random((64, 512)).astype(np.float32), "front": front, "u": ring(x, y)[front],
            "near": np.where(z > 0.95, 1.0, 0.72).astype(np.float32),
            "swim": 0.0, "lean": 0.0, "flash": 0.0, "wait": 9.0, "alone": 6.0, "dart": 0.0,
            "charge": 99.0, "way": 1, "axis": 0, "same": 0.0, "turned": 0.0}


def render(f, rgb):
    s_, k, c, h = f.state, f.knob, f.colour, f.state["hero"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        s_.update(charge=99.0, same=0.0, turned=0.0)

    # --- the flash: all of them at once, on the backbeat only
    s_["wait"] += beats
    if ear.snap and s_["wait"] > 1.6:
        s_["flash"], s_["wait"] = 1.0, 0.0
    s_["flash"] *= np.exp(-beats / 0.55)
    flash = s_["flash"] * (0.35 + 0.65 * s.drive)
    s_["charge"] += beats
    if s.drop or f.pad["charge"].pressed:
        s_.update(charge=0.0, way=1, axis=0)
    elif ear.beat and s.drive > 0.6 and s.since < 990 and s.since > 12 and ear.beats % 16 == 0 and s_["charge"] > 14:
        s_.update(charge=0.0, way=-s_["way"], axis=int(s.drops > 1 and s_["way"] > 0))   # it comes back
    charge = s_["charge"]

    # --- who is which colour. Just after a drop everybody is the same
    joined = 3.5 < s.since < 34 and s.drops % 2 == 1
    flipped = s.drops > 0 and s.drops % 2 == 0 and s.since > 1.5 and s.drive > 0.4
    s_["same"] += (joined - s_["same"]) * (1 - np.exp(-beats / 0.8))
    s_["turned"] += (flipped - s_["turned"]) * (1 - np.exp(-beats / 0.8))
    same, turned = s_["same"], s_["turned"]

    # --- the ball: round, off centre, with a clean edge. It packs down tight before a drop
    s_["lean"] += beats * (0.35 + 0.65 * s.drive)
    tight = np.clip((12 - s.togo) / 10, 0, 1)
    a = np.pi * s_["lean"] / 8
    at = np.array([0.85 * np.sin(a), 0.45 * np.sin(1.5 * a), 0.75]) * (1 - tight) + np.array([0.0, -1.25, 1.15]) * tight
    r = (1.95 + 0.18 * ear.thump * s.drive) * (1 - tight) + 0.80 * tight
    off = s_["xyz"] - at.astype(np.float32)
    ball = np.clip((r - np.sqrt(np.einsum("ij,ij->i", off, off))) * 14, 0, 1)
    burst = np.exp(-charge / 2.5) if charge < 12 else 0.0
    if charge < 8:  # scattered: the edge is blown outwards, then closes
        ball = np.maximum(ball, np.clip(1.3 - charge / 5, 0, 1))
    hole = bow = None
    if charge < 5:
        # The charge. A slab of nothing goes from wall to wall in three beats
        nose = (-1.5 + 1.15 * charge) * s_["way"]
        d = (s_["xyz"][:, s_["axis"]] - nose) * s_["way"]          # ahead is positive
        hole = (d < 0) & (d > -1.0 * min(1.0, 0.45 + charge / 2))
        bow = np.clip(1.5 - np.abs(d - 0.14) / 0.14, 0, 1)

    # --- the slivers
    s_["swim"] = (s_["swim"] + beats * k["speed"] * (1.1 + 2.6 * s.drive + 1.5 * ear.thump * s.drive + 3 * burst) * (alive > 0.05)) % 512
    place = s_["stream"] - s_["swim"]
    cell = np.floor(place)
    part = place - cell
    luck = s_["fish"][s_["lane"], cell.astype(int) % 512]
    many = 0.66 + 0.10 * s.drive + 0.22 * burst + 0.15 * tight
    fish = (luck < many) * (part < 0.72) * (0.55 + 0.45 * np.clip(part * 2.2, 0, 1)) * ball
    lit = (0.42 + 0.14 * s.drive + 0.20 * ear.thump * s.drive) * (1 - 0.25 * tight)
    body = c["steel"] + (c["blood"] - c["steel"]) * turned
    shine = float(np.clip(0.85 * flash + 0.55 * burst, 0, 1))
    if s.drive < 0.5:  # with no drums a slow glance of light rolls over them instead
        glance = np.clip(1 - np.abs(off[:, 0] - 1.6 * np.sin(np.pi * s_["lean"] / 3)) / 0.35, 0, 1) * (1 - s.drive)
        fish = fish * (1 + 0.9 * glance)
    bright = (fish * s_["near"] * (lit + 0.75 * shine) * k["school"] * alive).astype(np.float32)
    rgb += (body + (c["silver"] - body) * (0.8 * shine))[None, :] * bright[:, None]
    if hole is not None:
        rgb[hole] = 0.0
        rgb += c["silver"] * (bow * 1.05 * alive * s_["near"])[:, None]
    rgb *= s.light

    # --- the one that won't. It darts on the bass, and swims with them only while it's blue
    if h.note:
        s_["dart"] = 1.0
    s_["dart"] *= np.exp(-beats / 0.5)
    s_["alone"] = (s_["alone"] + (2 * same - 1) * beats * k["speed"] * (0.22 + 0.30 * s.drive + 0.75 * s_["dart"])) % LAP
    way = -1 if same < 0.5 else 1
    gap = ((s_["u"] - s_["alone"] + LAP / 2) % LAP - LAP / 2) * way    # ahead is positive
    front, long = s_["front"], 1.05 + 0.45 * s_["dart"]
    clear = (gap < 0.40) & (gap > -long - 0.30)
    rgb[front[clear]] *= 0.04 + 0.7 * same
    v = -gap / long                                                    # 0 at the nose, 1 at the tail
    fin = np.where((v > 0.74) & (v < 0.84), 0.0, 1.0)                  # a notch before the tail
    shape = ((v > -0.10) & (v < 1)) * fin * (1.0 - 0.45 * np.clip(v, 0, 1))
    own = c["red"] + (c["steel"] * 1.15 - c["red"]) * max(same, turned)
    eye = (np.abs(v) < 0.09)[:, None]
    rgb[front] = np.maximum(rgb[front], (np.where(eye, c["silver"], own) * shape[:, None]) * (alive * s.hero_light * (0.9 + 0.3 * s_["dart"])))
    f.light("charge", c["red"], 0.3 + 0.7 * flash)
