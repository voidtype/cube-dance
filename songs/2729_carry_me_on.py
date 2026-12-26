"""A festival shrine carried through the streets on a hundred shoulders. A heavy gold body with a curled
roof line rides on vermilion poles across the front of the cube, never level, over a jostling crowd of
indigo and white along the ground, with paper lanterns strung overhead. The voice rings its bells: gold
spills out along the roof and down the posts. When the bearers tire it sinks to the ground. The drop is
the big shout: every arm goes straight and it's thrown to the roof, hangs, and is caught, again and again.
On the second drop a rival shrine comes down the street and the two crash together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Carry Me On - Radio Edit", "artist": "Brookes Brothers, Chrom3", "bpm": 175, "seconds": 213}
SWATCHES = {"gold": "#ffa50e", "vermilion": "#ff2408", "indigo": "#1c22d8", "cotton": "#e8ecff",
            "bell": "#fff0b0", "jade": "#00b878"}
KNOBS = {"heave": Knob(1.0, 0.2, 1.6), "crowd": Knob(1.0, 0.2, 1.3)}
PADS = {"throw": Pad("fire", "gold"), "bells": Pad("fire", "bell")}


def setup(cube):
    at = Place(cube)
    top, bottom = at.y > 0.72, at.y < -0.72
    side = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)  # how far along its own rail
    side = np.where(at.post, 0.0, side)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "side": side,
            "top": np.flatnonzero(top & (at.z > -0.7)), "floor": np.flatnonzero(bottom),
            "limb": np.flatnonzero((np.abs(at.x) > 0.72) & (np.abs(at.z) > 0.72)),
            "depth": np.where(at.z > 0.6, 1.0, np.where(at.z < -0.6, 0.5, 0.65)).astype(np.float32),
            # a bell runs out from the middle of the roof to its ends, then down the posts
            "spill": np.where(top, np.maximum(np.abs(at.x), 0), 2.0 - at.y).astype(np.float32),
            "curl": 0.22 * np.abs(at.x) ** 6, "height": -0.6, "rise": 0.0, "tilt": 0.0, "sway": 0.0,
            "foot": 0, "shuffle": 0.0, "bells": [], "swing": 0, "toss": 9.0, "crash": 0.0}


def shrine(rgb, st, c, height, tilt, body, pole, bright, glow, flip=1):
    """Gold house on red poles, with a dark gap of black lacquer under a thin curled roof."""
    at = st["at"]
    u = (at.y - height - tilt * at.x) * flip
    lit = st["depth"] * bright
    red = np.abs(u) < 0.10
    house = (u > 0.15) & (u < 0.50)
    roof = np.abs(u - 0.69 - st["curl"]) < 0.07
    # what the shrine covers can't be seen behind it
    rgb[(u > -0.13) & (u < 0.80 + st["curl"])] *= 0.12
    rgb += pole * (red * lit)[:, None]
    rgb += body * (house * lit * (0.62 + 0.38 * glow))[:, None]
    rgb += c["bell"] * (house * lit * 0.35 * glow)[:, None]
    rgb += body * (roof * lit * 0.95)[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["bells"], st["height"], st["rise"], st["tilt"], st["sway"] = [], -0.6, 0.0, 0.0, 0.0
        st["toss"], st["crash"] = 9.0, 0.0
    alive = min(1.0, 5 * f.energy)
    storm, second = s.storm > 0.4 and s.drops > 0, s.drops > 0 and s.drops % 2 == 0
    busy = max(s.drive, 1.0 if storm else 0.0)
    scene = s.scene % 4
    rival = storm and second and scene % 2 == 0
    st["toss"] += step
    if f.pad["throw"].pressed:
        st["toss"] = 0.0

    # --- The weight. Each kick is a shoulder under one end of the pole, the other end sags.
    if ear.kick:
        st["foot"] ^= 1
        st["sway"] += (1 if st["foot"] else -1) * 0.42 * k["heave"] * (0.35 + 0.65 * busy)
        st["shuffle"] += 0.5
    st["sway"] += step * (-5.0 * st["tilt"] - 1.3 * st["sway"])
    st["tilt"] = float(np.clip(st["tilt"] + step * st["sway"], -0.42, 0.42))
    lean = st["tilt"] + 0.10 * np.sin(s.since * 0.4 if s.since < 900 else f.t * 0.9)

    flying = 0.0
    if storm and not rival:
        # up in one beat, a weightless hang, and caught: a throw each bar, or a long one each two bars
        length = 8.0 if scene == 3 else 4.0
        p = s.since % length / length
        flying = float(np.sin(np.pi * p) ** 0.55)
        goal = -0.55 + 1.15 * flying
        if scene == 1:  # carried at a run, bouncing at chest height
            flying = 0.35
            goal = -0.15 + 0.28 * abs(np.sin(np.pi * s.since / 2))
        st["height"], lean = goal, lean * (1.15 - 0.8 * flying)
    else:
        tired = s.togo < 8 or s.drive < 0.5
        goal = -0.88 if tired else -0.30 + 0.16 * ear.thump
        st["height"] += (goal - st["height"]) * (1 - np.exp(-step / (2.5 if tired else 0.5)))
    if st["toss"] < 4:
        flying = float(np.sin(np.pi * st["toss"] / 4) ** 0.55)
        st["height"] = max(st["height"], -0.55 + 1.15 * flying)
    height = st["height"]

    # --- The street. Heads along the ground swap places on each kick.
    i = st["floor"]
    st["shuffle"] += step * 0.12 * busy
    lane = st["side"][i] * 4.5 + st["shuffle"]
    head = lane % 1 < (0.62 if busy > 0.5 else 0.32)
    white = np.floor(lane) % 3 == 0
    crowd = np.where(white[:, None], c["cotton"] * 0.75, c["indigo"])
    rgb[i] += crowd * (head * st["depth"][i] * alive * k["crowd"] * (0.42 + 0.35 * busy + 0.23 * ear.thump))[:, None]

    # Arms. They reach for the poles: bent and few when it's calm, all straight in a throw.
    i = st["limb"]
    under = height + lean * at.x[i] - 0.13
    reach = -1.0 + (under + 1.0) * (0.45 + 0.55 * max(flying, ear.thump * busy, busy * 0.6))
    raised = at.lane[i] < (0.25 + 0.5 * busy + 0.2 * flying)
    arm = (at.y[i] < reach) & raised
    sleeve = np.where((at.lane[i] * 37 % 1 < 0.35)[:, None], c["cotton"] * 0.7, c["indigo"])
    rgb[i] += sleeve * (arm * st["depth"][i] * alive * (0.30 + 0.45 * busy) * k["crowd"])[:, None]

    # --- Lanterns overhead, every other one, changing over on the snare
    if ear.snap or (busy < 0.5 and ear.beat and ear.beats % 4 == 0):
        st["swing"] ^= 1
    i = st["top"]
    cell = st["side"][i] * 3.5 + 0.5
    lamp = np.abs(cell % 1 - 0.5) < 0.30
    mine = np.floor(cell) % 2 == st["swing"]
    if scene == 1 and storm:  # running: the lanterns rush past
        lamp = (cell * 1.0 - s.since * 0.5) % 1 < 0.55
        mine = np.ones(len(i), bool)
    glow = np.where(mine, 0.35 + 0.35 * busy + 0.30 * ear.crack, 0.05)
    rgb[i] += c["vermilion"] * (lamp * glow * alive * st["depth"][i])[:, None]

    # --- The shrine
    ring = h.level * h.on
    bright = alive * (0.55 + 0.45 * busy)
    if rival:
        # Two shrines. They back away for a beat and crash together on the snare.
        p = (s.since + 1) % 2 / 2  # 0 at the crash
        apart = float(np.sin(np.pi * p) ** 0.7)
        if ear.snap:
            st["crash"] = 1.0
        shrine(rgb, st, c, -0.72 - 0.28 * apart, lean * 0.6, c["gold"], c["vermilion"], bright, ring)
        shrine(rgb, st, c, 0.80 + 0.22 * apart, -lean * 0.6, c["jade"], c["cotton"], bright, ring, flip=-1)
    else:
        shrine(rgb, st, c, height, lean, c["gold"], c["vermilion"], bright, max(ring, 0.8 * flying))
    st["crash"] *= np.exp(-step / 0.35)
    if st["crash"] > 0.04:
        hit = np.abs(at.y - 0.04) < 0.05 + 0.22 * (1 - st["crash"])
        rgb += c["bell"] * (hit * st["crash"] * st["depth"] * (at.grain < 0.7))[:, None]
    # Caught: the ground takes the weight
    if storm and not rival and scene != 1 and s.since > 1:
        land = float(np.exp(-(s.since % (8.0 if scene == 3 else 4.0)) / 0.5))
        rgb += c["cotton"] * ((at.y < -0.80) * land * 0.6 * st["depth"])[:, None]

    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- The bells, last: each sung note spills gold from the roof ridge to the street
    if h.note or f.pad["bells"].pressed:
        st["bells"] = st["bells"][-4:] + [0.0]
    st["bells"] = [b + step * 1.7 for b in st["bells"] if b < 3.2]
    for b in st["bells"]:
        gap = b - st["spill"]
        tail = np.clip(1 - gap / 0.42, 0, 1) * (gap > 0)
        rgb += (c["bell"] * 0.55 + c["gold"] * 0.45) * (tail * st["depth"] * s.hero_light * alive * 0.95)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
