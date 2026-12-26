"""A steel bar in a testing machine. Two ribbed jaws grip a dull pewter bar in the front post and haul a notch
further apart on every kick. The metal warms as it stretches, straw, bronze, purple, deep blue, slip lines crawl
outward along it, and a waist pinches in at the middle until one thin white-hot wire is holding, still holding.
The drop is the snap: both halves recoil to floor and roof and bounce, and the crack rings away along the rest
of the frame. Then the jaws close on the next bar: left and right in turn, then the rails pulled sideways, then
the whole cage at once. The voice is the strain in the waist."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Strength", "artist": "Ardalan, Erica Dee", "bpm": 126, "seconds": 299}
SWATCHES = {"pewter": "#7c8590", "hot": "#fff3d8", "crack": "#b8dcff"}
KNOBS = {"heat": Knob(1.0, 0.4, 1.4), "ring": Knob(1.0, 0, 1.5)}
PADS = {"snap": Pad("fire", "hot"), "strain": Pad("hold", "crack")}

# The temper colours of steel, cold to hot
STOPS = np.array([[0.30, 0.34, 0.40], [0.95, 0.66, 0.22], [1.0, 0.33, 0.04], [0.62, 0.07, 0.72], [0.05, 0.13, 1.0]])
TEMPER = np.stack([np.interp(np.linspace(0, 1, 128), np.linspace(0, 1, 5), STOPS[:, j]) for j in range(3)], 1).astype(np.float32)
# Edges: posts 0 front right, 2 front left, 4 back right, 6 back left; rails 1 floor and 10 roof at the front
POSTS, FRONT_RAILS, SIDE_RAILS, ALL_RAILS = [0, 2, 4, 6], [1, 10], [3, 7, 9, 11], [1, 3, 5, 7, 8, 9, 10, 11]
CYCLE = 8  # beats from one snap of a bar to its next


def setup(cube):
    at = Place(cube)
    e = at.edge
    kind = np.select([np.isin(e, POSTS), np.isin(e, (1, 5, 8, 10))], [0, 1], 2)  # runs along y, x or z
    xyz = np.stack((at.x, at.y, at.z), 1)
    u = xyz[np.arange(cube.n), np.array([1, 0, 2])[kind]]
    # The four pipes of each truss, ranked: 0 is the one nearest the crowd and the outside, and is the last to go
    other = np.array([[0, 2], [2, 1], [0, 1]])[kind]
    a, b = (np.abs(xyz[np.arange(cube.n), other[:, j]]) > 0.86 for j in (0, 1))
    rank = 3 - 2 * b.astype(int) - a.astype(int)
    # How far each light is, along the frame, from the middle of each bar
    bits = np.arange(8)
    ham = np.array([[bin(i ^ j).count("1") for j in bits] for i in bits])
    dist = np.zeros((12, cube.n), np.float32)
    for k in range(12):
        there = cube.xyz[e == k].mean(axis=0)
        near = np.argsort(np.linalg.norm(cube.corner_xyz - there, axis=1))[:2]
        to = 0.5 + ham[near].min(axis=0)  # in edges, to each corner
        dist[k] = (at.gaps + to).min(axis=1)
        dist[k][e == k] = np.abs(u[e == k]) / 2
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "e": e, "u": u.astype(np.float32),
            "au": np.abs(u).astype(np.float32), "rank": rank, "dist": dist,
            "front": (0.45 + 0.55 * np.clip(at.z + 0.5, 0, 1)).astype(np.float32),
            "count": np.zeros(12, int), "since": np.full(12, 99.0), "pull": np.zeros(12), "show": np.zeros(12),
            "rings": [], "run": 0.0, "thump": 0.0, "clap": 0.0, "scene": -1, "n": 0, "creep": 0.0}


def bars(q):
    """Which edges have a bar in the machine, and how bright each one is."""
    on = np.zeros(12)
    if q.storm > 0.45 or q.since < 20:
        scene = (q.scene + 2 * (q.drops >= 2)) % 4
        if scene == 0:
            on[[0, 2]], on[[4, 6]] = 1.0, 0.7
        elif scene == 1:
            on[FRONT_RAILS], on[SIDE_RAILS] = 1.0, 0.75
        elif scene == 2:
            on[POSTS] = 1.0
            on[FRONT_RAILS] = 1.0
        else:
            on[[0, 2]], on[FRONT_RAILS], on[SIDE_RAILS] = 1.0, 1.0, 0.45
        return on, scene
    act = q.opened // 32 if not q.drops else 2
    on[2] = 1.0
    if act >= 1 and q.drive > 0.4:
        on[0] = 1.0
    if act >= 2 and q.drive > 0.4:
        on[[4, 6]] = 0.6
    return on, -1


def snap(s, which):
    s["since"][which] = 0.0
    s["rings"] = (s["rings"] + [[0.0, k] for k in which[:2]])[-4:]


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    q = s["score"].follow(f, s["hero"])
    ear, hero, beats = q.ear, s["hero"], f.dt / q.span
    if f.discontinuity:
        s["rings"], s["scene"], s["creep"] = [], -1, 0.0
        s["since"][:], s["count"][:], s["pull"][:], s["show"][:] = 99.0, 0, 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    e, au, rank, front = s["e"], s["au"], s["rank"], s["front"]
    on, scene = bars(q)
    storming = scene >= 0
    s["since"] += beats
    for ring in s["rings"]:
        ring[0] += beats
    s["rings"] = [r for r in s["rings"] if r[0] < 2.6]
    s["thump"] *= np.exp(-beats / 0.35)
    s["clap"] *= np.exp(-beats / 0.35)
    s["run"] += beats * (0.25 + 0.7 * ear.rumble)

    # --- the machine: a notch a beat ------------------------------------------------------
    if q.drop or f.pad["snap"].pressed:
        snap(s, [2, 0, 4, 6] if scene != 2 else [2, 0, 4, 6, 1, 10])
        s["count"][:] = 0
        if scene != 2:
            s["count"][[0, 6]] = CYCLE // 2  # from here on left and right take turns
        s["scene"] = scene
    elif scene != s["scene"]:
        s["scene"] = scene
        s["count"][:] = 0
        if storming and scene in (0, 1):
            s["count"][[0, 6, 10, 3, 7]] = CYCLE // 2
    if ear.beat:
        s["thump"] = 1.0
        s["n"] += 1
        if storming:
            s["count"] += 1
            done = np.flatnonzero((s["count"] >= CYCLE) & (on > 0))
            s["count"][s["count"] >= CYCLE] = 0
            if len(done):
                snap(s, list(done[:2]) if len(done) > 2 else list(done))
                s["since"][done] = 0.0
        elif q.drive > 0.4:
            s["creep"] = s["creep"] + 1 / 24 if s["creep"] < 0.98 else 0.15  # the grip slips, and it starts again
    if ear.snap:
        s["clap"] = 1.0
    calm = 1 - q.drive
    if storming:
        want = np.clip((s["count"] - 1.0) / (CYCLE - 2.5), 0, 1)
        s["creep"] = 0.0
    else:
        if q.drive < 0.4:
            s["creep"] += (min(1.0, 0.35 + q.calm / 48 + ear.lift * 0.5) - s["creep"]) * (1 - np.exp(-beats / 2))
        want = np.full(12, s["creep"])
    want = np.where(s["since"] < 1.6, 0.0, want)
    s["pull"] += (want - s["pull"]) * (1 - np.exp(-beats / 0.10))
    s["show"] += (on - s["show"]) * (1 - np.exp(-beats / 0.12))
    pull = np.clip(s["pull"] + 0.03 * s["thump"] + 0.12 * f.pad["strain"].held, 0, 1)
    half = 0.40 + 0.46 * pull          # half the length of the bar
    broken = s["since"] < 1.6

    P, H, B, W = pull[e], half[e], broken[e], s["show"][e] * front

    # --- the bar ----------------------------------------------------------------------------
    waist = np.clip((P - 0.35) / 0.65, 0, 1)
    pinch = np.clip(1 - au / (0.10 + 0.34 * waist), 0, 1) * waist
    solid = (au < H) & (rank <= 3.4 - 4.2 * pinch) & ~B
    slip = ((au * 3.2 + 0.13 * rank - s["run"]) % 1.0 < 0.72)
    warm = np.clip(P * 1.05 * (1 - 0.40 * au / np.maximum(H, 0.1)) * k["heat"], 0, 1)
    body = solid * W * (0.40 + 0.60 * slip) * (0.66 + 0.24 * s["thump"] * q.drive + 0.25 * P)
    rgb += TEMPER[(warm * 127).astype(int)] * (body * alive)[:, None]

    # --- the jaws: ribbed blocks with a hard dark line where they bite -------------------------
    jaw = (au > H + 0.03) & (au < H + 0.30) & ~B
    teeth = (((au - H) * 11) % 1.0 < 0.62)
    rgb += c["pewter"] * (jaw * teeth * W * (0.45 + 0.75 * s["thump"] * q.drive) * alive)[:, None]

    # The gauge: the front edges with no bar in them read the load, from the corners in
    load = float((pull * on).max()) if on.any() else 0.0
    spare = (on[e] < 0.1) & ((e == 1) | (e == 10) | ((e == 0) | (e == 2)) & storming)
    tick = ((s["u"] * 5) % 1.0 < 0.55) & (1 - au < 0.12 + 0.88 * load)
    rgb += TEMPER[int(min(1.0, load * 0.6) * 127)] * (spare * tick * (0.40 + 0.35 * s["clap"]) * alive * (1 - 0.6 * calm))[:, None]

    # --- the snap: two halves fly to the ends, overshoot and bounce --------------------------------
    if broken.any():
        t = s["since"]
        gap = np.clip(0.74 * (1 - np.exp(-t / 0.28) * np.cos(5.2 * t)), 0.02, 0.97)
        G, T = gap[e], t[e]
        jag = G + 0.05 * ((rank % 2) - 0.5)
        stub = B & (au > jag)
        cool = np.clip(1.0 - T * 0.45, 0, 1)
        rgb += TEMPER[(cool * 127).astype(int)] * (stub * W * (0.75 + 0.2 * np.exp(-T)) * alive)[:, None]
        lip = B & (np.abs(au - jag - 0.05) < 0.09)
        rgb += c["hot"] * (lip * W * 1.3 * np.exp(-T / 0.9) * alive)[:, None]
    for age, bar in s["rings"]:
        d = s["dist"][bar]
        front_ = 0.12 + 1.35 * age
        crack = (np.abs(d - front_) < 0.11) * 1.0 + 0.5 * (np.abs(d - front_ + 0.38) < 0.07) + 0.3 * (np.abs(d - front_ + 0.65) < 0.05)
        rgb += c["crack"] * (crack * (e != bar) * np.exp(-age / 1.3) * k["ring"] * 0.95 * alive)[:, None]

    rgb *= q.light

    # --- the voice: the white-hot wire in the waist ---------------------------------------------
    strain = hero.shine * (0.35 + 0.65 * hero.level)
    hold = max(strain, 0.8 * calm * min(1.0, load), float(f.pad["strain"].held))
    reach = 0.07 + 0.24 * hero.level + 0.05 * calm * np.sin(2 * np.pi * s["run"] * 3)
    wire = (au < reach) & ~B & (s["show"][e] > 0.3) & (rank <= (1 if storming else 2))
    rgb *= (1 - 0.7 * ((au < reach + 0.06) & ~wire & ~B) * strain)[:, None]
    rgb += c["hot"] * (wire * front * hold * 1.15 * alive * q.hero_light)[:, None]
