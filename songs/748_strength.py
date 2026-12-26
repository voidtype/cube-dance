"""One rep, as heavy as it gets. A steel bar with brick-red plates lies along the floor of the cube, shaking.
Each bass note is the lifter taking the strain: the bar goes white where the hands are, bows, and leaves the
floor from the middle outwards, while dark red muscle flexes in the lacing of the corners. In the breakdown it
creeps to the knees and sticks there. The drop locks it out overhead in chalk white with its ends still
whipping, holds it, then lets it fall: the plates hit the floor on the beat and the jolt climbs the posts.
Later sets differ: two lifters turn about on seesaw reps, plates are racked up the posts one a beat, and from the second
drop there is one giant barbell whose turning plates are as tall as the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8 - Strength", "artist": "Ardalan", "bpm": 126.0, "seconds": 299}
SWATCHES = {"brick": "#e8260a", "blood": "#6e0410", "chalk": "#fff2dc", "steel": "#8fb4e0", "rust": "#ff6a1c"}
KNOBS = {"weight": Knob(1.0, 0.6, 1.5), "strain": Knob(1.0, 0, 1.5)}
PADS = {"slam": Pad("fire", "chalk"), "lock out": Pad("hold", "brick")}
FLOOR, KNEE, TOP = -0.95, -0.34, 0.95


def setup(cube):
    g = Place(cube)
    for name, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            setattr(g, name, v.astype(np.float32))
    flex = np.zeros(cube.n, bool)
    flex[np.flatnonzero(cube.diagonals)] = True
    # Four plates: one at each end of a bar along the front and one along the back
    ends = [(np.abs(g.x) > 0.8) & (g.z * s > 0) for s in (-1, 1)]
    return {"hero": Hero("bass"), "score": Score(), "at": g, "flex": flex, "ends": ends,
            "side": [g.z * s > 0.8 for s in (-1, 1)], "face": np.abs(g.x) > 0.8,
            "lift": np.array([FLOOR, FLOOR]), "speed": np.zeros(2), "strain": 0.0, "creep": 0.0,
            "whip": 0.0, "whip_v": 0.0, "jolt": [9.0, 9.0], "hit": 0.0, "roll": 0.0, "rack": 0, "clock": 0.0}


def rep(p):
    """Where the bar is through an eight-beat rep that starts locked out: hold, fall, lie, heave."""
    p = p % 8
    if p < 3:
        return TOP
    if p < 4:
        return TOP + (FLOOR - TOP) * (p - 3) ** 2.2
    if p < 5.5:
        return FLOOR + 0.22 * max(0.0, 1 - (2 * (p - 4) / 0.8 - 1) ** 2) * (p < 4.8)
    if p < 7:
        return FLOOR + (KNEE - FLOOR) * ((p - 5.5) / 1.5) ** 1.5
    return KNEE + (TOP - KNEE) * (p - 7) ** 2


def plate(g, y, zc, r, roll, where):
    """A disc on the end of the bar: a bright rim, a darker body and three cuts so its turning shows."""
    u, v = g.z - zc, g.y - y
    d = np.hypot(u, v)
    rim = np.clip(1.5 - np.abs(d - r + 0.05) / 0.04, 0, 1)
    ang = (np.arctan2(v, u) / (2 * np.pi) * 3 + roll) % 1.0
    body = (d < r - 0.09) * (0.18 + 0.62 * (np.abs(ang - 0.5) < 0.34))
    return rim * where, body * where


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["creep"], st["jolt"], st["hit"], st["rack"] = 0.0, [9.0, 9.0], 0.0, 0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["strain"] += (h.level * h.on - st["strain"]) * (1 - np.exp(-beats / (0.08 if h.on else 0.5)))
    strain = st["strain"] * k["strain"]
    lifting = s.storm > 0.5 and s.since < 900
    scene = s.scene % 4 if lifting else 0
    giant = lifting and s.drops >= 2 and scene in (0, 2)
    p = s.since
    was = st["lift"].copy()

    # --- how high each bar is
    if f.pad["lock out"].held:
        goal = np.array([TOP, TOP])
        st["lift"] = st["lift"] + (goal - st["lift"]) * (1 - np.exp(-beats / 0.2))
    elif lifting:
        if scene == 1:
            goal = np.array([rep(p), rep(p + 4)])       # two lifters, turn about
        elif scene == 2 and not giant:
            goal = np.array([FLOOR, FLOOR]) + 0.10 * strain
        else:
            goal = np.array([rep(p), rep(p)])
        st["lift"] = goal if s.since > 0.4 or scene else np.array([TOP, TOP])
        st["creep"] = 0.0
    else:
        # Resting on the floor, or a slow pull that sticks at the knees
        pull = s.calm > 4 or s.togo < 40 or ear.rumble < 0.2 and f.energy > 0.05
        if pull:
            st["creep"] = min(1.0, st["creep"] + beats * (0.018 + 0.03 * strain))
        else:
            st["creep"] *= np.exp(-beats / 1.5)
        to = FLOOR + (KNEE - FLOOR) * st["creep"] + 0.13 * strain * (0.4 + st["creep"])
        st["lift"] = st["lift"] + (np.array([to, to]) - st["lift"]) * (1 - np.exp(-beats / 0.15))
    fell = [bool(a > FLOOR + 0.12 and b <= FLOOR + 0.12 and lifting) for a, b in zip(was, st["lift"])]
    if s.drop:
        st["whip_v"] = 9.0
    for i in (0, 1):
        st["jolt"][i] = 0.0 if fell[i] or f.pad["slam"].pressed else st["jolt"][i] + beats
        if fell[i]:
            st["hit"] = 1.0
    st["hit"] *= np.exp(-beats / 0.5)
    move = float(np.abs(st["lift"] - was).max())
    # The ends lag behind the hands and whip when the bar stops
    for _ in range(3):
        st["whip_v"] += (-60 * st["whip"] - 3.0 * st["whip_v"] - 260 * float((st["lift"] - was).mean())) * min(beats, 0.2) / 3
        st["whip"] = float(np.clip(st["whip"] + st["whip_v"] * min(beats, 0.2) / 3, -0.3, 0.3))
    st["roll"] += beats * (0.04 + 0.35 * giant + 0.15 * strain) * (-1 if f.reverse else 1) + move * 0.4
    shake = (0.012 + 0.035 * strain * (not lifting)) * np.sin(f.t * 47) * (strain > 0.1)

    # --- muscle: the corner lacing flexes with the bass, down where the load is
    low = np.clip(1.1 - np.abs(g.y - st["lift"].mean()) / 1.1, 0, 1)
    fibre = 0.45 + 0.55 * np.sin(26 * g.arm - 5 * st["clock"]) ** 2
    rgb += c["blood"] * (st["flex"] * low * fibre * alive * (0.10 + 1.0 * strain))[:, None]

    # --- the plates
    red = c["brick"] + (c["chalk"] - c["brick"]) * (0.55 * st["hit"])
    load = alive * (0.40 + 0.25 * s.drive * ear.thump + 0.45 * s.storm + 0.25 * strain)
    r = (0.50 + 0.24 * s.storm * (s.since < 900)) * k["weight"]
    if scene == 2 and not giant:
        # Racking up: one plate more on every post on each beat, a crash and strip every sixteen
        if ear.beat:
            st["rack"] += 1
        n = st["rack"] % 8 + 1
        row = (g.y + 1) * 4
        slot = np.floor(row).astype(int)
        gap = np.abs(row % 1 - 0.5) < 0.36
        up = g.post | f.cube.corners
        pair = np.where(g.x * g.z > 0, n, max(1, n - 4) if st["rack"] % 16 < 8 else 9 - n)
        on = (slot < pair) & gap & up & (np.abs(g.x) > 0.8) & (np.abs(g.z) > 0.8)
        newest = on & (slot == pair - 1)
        tone = np.where((slot % 3 == 2)[:, None], c["rust"], c["brick"])
        rgb += tone * (on * (0.34 + 0.16 * ear.thump))[:, None]
        rgb += c["chalk"] * (newest * (0.25 + 0.75 * ear.thump))[:, None]
    elif giant:
        y = st["lift"][0] * 0.8 + st["whip"] * 0.3
        rim, body = plate(g, y, 0.0, 1.22 + 0.04 * ear.thump, st["roll"], st["face"])
        rgb += red * ((rim * 1.0 + body * 0.75) * load)[:, None]
        rgb += c["rust"] * (rim * 0.5 * ear.thump)[:, None]
    else:
        for i, sgn in enumerate((-1, 1)):
            y = st["lift"][i] + st["whip"] + shake
            rim, body = plate(g, y, sgn * 0.97, r + 0.03 * ear.thump * s.drive, st["roll"] * sgn, st["ends"][i])
            dark = 0.30 if not lifting and i == 0 and s.opened < 32 and s.calm < 4 else 1.0  # one lifter first
            rgb += red * ((rim + body) * load * dark)[:, None]

    # --- slam: a jolt up the posts and chalk dust coming down after it
    for i in (0, 1):
        j = st["jolt"][i]
        if j < 3 and (i == 0 or st["jolt"][0] != j or not giant):
            mine = g.z * (i * 2 - 1) > 0 if not giant else np.ones(g.n, bool)
            front = -1 + 2.6 * j ** 0.7
            wave = np.clip(1.4 - np.abs(g.y - front) / 0.10, 0, 1) * np.exp(-j / 1.0)
            floor = (g.y < -0.86) * np.exp(-j / 0.22)
            dust = (g.grain > 0.90) * (g.y < front) * (g.y > front - 1.5) * np.exp(-j / 0.9) * 0.6
            rgb += c["chalk"] * (((wave * g.post + 0.55 * floor + dust * g.post) * mine) * 0.95)[:, None]
    # The drop itself: the lockout sends the same jolt down from the bar into the floor
    if s.since < 2.5:
        front = 1 - 2.4 * s.since
        rgb += c["rust"] * (g.post * np.clip(1.4 - np.abs(g.y - front) / 0.16, 0, 1) * 0.9)[:, None]
    rgb *= s.light

    # --- the hero: the bar
    chalked = np.clip(0.25 + strain + (s.since < 4), 0, 1)
    tone = c["steel"] + (c["chalk"] - c["steel"]) * chalked
    bright = (0.24 + 0.95 * strain + 0.7 * (s.since < 4) + 0.35 * st["hit"]) * alive * s.hero_light
    hands = np.exp(-np.square(g.x / 0.34))
    bow = (0.05 + 0.20 * strain * (not lifting) + 0.12 * st["creep"]) * (1 - g.x ** 2)
    for i in (0, 1):
        y = st["lift"][i] + bow + (st["whip"] * g.x ** 2) + shake * (1 + g.x)
        gap = np.abs(g.y - y)
        # Near the floor or the top it lies along the edge. Between them only the posts can show it.
        line = np.clip(1.5 - gap / 0.075, 0, 1) * st["side"][i]
        first = 0.0 if not lifting and i == 0 and s.opened < 32 and s.calm < 4 else 1.0
        if scene == 2 and not giant:
            line = line * (0.3 + 0.7 * hands)
        rgb += tone * (line * bright * first * (0.55 + 0.75 * hands))[:, None]
    # Stuck at the knees, the lift shows as hands burning on the floor and top bars, pressing towards each other
    if not lifting and st["creep"] > 0.05:
        grip = np.clip(1.4 - np.abs(np.abs(g.x) - 0.32 + 0.12 * strain) / 0.10, 0, 1) * (np.abs(g.z) > 0.85)
        rgb += c["chalk"] * (grip * st["creep"] * (0.15 + 1.0 * strain) * (np.abs(g.y) > 0.85) * s.hero_light)[:, None]
    f.light("slam", c["chalk"], 0.2 + 0.8 * st["hit"])
    f.light("lock out", c["brick"], 0.3 + 0.7 * strain)
