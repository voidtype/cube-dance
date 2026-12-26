"""The hand-held steel-ball puzzle. The cube is the wooden box, and somebody is tipping it: a brass line runs
round the frame wherever level is, so you can see it lean. One silver ball rolls down the walnut grooves in
the edges, lighting the wood next to it, and when it comes to a corner too slowly it lips round the rim of
the hole there before it gets away. Every bass note gives it a nudge and a glint. The drop pours in a second,
third and fourth ball, one a beat, and then all four rock in four parallel grooves together, side to side,
each time stopping just short of the hole. The second time the box is swirled, and they chase round a square.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Groove with It", "artist": "Break", "bpm": 174, "seconds": 266}
SWATCHES = {"silver": "#e4eeff", "walnut": "#8a2f08", "brass": "#ff9c1a", "steel": "#6f94d8"}
AXES = (4, 2, 1)
# four grooves side by side, along x, along z and up the posts
SETS = {0: (0, 1, 2, 3), 2: (0, 2, 4, 6), 1: (0, 1, 4, 5)}
SQUARE = {1: ((0, 1, 5, 4), (2, 3, 7, 6)), 0: ((0, 1, 3, 2), (4, 5, 7, 6))}


def setup(cube):
    at, p = Place(cube), cube.xyz.astype(np.float32)
    side = np.sort(np.abs(p), axis=1)
    wall = (side[:, 1] < 1.10) | (side[:, 1] > 1.31)   # the two sides of a groove
    grain = np.sin(p[:, 0] * 31 + 3 * np.sin(p[:, 1] * 7)) * np.sin(p[:, 2] * 29 + 2 * np.sin(p[:, 0] * 5)) \
        + 0.5 * np.sin(p[:, 1] * 38)
    near = at.near
    out = p - cube.corner_xyz[near] * 0.88
    # the angle round the hole in each corner, seen from outside
    axis = cube.corner_xyz[near] / 2.2517
    a = np.cross(axis, np.array([0.0, 1.0, 0.0]))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(axis, a)
    rim = np.arctan2((out * b).sum(1), (out * a).sum(1)) / (2 * np.pi) % 1.0
    return {"hero": Hero("bass", 60, 240), "score": Score(), "at": at, "p": p, "wall": wall,
            "grain": (grain > 0.1).astype(np.float32), "rim": rim.astype(np.float32), "corner": 7, "axis": 0, "u": 0.0,
            "v": 0.4, "lip": 0.0, "sway": 0.0, "swing": 0.0, "xyz": np.zeros((4, 3)) + cube.corner_xyz[7],
            "trail": np.zeros(cube.n, np.float32), "phase": 0.0, "down": np.array([0.0, -1.0, 0.0]), "glint": 0.0,
            "rims": np.zeros(8), "spin": 0.0, "clack": 0.0}


def rock(phase):
    """Side to side: quick through the middle, a teeter at each end. -1 to 1."""
    w = np.sin(np.pi * phase)
    return np.sign(w) * np.abs(w) ** 0.55


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    p, corners = st["p"], cube.corner_xyz
    if f.discontinuity:
        st["trail"][:] = 0
        st["lip"], st["v"] = 0.0, 0.4
    storm = s.storm if s.drops else 0.0
    party = s.drops > 0 and storm > 0.6
    swirl = party and s.drops % 2 == 0
    if s.drop:
        st["phase"] = 0.0
    st["phase"] += beats
    if h.note:
        st["glint"] = 1.0
        st["v"] += 0.10 * (1 if st["v"] >= 0 else -1)
    st["glint"] *= np.exp(-beats / 0.45)
    st["spin"] += beats

    # --- how the box is held -------------------------------------------------------------------
    scene = s.scene % 3 if party else 0
    along = (0, 2, 1)[scene]                         # which way the grooves run
    if party and s.since > 4:
        if swirl:
            a = np.pi / 4 * st["phase"]
            want = np.array([np.sin(a), -1.1, np.cos(a)]) if scene != 1 else np.array([-0.6, np.sin(a), np.cos(a)])
        else:
            want = np.array([0.0, -0.8, 0.0])
            want[along] += 1.0 * rock((st["phase"] + 0.7) / 4)
    else:                                            # slowly over and over, feeling for the way out
        st["sway"] += beats * (0.030 + 0.022 * s.drive)
        a = 2 * np.pi * st["sway"]
        want = np.array([np.sin(a), -np.cos(0.61 * a), np.sin(0.37 * a + 0.8)])
    want = want / max(np.linalg.norm(want), 0.2)
    down = st["down"] + (want - st["down"]) * (1 - np.exp(-beats / 0.6))
    st["down"] = down / max(np.linalg.norm(down), 1e-3)
    down = st["down"]

    # --- one ball, rolling downhill --------------------------------------------------------------
    st["rims"] *= np.exp(-beats / 0.8)
    if st["lip"] > 0:                                # round the rim of the hole
        st["lip"] -= beats
        st["rims"][st["corner"]] = 1.0
        if st["lip"] <= 0:
            hill = []
            for ax in range(3):
                d = np.zeros(3)
                d[ax] = -np.sign(corners[st["corner"]][ax])
                hill.append(d @ down)
            st["axis"], st["u"], st["v"] = int(np.argmax(hill)), 0.001, 0.22
    else:
        d = np.zeros(3)
        d[st["axis"]] = -np.sign(corners[st["corner"]][st["axis"]])
        st["v"] += (d @ down) * 0.42 * beats
        st["v"] = float(np.clip(st["v"] * np.exp(-0.22 * beats), -0.75, 0.75))
        st["u"] += st["v"] * beats
        if st["u"] >= 1 or st["u"] <= 0:
            if st["u"] >= 1:
                st["corner"] ^= AXES[st["axis"]]
            slow = abs(st["v"]) < 0.45
            st["u"], st["lip"] = 0.0, 1.5 if slow else 0.25
            st["rims"][st["corner"]] = 1.0
    here = corners[st["corner"]].astype(np.float64).copy()
    here[st["axis"]] *= 1 - 2 * st["u"]
    if st["lip"] > 0:
        here = here * 0.96

    # --- four balls ------------------------------------------------------------------------------
    goal = np.repeat(here[None], 4, axis=0)
    count = 1
    if party:
        count = min(4, 1 + int(s.since)) if s.since < 4 else 4
        for i in range(4):
            if s.since < 4:                          # poured in down the posts, one a beat
                t = np.clip(s.since - i, 0, 1)
                q = corners[(2, 7, 3, 6)[i]].astype(np.float64).copy()
                q[1] = 1.3 - 2.6 * t ** 2
            elif swirl:
                ring = SQUARE[1 if scene != 1 else 0][i % 2 if scene == 2 else 0]
                w = (st["phase"] / 2 + (i if scene != 2 else 2 * (i // 2) + 0.5 * (i % 2))) % 4
                w = np.floor(w) + (w % 1) ** 1.5     # it hangs in each corner, then goes
                a, b = corners[ring[int(w) % 4]], corners[ring[(int(w) + 1) % 4]]
                q = a + (b - a) * (w % 1)
            else:
                q = corners[SETS[along][i]].astype(np.float64).copy()
                late = 0.10 * i * (s.scene % 2)
                q[along] = 1.12 * rock((st["phase"] - late) / 4)
            goal[i] = q
        end = np.abs(goal).min(axis=1) > 1.02        # teetering
        for i in np.flatnonzero(end[:count]):
            k = int(np.linalg.norm(corners - goal[i], axis=1).argmin())
            st["rims"][k] = 1.0
    st["xyz"] += (goal - st["xyz"]) * (1 - np.exp(-beats / 0.09))
    if s.drop:
        st["xyz"][:] = goal

    # --- the wood --------------------------------------------------------------------------------
    level = p @ down.astype(np.float32)              # metres downhill from the middle
    lean = np.abs(level - 0.05)
    st["trail"] *= np.exp(-beats / (0.9 + 0.8 * storm))
    ball = np.zeros(cube.n, np.float32)
    wood = np.zeros(cube.n, np.float32)
    size = 0.150 + 0.035 * h.level * (1 + 0.4 * storm)
    for i in range(count):
        far = p - st["xyz"][i].astype(np.float32)
        far = np.sqrt((far * far).sum(axis=1))
        np.maximum(ball, np.clip((size - far) * 30, 0, 1), out=ball)
        np.maximum(wood, np.clip(1.25 - far / 0.62, 0, 1), out=wood)
        # the light it throws on the metal, a bright dot that goes round it as it rolls
    st["trail"] = np.maximum(st["trail"], ball * 0.85)
    grain = 0.35 + 0.65 * st["grain"]
    rgb += c["walnut"] * (wood * st["wall"] * grain * (0.9 + 0.5 * ear.thump) * alive)[:, None]
    # below the brass line the box is darker wood, as deep as the bass
    deep = 0.16 + 0.55 * ear.rumble * (0.35 + 0.65 * storm)
    shelf = (level > 0.05) & (level < 0.05 + deep)
    rgb += c["walnut"] * (shelf * grain * (0.35 + 0.40 * storm) * alive)[:, None]
    line = lean < 0.030 + 0.012 * storm
    rgb += c["brass"] * (line * (0.45 + 0.35 * ear.thump + 0.2 * storm) * alive)[:, None]

    # --- rims of the holes --------------------------------------------------------------------------
    rim = st["rims"][st["at"].near] * cube.corners
    chase = (st["rim"] - st["spin"] / 1.5) % 1.0
    rgb += c["brass"] * (rim * (chase > 0.62) * 0.95 * alive)[:, None]

    # --- the steel -----------------------------------------------------------------------------------
    rgb *= s.light
    fade = max(s.hero_light, 0.0) * alive
    rgb *= (1 - 0.35 * h.shine * (1 - storm))
    rgb += c["steel"] * (st["trail"] * (1 - ball) * (0.45 + 0.35 * storm) * fade)[:, None]
    rgb *= (1 - ball)[:, None]
    rgb += c["silver"] * (ball * (0.72 + 0.45 * max(h.level, st["glint"])) * fade)[:, None]
