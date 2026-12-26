"""A sniper's glass. The cube is olive murk you can only see through a round scope: a hard disc of it
drifts over the frame with a thin pale rim, a hair cross cut out of it in black, and everything
outside is dark. The growl of the bass is its breath: it swells, shakes and burns acid. In the
breakdown it steadies and closes to a pinhole with only a red laser dot wandering. One click, a beat
of nothing, then the shot. In the drop every snare is a round fired: a needle of white goes in at one
corner and out of the opposite one, and red spills from the exit side only, out along its edges and
down the post. The scope kicks up, settles on the next corner, and the stains stay a while. The second
drop has a second rifle looking from the other side.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "One Click Headshot (Original Mix)", "artist": "Feed Me", "bpm": 110, "seconds": 287}
SWATCHES = {"olive": "#586800", "acid": "#b4e000", "glass": "#e4ffd0", "blood": "#ff0614", "needle": "#ffffff"}
PADS = {"fire": Pad("fire", "blood"), "hold breath": Pad("hold", "olive")}


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    ends = np.asarray(cube.corner_xyz, np.float32)
    far = np.abs(xyz[:, None] - ends[None]).sum(axis=2) / 2.6
    fall = np.abs(xyz[:, None, 1] - ends[None, :, 1]) / 2.6
    grain = cube.rng.random(cube.n).astype(np.float32)
    # For each corner: the lights a round can stain, how far off they are, and the post it can run down
    reach = [(on, far[on, k], grain[on]) for k in range(8) for on in [np.flatnonzero(far[:, k] < 0.95)]]
    post = {k: (on, fall[on, k]) for k in range(8) if ends[k, 1] > 0
            for on in [np.flatnonzero(np.abs(far[:, k] - fall[:, k]) < 0.13)]}
    return {"hero": Hero("bass", 45, 260), "score": Score(), "xyz": xyz, "ends": ends, "reach": reach, "post": post, "grain": grain,
            "aim": np.array([0.3, 0.2, 1.2]), "speed": np.zeros(3), "next": 7, "kick": 0.0, "shots": [], "wait": 9.0,
            "wide": 0.8, "breath": 0.0, "drift": 0.0, "dot": Walkers(cube, 1), "steady": 0.0, "burst": 0.0}


def scope(xyz, aim, wide, roll):
    """Lights seen through a round glass aimed at a point on the frame from outside the cube.
    Returns the distance off its axis and the two hairs."""
    ahead = aim / (np.linalg.norm(aim) + 1e-6)
    side = np.cross((0.0, 1.0, 0.0), ahead)
    side = side / (np.linalg.norm(side) + 1e-6)
    up = np.cross(ahead, side)
    side, up = side * np.cos(roll) + up * np.sin(roll), up * np.cos(roll) - side * np.sin(roll)
    d = xyz - aim.astype(np.float32)
    a, b, deep = d @ side.astype(np.float32), d @ up.astype(np.float32), xyz @ ahead.astype(np.float32)
    r = np.sqrt(a * a + b * b)
    return np.where(deep > 0, r, 9.0), a, b  # only the near side is in the glass


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats, storm = s.ear, f.dt / s.span, s.storm
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["shots"], st["speed"][:] = [], 0
    drop = storm > 0.35 and s.since < 900
    calm = s.calm > 6 and not drop or f.pad["hold breath"].held
    scene, again = s.scene % 4, s.drops >= 2
    st["wait"] += beats
    st["drift"] += way * beats
    st["breath"] += (h.level - st["breath"]) * (1 - np.exp(-f.dt / (0.03 if h.level > st["breath"] else 0.12)))
    st["steady"] += (calm - st["steady"]) * (1 - np.exp(-beats / 6))
    breath, t = st["breath"], st["drift"]

    # --- the trigger ---
    shot = s.drop or f.pad["fire"].pressed or drop and ear.snap and st["wait"] > 0.9
    if shot:
        a = 0 if s.drop else st["next"]
        st["shots"] = st["shots"][-3:] + [[0.0, a, 1.0 if s.drop else 0.75]]
        st["wait"] = 0.0
        st["speed"] += np.array([0.0, 3.2, 0.0]) + rng.uniform(-0.8, 0.8, 3)  # recoil
        choices = [a ^ v for v in (1, 2, 4, 3, 5, 6)]  # never straight back through the same hole
        st["next"] = int(choices[int(rng.integers(6))])

    # --- where the glass is pointed ---
    if drop:
        goal = st["ends"][st["next"]] * 0.92
        pull, drag = 5.0, 3.2
    else:
        turn = 0.16 * t
        goal = np.array([1.25 * np.sin(turn), 0.95 * np.sin(0.37 * turn * 2 + 1), 1.25 * np.cos(turn)])
        goal = goal * (1 - 0.7 * st["steady"]) + st["ends"][7] * 0.7 * st["steady"]
        pull, drag = 1.6, 2.4
    st["speed"] += (pull * (goal - st["aim"]) - drag * st["speed"]) * min(beats, 0.2)
    st["aim"] = np.clip(st["aim"] + st["speed"] * min(beats, 0.2), -1.7, 1.7)
    zoom = 1.15 + 0.35 * breath if drop else 0.92 + 0.25 * breath * s.drive - 0.3 * st["steady"]
    if drop and scene == 1:  # clicking through the zoom, a stop on each beat
        zoom = (1.5, 1.2, 0.9, 0.6)[ear.beats % 4] + 0.25 * breath
    st["wide"] += (zoom - st["wide"]) * (1 - np.exp(-beats / 0.08))
    dark = drop and scene == 2
    sights = [st["aim"]] + ([-st["aim"] * np.array([1, -1, 1])] if again or drop and scene == 3 else [])
    for n, aim in enumerate(sights):
        r, a, b = scope(xyz, aim + 1e-3, st["wide"], 0.12 * np.sin(0.2 * t) + n * np.pi / 4)
        wide = st["wide"] * f.size
        glass = r < wide - 0.10
        hair = (np.abs(a) < 0.045) | (np.abs(b) < 0.045)
        rim = np.abs(r - wide) < 0.045
        murk = 0.55 + 0.6 * st["grain"] * (0.6 + 0.4 * np.sin(2 * t + 40 * st["grain"]))
        view = (glass & ~hair) * murk * alive
        burn = np.clip(breath * 1.2 - 0.3, 0, 1) * (0.35 + 0.65 * drop) * h.shine
        tone = c["olive"] + (c["acid"] - c["olive"]) * burn
        rgb += (view * (0.95 + 0.55 * burn) * (0.12 if dark else 1.0))[:, None] * tone
        rgb += (rim * alive * (0.45 + 0.55 * breath))[:, None] * c["glass"]
        # tick marks on the hairs, lit only when it's holding still
        rgb += ((r < wide - 0.10) & hair & (r > 0.12) & ((r * 7) % 1 < 0.3))[:, None] * c["glass"] * (0.5 * st["steady"])

    # --- the laser ---
    st["dot"].move(beats * 0.25 * abs(way) * (1 + dark))
    lazy = max(st["steady"], 0.9 * dark)
    if lazy > 0.05:
        rgb += st["dot"].light(0.17)[:, :1] * c["blood"] * (lazy * (0.7 + 0.3 * ear.thump) * alive * 1.2)

    rgb *= s.light
    if shot or st["wait"] < 0.15:
        rgb *= 0.25  # the eye shuts

    # --- the rounds ---
    for one in st["shots"]:
        one[0] += beats
        age, gate, size = one
        if age > 6:
            continue
        out = gate ^ 7
        if age < 0.5:  # in: white, small and hard
            on, far, _ = st["reach"][gate]
            into = np.clip((0.13 + 0.10 * size - far) * 40, 0, 1) * np.exp(-age / 0.16)
            rgb[on] += into[:, None] * c["needle"] * 1.2
        late = age - 0.12
        if late < 0:
            continue
        on, far, grain = st["reach"][out]
        front = (0.26 + 0.60 * size) * (1 - np.exp(-late / 0.35))
        spray = np.clip((front - far) * 25, 0, 1) * (grain < 1.25 - 0.9 * far / (front + 1e-3) * min(1, late))
        stay = 0.95 * np.exp(-late / 0.6) + 0.34 * np.exp(-late / 2.4)
        rgb[on] += (spray * stay)[:, None] * c["blood"]
        rgb[on] += (np.clip((0.10 + 0.14 * size - far) * 40, 0, 1) * np.exp(-late / (0.10 + 0.2 * size)))[:, None] * c["needle"]
        if out in st["post"]:  # it runs down the post if there's a post below
            on, fall = st["post"][out]
            run = 0.95 * min(1.0, late / 3.5)
            drip = (fall < run) * 0.20 + (np.abs(fall - run) < 0.05) * 0.8
            rgb[on] += (drip * np.exp(-late / 3.0))[:, None] * c["blood"]
