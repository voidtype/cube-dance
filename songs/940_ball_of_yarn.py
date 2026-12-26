"""A lost walker unrolls a ball of yarn so they can get home.

A coral ball rolls through a slate blue maze and leaves its thread on the frame. It tries dead ends and
doubles back, and each snare shuts some walls and opens others. Every sung note runs down the thread like
a tug on it. At the drop the thread is pulled taut along the floor in front and wound up all at once: the
ball swells into a low, huge sun made of turning strands, with rays that swap on the snare and a rim that
leaps out on the notes. Later it rolls along the floor, unwinds again at a run, and stands at noon.
In a breakdown there's only the thread, the ball and the dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sunrise (Won't Get Lost) [The Aston Shuffle vs. Tommy Trash] - ShockOne Remix",
        "artist": "The Aston Shuffle, Tommy Trash, ShockOne", "bpm": 128.0, "seconds": 304}
SWATCHES = {"slate": "#24508c", "coral": "#ff4a30", "wine": "#6a0c2c", "gold": "#ff8f1c", "cream": "#fff0cc"}


def setup(cube):
    at = Place(cube)
    # each edge is cut into short walls of the maze
    flat = np.abs(cube.xyz).argmin(axis=1)
    along = cube.xyz01[np.arange(cube.n), flat]
    wall = at.edge * 8 + np.minimum(7, (along * 8).astype(int))
    return {"hero": Hero("voice", 400, 1400), "score": Score(), "at": at, "wall": wall,
            "shut": cube.rng.random(96), "lift": np.zeros(96), "xyz": cube.xyz.astype(np.float32),
            "leg": [1, 5, 0.0, 1.0, 1], "laid": np.zeros((2, cube.n), np.float32),
            "odo": np.zeros((2, cube.n), np.float32), "gone": 0.0, "tugs": [], "rims": [], "sun": 0.0,
            "roll": 0.0, "wind": 0.0, "turn": 1.0, "swap": 0, "ball": np.zeros(3), "crack": 0.0, "thump": 0.0}


def next_leg(v, rng):
    """Choose a way at a corner. It keeps coming back to the front, and one way in four is a dead end."""
    was, at = v["leg"][:2]
    ways = [at ^ d for d in (4, 2, 1) if at ^ d != was]
    pull = np.array([5.0 if w & 1 else 0.5 for w in ways])
    to = int(ways[int(rng.choice(len(ways), p=pull / pull.sum()))])
    v["leg"] = [at, to, 0.0, 0.55 if rng.random() < 0.25 else 1.0, 1]


def walk(f, v, edges):
    """Roll the ball on by this many edges and lay thread behind it, with a twin on the other side."""
    a, b, p, end, way = v["leg"]
    q = p + way * edges
    lo, hi = min(p, q) - 0.012, max(p, q) + 0.012
    for side, flip in enumerate((0, 4)):
        idx, along = f.cube.route(a ^ flip, b ^ flip)
        new = idx[(along >= lo) & (along <= hi)]
        v["laid"][side, new] = 1.0
        v["odo"][side, new] = v["gone"]
    v["gone"] += edges
    v["leg"][2] = q
    if way > 0 and q >= end:
        if end < 1:
            v["leg"][4] = -1  # a dead end: back the way it came
        else:
            next_leg(v, f.cube.rng)
    elif way < 0 and q <= 0:
        v["leg"][:2] = [b, a]
        next_leg(v, f.cube.rng)
    a, b, p = v["leg"][:3]
    here = f.cube.corner_xyz[a]
    v["ball"] = here + (f.cube.corner_xyz[b] - here) * min(1.0, max(0.0, p))


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, beats, rng = s.ear, dt / s.span, f.cube.rng
    if f.discontinuity:
        v["laid"][:] = 0
        v["tugs"].clear(), v["rims"].clear()
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    sunny = storm > 0.5
    scene = (s.scene + (s.drops > 2)) % 4
    run = sunny and scene == 2
    hold = float(np.clip(s.togo / 8, 0, 1)) if not sunny else 1.0  # the build narrows to the thread
    v["thump"] = 1.0 if ear.kick or ear.beat and s.drive > 0.5 else v["thump"] * np.exp(-beats / 0.40)
    v["crack"] = 1.0 if ear.snap else v["crack"] * np.exp(-beats / 0.45)

    # --- the maze: walls that shut and open on the snare
    if ear.snap:
        some = rng.random(96) < 0.4
        v["shut"][some] = rng.random(int(some.sum()))
        v["lift"][some] = 1.0
        v["swap"] += 1
    v["lift"] *= np.exp(-beats / 0.7)
    up = (v["shut"] < 0.24)
    walls = up * (0.34 + 0.75 * v["lift"]) * (0.25 + 0.75 * s.drive) * (1 - 0.72 * storm) * (0.15 + 0.85 * hold)
    rgb += c["slate"] * (walls[v["wall"]] * alive * 1.25)[:, None]

    # --- the thread, laid by the ball
    pace = 2.0 if run else (0.5 + 0.25 * (s.opened > 32)) * s.drive + 0.22
    if beats:
        walk(f, v, min(0.4, pace * beats))
    v["laid"] *= np.exp(-beats / (5.0 if run else 20.0))
    thread = 1.0 if run else 1 - 0.95 * storm
    if h.note:
        v["tugs"] = v["tugs"][-3:] + [0.0]
    v["tugs"] = [x + 3.0 * beats for x in v["tugs"] if x < 9]
    twins = 2 if s.drive > 0.5 and s.opened > 24 or run else 1
    for side in range(twins):
        laid = v["laid"][side]
        back = v["gone"] - v["odo"][side]
        glow = 0.32 + 0.35 * v["thump"] * s.drive
        for x in v["tugs"]:  # a tug runs down the thread from the ball
            glow = glow + 1.0 * np.clip(1.6 - np.abs(back - x) / 0.22, 0, 1) * np.exp(-x / 6)
        long = np.clip((3.2 + 0.8 * v["thump"] - back) / 0.3, 0, 1)  # only so much thread before it's too thin to see
        twist = 0.10 + 0.90 * ((v["odo"][side] * 7 + 0.8 * v["gone"]) % 1.0 < 0.5)  # two-ply, slowly turning
        body = np.clip(laid * 2.2, 0, 1) * long * twist * glow * (thread * alive)
        rgb += (c["coral"] if side == 0 else c["gold"]) * body[:, None]

    # --- the sun
    v["sun"] += (float(sunny) - v["sun"]) * (1 - np.exp(-beats / (0.22 if sunny else 1.0)))
    if v["sun"] > 0.02:
        if s.drop:
            v["turn"] = -v["turn"]
        v["wind"] += v["turn"] * beats * (0.32 + 0.5 * v["thump"])
        v["roll"] += beats / 8
        x0, y0, big = 0.0, -1.25, 1.62
        if scene == 1:  # rolls along the floor
            x0, big = 1.25 * np.sin(2 * np.pi * v["roll"]), 1.45
        elif scene == 2:
            big = 0.75
        elif scene == 3:  # noon
            y0, big = -0.15, 1.72
        elif s.drops > 1:
            y0 = -0.8
        r = v["sun"] * (big + 0.30 * v["thump"])
        px, py, pz = v["xyz"].T
        dx, dy = px - x0, py - y0
        far = np.sqrt(dx * dx + dy * dy + np.square(pz - 1.3))
        disc = np.clip((r - far) / 0.03, 0, 1)
        lean = 0.8 if s.scene % 2 else -0.8  # wound the other way every eight bars
        strand = (dx * 1.1 + (dy + 0.5 * pz) * 1.1 * lean + v["wind"]) % 1.0
        on = np.clip((0.74 - strand) / 0.05, 0, 1) * np.clip(strand / 0.05, 0, 1)
        warm = np.clip(far / max(r, 0.1), 0, 1)[:, None]
        skin = c["gold"] * (1 - warm) + c["coral"] * warm
        rgb *= (1 - 0.9 * disc)[:, None]
        rgb += skin * (disc * on * (0.85 + 0.35 * v["thump"]))[:, None]
        rgb += c["wine"] * (disc * (1 - on) * 0.55)[:, None]
        # rays, every other one, changing places on the snare
        ang = np.arctan2(dy, dx) / np.pi * 6 + 0.5 * (v["swap"] % 2) * 2
        ray = ((ang % 2.0) < 0.85) * (far > r + 0.10) * np.clip((r + 0.5 + 2.4 * v["crack"] - far) / 0.1, 0, 1)
        rgb += c["gold"] * (ray * (pz > -0.9) * v["sun"] * (0.22 + 0.75 * v["crack"]))[:, None]
        if h.note:
            v["rims"] = v["rims"][-2:] + [0.0]
        v["rims"] = [q + beats for q in v["rims"] if q < 1.6]
        for q in v["rims"]:
            rim = np.clip(1.5 - np.abs(far - r - 1.1 * q) / 0.10, 0, 1) * (1 - q / 1.6)
            rgb += c["cream"] * (rim * v["sun"])[:, None]
    rgb *= s.light * (0.35 + 0.65 * hold)

    # --- the ball, always the brightest until it becomes the sun
    small = (1 - v["sun"]) if not run else 1.0
    if small > 0.02:
        r = (0.34 + 0.12 * h.level + 0.42 * v["thump"] * s.drive * hold) * f.size
        for side in range(twins):
            to = v["ball"] * (np.array([-1, 1, 1]) if side else 1)
            far = np.sqrt(np.square(v["xyz"] - to.astype(np.float32)).sum(axis=1))
            ball = np.clip((r - far) / 0.04, 0, 1) * small * alive * s.hero_light
            core = np.clip(1.3 - far / 0.3, 0, 1)[:, None]
            rgb *= (1 - ball)[:, None]
            rgb += (c["coral"] * (1 - 0.6 * core) + c["cream"] * 0.7 * core) * (ball * 1.15)[:, None]
