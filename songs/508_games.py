"""The cube is a pool table with every edge a cushion and every corner a pocket. One ivory ball starts alone, struck
by each note of the tune and slowed by the cloth, with a dotted line showing where the shot will go. Cherry and bottle
green balls join it, roll on the kicks, kiss and swap speeds when they meet, and drop into the corners. For the build
the balls are racked round the top corner and one long cue is drawn back along the rail and down the post behind it.
The drop is the break: the pack flies apart along every edge into every pocket. Then come trick shots down the dotted
line, and a train of balls clicking round the frame. On the second drop two racks break at once, on green cloth that
is lit for the first time, and the black eight rolls through it as a hole in the light.
While the drums play the front of the cube is a table of its own: each kick shoots two big balls out of a pocket, both ways
round to the far one, each snare cracks a white ring out of two pockets at once, and the bass fills the cushions with green.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Games", "artist": "Mat Zo", "bpm": 172.0, "seconds": 359}
SWATCHES = {"ivory": "#fff0c8", "cherry": "#ff0a1e", "green": "#00a03c", "cloth": "#005a28", "wood": "#ff8c28",
            "chalk": "#28a0ff"}
ONES = np.ones(3, np.float32)
BITS = (4, 2, 1)
RACK = 7  # the near top corner, and the one straight across from it
LOOP = (3, 7, 5, 4, 0, 1)  # six edges that make one closed ring through the cube


class Ball:
    def __init__(self, corner, axis, speed, paint):
        self.corner, self.axis, self.speed, self.paint = corner, axis, speed, paint
        self.along, self.next = 0.0, (axis + 1) % 3

    @property
    def end(self):
        return self.corner ^ BITS[self.axis]

    def turn_back(self):
        self.corner, self.along = self.end, 1 - self.along


def setup(cube):
    p = cube.xyz.astype(np.float32)
    routes = {(a, a ^ b): cube.route(a, a ^ b) for a in range(8) for b in BITS}
    routes = {k: (i, d.astype(np.float32), p[i]) for k, (i, d) in routes.items()}
    cloth = np.flatnonzero((p[:, 1] < -1.05) & ((np.abs(p[:, 0]) < 1.05) | (np.abs(p[:, 2]) < 1.05)))
    # The front is a table stood on end: how far round it each light is, a whole number at each pocket
    front = np.flatnonzero(p[:, 2] > 0.95)
    x, y = np.clip(p[front, 0] / 1.3, -1, 1), np.clip(p[front, 1] / 1.3, -1, 1)
    round_ = np.select([y >= np.abs(x), x > np.abs(y), y <= -np.abs(x)], [(x + 1) / 2, 1 + (1 - y) / 2, 2 + (1 - x) / 2], 3 + (1 + y) / 2) % 4
    at = Place(cube)
    side = (np.abs(p[:, 0]) > 0.95) & (np.abs(p[:, 1]) > 0.95) & (p[:, 2] <= 0.95) & (p[:, 2] > -0.95)
    rail = np.flatnonzero(((p[:, 2] > 0.95) | side) & (at.lane < 0.36) & ~at.corner)
    pockets = [np.minimum(*(np.linalg.norm(p - np.float32(1.25) * np.array(q, np.float32), axis=1) for q in two)).astype(np.float32)
               for two in (((-1, 1, 1), (1, -1, 1)), ((1, 1, 1), (-1, -1, 1)))]
    return {"front": front, "round": round_.astype(np.float32), "rail": rail, "mid": (1 - at.arm[rail]).astype(np.float32),
            "deep": p[rail, 2] <= 0.95, "pockets": pockets, "shots": [], "shot": 0, "cracks": [], "crack": 0, "bass": 0.0,
            "cloth": cloth, "hero": Hero("lead", 380, 1200), "score": Score(), "at": at, "p": p, "routes": routes,
            "corners": np.asarray(cube.corner_xyz, np.float32) * 0.92, "rng": cube.rng, "balls": [Ball(3, 0, 0.3, 0)],
            "sparks": [], "drops_in": [], "kick": 0.0, "hit": 0.0, "train": 0.0, "goal": 0.0}


def play(v, balls, beats, wanted, sink):
    """Roll everything on. Balls that meet swap speeds, balls at a corner turn, or drop in if there are too many."""
    rng = v["rng"]
    for b in list(balls):
        b.along += b.speed * beats
        b.speed = 0.07 + (b.speed - 0.07) * np.exp(-beats / (3.0 if b.paint else 1.8))
        if b.along >= 1:
            here = b.end
            if b.paint and (len(balls) > wanted or rng.random() < sink):
                v["drops_in"].append([here, b.paint, 0.0])
                balls.remove(b)
                continue
            b.corner, b.axis, b.along = here, b.next, min(b.along - 1, 0.9)
            b.next = (b.axis + int(rng.integers(1, 3))) % 3
    share = {}
    for b in balls:
        share.setdefault((min(b.corner, b.end), b.axis), []).append(b)
    for a, b in [(a, b) for g in share.values() for i, a in enumerate(g) for b in g[i + 1:]]:
        facing = a.corner != b.corner
        gap = (1 - b.along if facing else b.along) - a.along
        if facing and 0 < gap < 0.17:
            v["sparks"].append([a.corner, a.end, a.along + gap / 2, 0.0])
            a.turn_back(), b.turn_back()
            a.speed, b.speed = b.speed, a.speed
        elif not facing and abs(gap) < 0.15 and (a.speed - b.speed) * gap > 0.02:
            a.speed, b.speed = b.speed, a.speed


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, v["rng"]
    alive = min(1.0, 3 * f.energy)
    balls, routes, corners = v["balls"], v["routes"], v["corners"]
    paint = (c["ivory"], c["cherry"], c["green"])
    v["kick"] = max(ear.thump, v["kick"] * np.exp(-beats / 0.5))
    v["hit"] = 1.0 if h.note else v["hit"] * np.exp(-beats / 0.7)
    if f.discontinuity:
        balls[:] = [Ball(3, 0, 0.3, 0)]
        v["sparks"].clear(), v["drops_in"].clear(), v["shots"].clear(), v["cracks"].clear()
    second = s.drops >= 2
    if s.drop:  # the break
        balls[:] = [Ball(RACK, 0, 1.1, 0)]
        for k in range(14):
            b = Ball((RACK ^ 7) if second and k % 2 else RACK, k % 3, 1.35 - 0.07 * k, 1 + (k // 2 + k) % 2)
            b.next = (b.axis + 1 + k // 3 % 2) % 3
            balls.append(b)
        v["sparks"].clear(), v["drops_in"].clear()
    storm = s.storm > 0.6 and s.drops > 0
    scene = s.scene % 3 if storm else -1
    racked = s.togo < 22 and not storm

    # --- the game
    if scene == 0:
        wanted, sink = 15, 0.05
    elif scene == 1:
        wanted, sink = 8, 0.2
    elif s.calm > 4:
        wanted, sink = 2, 0.0
    else:
        wanted, sink = min(7, 1 + s.opened // 24), 0.06
    if h.note:  # each note is a shot
        balls[0].speed = 0.75 if storm else 0.55
    if ear.kick:
        for b in balls[1:]:
            b.speed = max(b.speed, float(rng.uniform(0.35, 0.7)) if storm else 0.26)
        if len(balls) < wanted:  # another one comes up out of a pocket
            balls.append(Ball(int(rng.integers(0, 8)), int(rng.integers(0, 3)), 0.4, 1 + len(balls) % 2))
    play(v, balls, min(beats, 0.5), wanted, sink)

    def lay(a, b, where, colour, power=1.0, lo=-1.0, hi=2.0):
        """Paint part of one edge. ``where`` gets the distance along it (0-1) and gives a mask."""
        i, d, _ = routes[a, b]
        part = slice(*np.searchsorted(d, (lo, hi)))
        i, d = i[part], d[part]
        rgb[i] += (where(d) * power).astype(np.float32)[:, None] * colour

    def solid(a, b, along, size, colour, power=1.0, hole=False):
        """A ball sitting on an edge, cut where the frame passes through it. A hole takes the light away."""
        i, d, p = routes[a, b]
        wide = size / 2.6 + 0.06
        part = slice(*np.searchsorted(d, (along - wide, along + wide)))
        i, p = i[part], p[part]
        off = p - (corners[a] + (corners[b] - corners[a]) * along)
        m = inside(np.sqrt((off * off) @ ONES) - size, 0.015).astype(np.float32)[:, None]
        rgb[i] = rgb[i] * (1 - m) if hole else np.maximum(rgb[i] * (1 - m), m * colour * power)

    table = (1.0 if not racked else np.clip((s.togo - 19) / 3, 0, 1)) * alive
    if second and storm:  # the cloth is lit, all along the floor rails
        rgb[v["cloth"]] += c["cloth"] * (0.8 + 0.2 * v["kick"])

    # --- the big table: as hard as the drums, in the chorus or not
    busy = s.drive * (0.35 * alive + 0.65 * table) * (1.0 if s.drops else 0.6)
    v["bass"] += (ear.rumble - v["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > v["bass"] else 0.15)))
    if ear.kick and busy > 0.15:
        v["shot"] += 1
        v["shots"] = v["shots"][-2:] + [[(v["shot"] * (1 if s.scene % 2 else 3)) % 4, 0.0, 1 + v["shot"] % 2]]
    if ear.snap and busy > 0.15:
        v["crack"] ^= 1
        v["cracks"] = v["cracks"][-1:] + [[v["crack"], 0.0]]
    if busy > 0.04:
        full = 0.10 + 0.80 * v["bass"]  # cushions fill from the middle of each rail
        on = v["mid"] < full * np.where(v["deep"], 0.45 if storm else 0.25, 1.0)
        rgb[v["rail"][on]] += c["green"] * np.float32((0.30 + 0.45 * v["bass"]) * busy)
        for x in v["cracks"]:
            x[1] += beats
            near = v["pockets"][x[0]]
            on = np.flatnonzero(np.abs(near - 0.25 - 2.0 * x[1]) < 0.16)
            rgb[on] = (c["ivory"] if x[1] < 0.45 else c["chalk"]) * np.float32(busy * np.clip(1.5 - x[1], 0, 1))
        for x in v["shots"]:
            x[1] += beats
            far = 2 * (1 - (1 - min(1.0, x[1] / 1.5)) ** 2)
            behind = far - np.abs((v["round"] - x[0] + 2) % 4 - 2)  # the same both ways round
            gone = busy * float(np.clip((2.1 - x[1]) / 0.6, 0, 1))
            on = np.flatnonzero((behind > -0.12) & (behind < 0.58))
            behind = behind[on]
            shine = (1 - behind / 0.65) * gone
            rgb[v["front"][on]] = np.where((behind < 0.12)[:, None], c["ivory"] * gone, shine[:, None] * paint[x[2]])
    v["shots"] = [x for x in v["shots"] if x[1] < 2.1]
    v["cracks"] = [x for x in v["cracks"] if x[1] < 1.5]
    if scene == 2:
        # The train: nine balls round the closed ring. Each kick knocks them on by one, front ball first
        if ear.kick:
            v["goal"] = max(v["goal"] + 0.32, v["train"] + 0.32)
        v["goal"] += beats * 0.04
        v["train"] += (v["goal"] - v["train"]) * (1 - np.exp(-beats / 0.25))
        if v["train"] > 600:
            v["train"], v["goal"] = v["train"] - 600, v["goal"] - 600
        for k in range(9):
            lag = np.clip((v["goal"] - v["train"]) - 0.02 * k, 0, 0.3)
            q = (v["train"] - 0.27 * k - (0.12 * lag if k % 2 else 0) + (0.12 * v["hit"] if k == 0 else 0)) % 6
            if second and k >= 5:
                q = (q + 3 - 0.27 * 5) % 6  # two short trains, on opposite sides
            a = int(q)
            solid(LOOP[a], LOOP[(a + 1) % 6], q - a, 0.32 if k == 0 else 0.26 + 0.03 * v["kick"], paint[(0, 1, 2)[k % 3]])
    else:
        cue = balls[0]
        if scene != 0 and table > 0.02:  # the dotted line: where this shot goes
            dots = (0.35 + 0.65 * v["hit"]) * table * (1.0 if scene == 1 else 0.7)
            lay(cue.corner, cue.end, lambda d: (d > cue.along) & (d * 9 % 1 < 0.28), c["ivory"], dots)
            lay(cue.end, cue.end ^ BITS[cue.next], lambda d: (d * 9 % 1 < 0.28), c["ivory"], dots * 0.8)
        for b in balls[::-1]:
            fast = min(0.7, 0.8 * max(0.0, b.speed - 0.12))
            if fast > 0.03:  # a short streak behind a hard shot
                lay(b.corner, b.end, lambda d: (d < b.along) * np.clip(1 - (b.along - d) / fast, 0, 1) ** 1.5, paint[b.paint], 0.8 * table, b.along - fast, b.along)
            size = 0.33 + 0.07 * v["hit"] if not b.paint else (0.31 + 0.07 * v["kick"] if storm else 0.25 + 0.04 * v["kick"])
            solid(b.corner, b.end, b.along, size, paint[b.paint], table)
        if second and scene == 0:  # the black eight
            q = (s.since / 6) % 4
            a = int(q)
            ring = (1, 5, 4, 0)
            solid(ring[a], ring[(a + 1) % 4], q - a, 0.42, c["ivory"], hole=True)

    # --- a kiss sparks, and a pocket lights up in the colour of the ball that fell in
    for x in v["sparks"]:
        x[3] += beats
        lay(x[0], x[1], lambda d: np.abs(np.abs(d - x[2]) - 0.05 - 0.10 * x[3]) < 0.018, c["chalk"], np.exp(-x[3] / 0.6) * table, x[2] - 0.35, x[2] + 0.35)
    v["sparks"] = [x for x in v["sparks"] if x[3] < 2][-8:]
    for x in v["drops_in"]:
        x[2] += beats
        rgb[f.cube.corner[x[0]]] += paint[x[1]] * float(np.exp(-x[2] / 0.9) * table)
    v["drops_in"] = [x for x in v["drops_in"] if x[2] < 4][-6:]
    if s.since < 3 and s.drops:  # the crack of the break itself, a hard ring leaving the rack
        near = np.linalg.norm(v["p"] - corners[RACK], axis=1)
        if second:
            near = np.minimum(near, np.linalg.norm(v["p"] - corners[RACK ^ 7], axis=1))
        crack = inside(np.abs(near - 0.25 - 1.5 * s.since) - 0.26) * (1 - s.since / 3)
        rgb += crack[:, None].astype(np.float32) * c["ivory"]
    rgb *= s.light

    # --- the build: the rack, the ivory ball and the long cue, drawn back until the strike
    if racked:
        up = np.clip((22 - s.togo) / 3, 0, 1)
        for k in range(3):
            a = RACK ^ BITS[k]
            for j in range(3):
                solid(RACK, a, 0.05 + 0.135 * j, 0.15, paint[1 + (j + k) % 2], up * max(s.light, 0.0))
        back = 0.42 * np.clip((20 - s.togo) / 18, 0, 1) ** 0.8 + 0.015 * np.sin(np.pi * s.togo)
        if s.togo < 0.5:
            back *= 2 * s.togo
        tip = 0.50 - back  # along the front top rail from the left. The cue is one edge long, and bends down the post
        show = up * max(s.hero_light, 0.55 * (s.togo < 8))
        lay(3, 7, lambda d: d < tip - 0.03, c["wood"], 0.75 * show)
        lay(3, 1, lambda d: d < 0.95 - tip, c["wood"], 0.75 * show * max(s.light, 0.12))
        lay(3, 7, lambda d: np.abs(d - tip) < 0.035, c["chalk"], show)
        solid(3, 7, 0.62, 0.27 + 0.05 * v["hit"], c["ivory"], show)
    np.minimum(rgb, 1, out=rgb)
