"""A black Cadillac with its lamps off. You only see it by what it blocks: a long low slab with two sharp fins, sliding
across rows of bone-white street lights with a slit of chrome along its flank. Every stab of the riff shoves it on one
length and stops it dead, and the street lights jump with it. At the chorus the lamps come on: two hard white bars down the
floor edges and up the front posts, and the car swings round on its back wheels, headlights scything the posts, black
fins cutting through behind them and red tail lights drawing the circle. The next chorus swings the other way and
twice as wide. Black, bone, chrome and one red, nothing else."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back In Black", "artist": "AC/DC", "bpm": 183.88, "seconds": 256}
SWATCHES = {"bone": "#fff0cf", "chrome": "#a9d2ff", "red": "#ff0a10", "lamp": "#ffffff", "sodium": "#ffb050"}
TAU = 2 * np.pi


def setup(cube):
    p = np.asarray(cube.xyz)
    axis = np.abs(p).argmin(axis=1)
    n = np.arange(cube.n)
    along = p[n, axis]
    x, y, z = p.T
    # street lights: short hard bars, evenly spaced on every edge
    step = 0.45
    lamp = np.clip((0.135 - np.abs((along + step / 2) % step - step / 2)) / 0.015, 0, 1)
    number = np.round(along / step).astype(int)
    return {"hero": Hero("stab", 180, 1600), "score": Score(), "at": Place(cube), "lamp": lamp.astype(np.float32),
            "odd": ((number + axis) % 2).astype(np.float32), "x": x.astype(np.float32), "y": y.astype(np.float32),
            "z": z.astype(np.float32), "turn": np.arctan2(z, x).astype(np.float32), "post": axis == 1,
            "front": (z > 0.9).astype(np.float32), "floor": ((y < -0.9) & (axis == 2)).astype(np.float32),
            "outer": (np.abs(y) > 1.17).astype(np.float32),
            "car": -1.6, "goal": -1.6, "stab": 0.0, "stabs": 0, "swing": 0.0, "push": 0.0, "flash": 0.0, "snare": 0.0,
            "wait": 9.0, "gear": 0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        q.update(car=-1.6, goal=-1.6, stab=0.0, push=0.0)
    alive = min(1.0, 5 * f.energy)
    q["wait"] += beats
    hit = (h.note or ear.kick) and q["wait"] > 0.7
    if hit:
        q["wait"] = 0.0
        q["stabs"] += 1
        q["goal"] += 0.62
        q["stab"], q["push"] = 1.0, 1.0
    if ear.snap:
        q["snare"] = 1.0
    if s.drop:
        q["flash"] = 1.0
    q["stab"] *= np.exp(-beats / 0.9)
    q["push"] *= np.exp(-beats / 1.1)
    q["snare"] *= np.exp(-beats / 0.6)
    q["flash"] *= np.exp(-beats / 2)
    # it lurches forward and stops dead, never coasts
    q["car"] += (q["goal"] - q["car"]) * (1 - np.exp(-beats / 0.28))
    if q["goal"] > 2.3:  # off one side, and back on from the other
        q["goal"] -= 4.4
        q["car"] -= 4.4
    x, y, z = q["x"], q["y"], q["z"]
    storm = float(np.clip(1.6 * s.storm - 0.6, 0, 1))
    calm = 1 - storm
    odd = q["odd"]

    # --- the street: each stab swaps which lights are the bright ones
    here = odd if q["stabs"] % 2 else 1 - odd
    street = q["lamp"] * ((0.05 + 0.05 * s.drive) * calm + here * (0.25 + 0.65 * q["stab"]) * (0.4 + 0.6 * s.drive))
    street *= 0.55 + 0.45 * q["front"]
    if calm > 0.02:
        # --- the car: long body low down, cabin on top of it, two fins at the back. Front and back rows pass opposite ways
        way = np.where(z > -0.3, 1.0, -1.0)
        d = way * x - q["car"]  # in front of the car's middle is positive
        body = np.abs(d) < 1.0
        height = np.where(np.abs(d + 0.1) < 0.45, 0.35, -0.35)
        fin = (d < -0.62) & (d > -1.0)
        height = np.where(fin, 0.2 + (-0.62 - d) * 2.6, height)
        dark = body & (y < height)
        over = body & (y > 0.9)  # its shadow on the top row, so it reads up there too
        shade = np.where(dark | over, 0.0, 1.0)
        street *= 1 - calm * (1 - shade)

        # --- chrome: a slit along the flank, and the outline of the fins, bright as it moves
        slit = body & (q["outer"] > 0) & (np.abs(y) > 0.9)
        gleam = np.clip(1 - np.abs(d - 1.0 + 2.0 * (1 - q["push"])) / 0.35, 0, 1)
        rgb += (slit * calm * alive * (0.10 + 0.4 * h.level + 0.9 * gleam * q["push"]))[:, None] * c["chrome"]
        edge = np.clip(1.4 - np.abs(y - height) / 0.06, 0, 1) * (np.abs(d) < 1.0) * q["post"]
        rgb += (edge * calm * alive * (0.4 + 0.6 * q["stab"]))[:, None] * c["chrome"]
        # brake lights on every stop
        tail = np.clip(1.5 - np.abs(d + 1.05) / 0.09, 0, 1)
        rgb += (tail * calm * alive * (0.35 + 0.65 * q["stab"]))[:, None] * c["red"]
    rgb += (street * alive * (1 - 0.65 * storm))[:, None] * c["bone"]

    # --- the snare slams one front post, then the other, in hard bars from the middle out
    side = np.where(x > 0, 1, 0) == q["stabs"] // 2 % 2
    reach = 1.35 * q["snare"] ** 0.7
    slam = side * q["post"] * q["front"] * (np.abs(y) < reach) * (q["outer"] == 0) * q["snare"]
    rgb += (slam * s.drive * alive * (0.75 - 0.2 * storm))[:, None] * c["bone"]

    if storm > 0.02:
        # --- lamps on: it swings round, quickest on each stab
        turning = 1 if s.drops % 2 else -1
        wide = 0.32 if s.drops < 2 else 0.48
        q["swing"] = (q["swing"] + turning * beats * TAU / 16 * (0.6 + 1.6 * q["push"])) % TAU
        a = (q["turn"] - q["swing"]) * turning
        beam = np.zeros_like(x)
        fins = np.ones_like(x)
        red = np.zeros_like(x)
        for k in range(2):
            b = (a - k * np.pi + np.pi) % TAU - np.pi
            beam = np.maximum(beam, np.abs(b) < wide * (1 + 0.3 * q["stab"]))
            trail = (-b) % TAU  # how far behind the headlights
            red = np.maximum(red, (1 - 0.75 * (trail - wide - 0.35)) * (trail > wide + 0.35) * (trail < wide + 1.15))
            # two sharp fins, narrower the higher they go
            for m in (0.0, 0.34):
                fins *= 1 - (np.abs(b + m - 0.17) < 0.05 * (1.35 - y) * 0.7)
        beam *= fins
        low = (q["outer"] > 0) | q["post"]
        rgb += (red * low * storm * alive * (0.45 + 0.55 * q["stab"]))[:, None] * c["red"]
        rgb *= (1 - 0.9 * beam * storm)[:, None]
        rgb += (beam * storm * alive * (0.7 + 0.3 * q["stab"]))[:, None] * c["lamp"]
        # the two bars it throws down the floor, running on up the front posts with each stab
        run = np.where(q["floor"] > 0, 1.0, q["post"] * q["front"] * (y < -1.3 + 2.8 * q["stab"]) * (q["outer"] == 0))
        rgb += (0.9 * run * storm * alive * (0.5 + 0.5 * q["stab"]))[:, None] * c["lamp"]
        # its first glare: a black car-shaped hole in a white front
        if q["flash"] > 0.05:
            hole = (np.abs(x) < 1.0) & (y < 0) | (q["outer"] == 0) & (np.abs(y) < 0.95) | (np.abs(np.abs(x) - 0.65) < 0.14)
            rgb += (q["front"] * ~hole * q["flash"] * 0.8)[:, None] * c["lamp"]
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
