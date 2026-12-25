"""Honey, chilli and lime: three liquids that share a jar and refuse to mix.

Each has its own thickness. Honey hangs from a corner on a thread and takes bars to fall, chilli
runs, lime darts. The growling bass is the hero: every note spits a ragged splat onto the frame,
which sticks, then dribbles away as slowly as that liquid does. Where two liquids meet there's
always a black seam, like oil and water.
Intro: one thread of honey down one post, then chilli and lime join. Breakdown: honey, slow, while
a thin blade cuts through a lime and chilli simmers along the floor. Drop: the jar bursts from three
corners as three shells, then the liquids slosh as three tilting layers, get shaken up and down
the edges, and clot into three blobs. At the second drop somebody turns the jar upside down, so
everything drips upwards. At the third it lies on its side and rolls over every eight bars.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Lekker - Posij Remix", "artist": "Hustle Athletics/Posij", "bpm": 140, "seconds": 234}
SWATCHES = {"honey": "#ff8a00", "chilli": "#ff0a04", "lime": "#62ff00", "zest": "#f2ffb8"}
KNOBS = {"spit": Knob(1.0, 0, 1.4), "runny": Knob(1.0, 0.4, 2.5)}
PADS = {"spit": Pad("fire", "chilli"), "tip the jar": Pad("fire", "honey")}

NAMES = ("honey", "chilli", "lime")
FALL = (7.0, 3.0, 1.5)       # beats for a drip to run the length of an edge
FAT = (0.17, 0.10, 0.06)     # how thick each one lies, in metres
STIFF, DAMP = np.array([1.6, 5.0, 9.0]), np.array([0.9, 1.0, 1.3])  # how each sloshes, per beat
DOWNS = ((1, -1), (0, 1), (2, -1), (0, -1), (2, 1))   # axis and way the jar can lie


def lie(s, axis, sign):
    """Which way is down. Everything that drips asks this."""
    xyz = s["xyz"]
    s["axis"], s["sign"] = axis, sign
    a, b = [i for i in range(3) if i != axis]
    s["down"], s["a"], s["b"] = xyz[:, axis] * sign, xyz[:, a], xyz[:, b]
    s["ab"] = (a, b)
    s["side"] = (np.abs(s["a"]) > 1.12) & (np.abs(s["b"]) > 1.12)  # the four edges that run down
    s["quad"] = (s["a"] > 0) * 2 + (s["b"] > 0)


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    mag = np.abs(xyz)
    s = {"hero": Hero("bass", 45, 260), "score": Score(), "xyz": xyz, "run": run, "runs": len(cube.runs),
         "along": mag.argmin(axis=1), "corner": np.array(cube.corners), "grain": cube.rng.random(cube.n),
         "drips": [], "splats": [], "turn": 0, "tilt": np.zeros((3, 2)), "speed": np.zeros((3, 2)),
         "slug": np.zeros(3), "slugv": np.zeros(3), "way": 1.0, "burst": 99.0, "wander": 0.0,
         "puff": np.zeros(3), "beats": 0, "lastscene": 0, "acts": 0, "armed": True, "wild": 0.0, "simmer": np.zeros(cube.n, np.float32),
         "ends": np.asarray(cube.corner_xyz), "next": 0.0}
    s["lanes"] = [np.flatnonzero((s["along"] == i) & ~s["corner"]) for i in (1, 0, 2)]
    lie(s, 1, -1)
    crack(s)
    return s


def paint(rgb, c, amount):
    lit = np.flatnonzero(amount > 0.004)
    rgb[lit] += c * amount[lit, None]


def nearest(gap):
    """Whose light is it, and how far off is the runner-up? Three columns, no sorting."""
    a, b, e = gap.T
    low, high = np.minimum(a, b), np.maximum(a, b)
    return np.where(e < low, 2, np.where(b < a, 1, 0)), np.maximum(low, np.minimum(high, e)) - np.minimum(low, e)


def crack(s):
    """Where the three shells of a burst start: one low corner, two high ones."""
    ends = s["ends"]
    height = ends[:, s["axis"]] * s["sign"]
    # Told apart by the jar's own sides, so it's three different corners whichever way it lies
    near = lambda a, b: np.abs(ends[:, s["ab"]] - np.array((a, b))).sum(1) * 0.01
    starts = (np.argmax(height - near(0.2, -1.3)), np.argmin(height + near(1.3, 1.3)),
              np.argmin(height + near(-1.3, 1.3)))
    s["far"] = np.stack([np.linalg.norm(s["xyz"] - ends[e], axis=1) for e in starts], 1).astype(np.float32)
    s["owner"], apart = nearest(s["far"])
    s["split"] = apart > 0.14


def spit(f, s, power, double):
    """A bass note: the next liquid hits the frame somewhere on the high side."""
    rng, k = f.cube.rng, s["turn"] % 3
    s["turn"] += 1
    high = np.flatnonzero((s["down"] < 0.1) & s["side"]) if rng.random() < 0.65 else np.flatnonzero(s["down"] < -1.1)
    at = s["xyz"][high[int(rng.integers(len(high)))]].copy()
    for part in range(1 + double):  # in the drop some of it flies right across the jar
        d = s["xyz"] - at
        square = np.square(d).sum(1)
        far = np.sqrt(square) * (0.65 + 1.0 * rng.random(s["runs"])).astype(np.float32)[s["run"]]  # ragged fingers
        along = d[:, s["axis"]] * s["sign"]
        beside = np.sqrt(np.maximum(square - along**2, 0))
        s["splats"] = s["splats"][-6:] + [[-0.12 * part, k, far, along, beside, power * (1 - 0.35 * part)]]
        for i in s["ab"]:
            at[i] = -at[i]
    angle = rng.random() * 2 * np.pi
    s["speed"] += np.array([np.cos(angle), np.sin(angle)]) * np.array([0.7, 1.5, 2.6])[:, None] * power
    s["way"] = -s["way"]
    s["puff"][k] = 1.0


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, dt = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["drips"].clear(), s["splats"].clear()
        s["burst"], s["wild"], s["acts"], s["armed"] = 99.0, 0.0, 0, True
        s["tilt"][:] = s["speed"][:] = 0
        lie(s, 1, -1)
    alive = min(1.0, 3 * f.energy)
    # The jar bursts each time the heavy part comes back, even after a short rest
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    s["armed"] = s["armed"] or s["burst"] > 40 and sc.storm < 0.6 and not chorus
    back = s["acts"] and s["armed"] and ear.beat and (chorus or not song and sc.storm > 0.65)
    burst = s["burst"] > 40 and s["armed"] and bool(sc.drop or back)
    if burst:
        s["acts"] += 1
        s["armed"] = False
    wild = burst or s["burst"] < 20 or (chorus and f.energy > 0.15 and s["acts"] > 0) or sc.storm > 0.62
    s["wild"] = 1.0 if burst else s["wild"] + (wild - s["wild"]) * (1 - np.exp(-dt / 1.0))
    storm = s["wild"]
    calm = 1 - sc.drive
    dt_run = dt * f.knob["runny"] * (0 if f.freeze else 1)

    # --- which way up is the jar? ------------------------------------------------
    if burst:
        s["burst"] = 0.0
        s["drips"].clear(), s["splats"].clear()
        lie(s, *((1, -1), (1, 1), DOWNS[1])[min(s["acts"], 3) - 1])
        crack(s)
    elif s["acts"] >= 3 and sc.scene != s["lastscene"] and storm > 0.5 or f.pad["tip the jar"].pressed:
        s["drips"].clear()
        lie(s, *DOWNS[int(sc.scene) % 5])
    elif sc.calm > 6 and (s["axis"], s["sign"]) != (1, -1):
        s["drips"].clear()
        lie(s, 1, -1)  # a breakdown stands it up again
    s["lastscene"] = sc.scene
    s["burst"] += dt
    down = s["down"]

    # --- drips, each at its own pace ---------------------------------------------
    s["next"] -= dt
    act = 3 if s["acts"] else min(3, sc.opened // 16)
    if s["next"] <= 0 and alive > 0.2 and storm < 0.6:
        n = s["beats"] = s["beats"] + 1
        k = 0 if act == 0 or calm > 0.5 else n % min(3, act + 1)
        s["drips"] = s["drips"][-5:] + [[(0, 3, 1, 2)[n % 4], k, 0.0]]
        s["next"] = 4.0 if act < 2 or calm > 0.5 else 2.0
    for one in s["drips"]:
        quad, k, age = one
        one[2] = age = age + dt_run / FALL[k]
        front = -1.3 + 2.6 * min(age, 1.0) ** 2.2
        here = s["side"] & (s["quad"] == quad)
        fade = np.clip(1.9 - age, 0, 1)
        blob = here * inside(np.abs(down - front) - FAT[k] * (1.2 + 0.6 * (age < 1)))
        thread = here * (down < front) * (down > front - (0.35 + 1.4 * age)) * np.clip(1.2 - 0.9 * age, 0, 1)
        paint(rgb, c[NAMES[k]], (blob * 1.0 + thread * 0.22) * fade * alive * (1 - storm))
        if age > 1:  # it lands and creeps out along the floor
            a, b = np.sign(quad // 2 - 0.5) * 1.3, np.sign(quad % 2 - 0.5) * 1.3
            creep = np.abs(s["a"] - a) + np.abs(s["b"] - b)
            paint(rgb, c[NAMES[k]], (down > 1.12) * inside(creep - 1.9 * (age - 1) ** 0.6) * fade * 0.8 * alive * (1 - storm))
    s["drips"] = [d for d in s["drips"] if d[2] < 1.9]

    # --- the breakdown: a blade through a lime, and chilli on the simmer ----------
    s["wander"] += dt * (0.10 + 0.25 * storm)
    w = s["wander"]
    if calm > 0.3:
        soft = calm * alive * min(1.0, sc.calm / 6)
        blade = slab(turned(s["xyz"], 1.1 * w, 0.9 + 0.5 * np.sin(w), 0), 0.02)
        paint(rgb, c["lime"], skin(blade, 0.07) * 0.75 * soft)
        s["simmer"] *= np.exp(-dt / 0.7)
        if f.dt > 0:
            pop = f.cube.rng.random(s["runs"]) < (0.25 + 1.6 * ear.lift) * dt
            s["simmer"] = np.maximum(s["simmer"], (pop[s["run"]] & (down > 0.95 - 1.3 * ear.lift)).astype(np.float32))
        paint(rgb, c["chilli"], s["simmer"] ** 1.5 * 0.8 * soft)

    # --- springs: thick things answer late, thin ones wobble ----------------------
    if f.dt > 0:
        step = min(dt, 0.15)
        s["speed"] += (-STIFF[:, None] * s["tilt"] - DAMP[:, None] * s["speed"]) * step
        s["tilt"] = np.clip(s["tilt"] + s["speed"] * step, -0.75, 0.75)
        s["slugv"] += (STIFF * 5 * (s["way"] * np.array([1, -1, 1]) * 0.62 - s["slug"]) - 3.2 * s["slugv"]) * step
        s["slug"] = np.clip(s["slug"] + s["slugv"] * step, -1.0, 1.0)
        s["puff"] *= np.exp(-dt / 0.6)
    world = storm * np.clip((s["burst"] - 1.6) * 2, 0, 1) * alive
    push = 0.5 + 0.5 * max(ear.thump, h.level * 0.7)
    scene = (sc.scene + (s["acts"] >= 2) + (s["acts"] >= 3)) % 3
    if world > 0.01:
        if scene == 0:  # three layers sloshing in the jar, honey at the bottom
            gap = np.stack([np.abs(down - rest - s["tilt"][k, 0] * s["a"] - s["tilt"][k, 1] * s["b"]) - fat
                            for k, (rest, fat) in enumerate(((0.80, 0.20), (0.05, 0.12), (-0.70, 0.06)))], 1)
        elif scene == 1:  # shaken: each liquid owns the edges of one direction and slams along them
            gap = np.full((f.cube.n, 3), 9.0, np.float32)
            for k in range(3):
                on = s["lanes"][k]
                gap[on, k] = np.abs(s["xyz"][on, (1, 0, 2)[k]] - s["slug"][k]) - (0.5, 0.38, 0.26)[k]
        else:  # clots: three blobs that shoulder each other round the jar
            gap = np.stack([ball(s["xyz"] - np.float32(1.12) * np.array([np.sin(2.2 * w + 2.1 * k), np.sin(1.3 * w + 2.4 * k + 1),
                                                             np.cos(1.8 * w + 2.1 * k)], np.float32), 0.98 + 0.25 * s["puff"][k])
                            for k in range(3)], 1)
        mine, apart = nearest(gap)
        seam = apart > 0.09  # they won't touch
        for k in range(3):
            body = inside(gap[:, k]) * (mine == k) * seam
            if scene == 2:  # a bright rind, and a dim middle
                body = body * (0.45 + 1.15 * (gap[:, k] > -0.24))
            paint(rgb, c[NAMES[k]], body * world * push * 1.35)

    # --- the jar bursts: three shells that stop dead where they meet ----------------
    if s["burst"] < 2.4:
        grow = 2.9 * (1 - np.exp(-1.3 * s["burst"]))
        for k in range(3):
            d = s["far"][:, k] - grow
            shell = (d < 0) * (d > -(1.15, 0.9, 0.7)[k])
            paint(rgb, c[NAMES[k]], shell * (s["owner"] == k) * s["split"] * np.clip(2.4 - s["burst"], 0, 1) * 1.6)
    rgb *= (1 - 0.65 * s["puff"].max() * storm) * sc.light

    # --- the hero: the bass spits -----------------------------------------------------
    if h.note and alive > 0.2 or f.pad["spit"].pressed:
        spit(f, s, 0.45 + 0.55 * storm, storm > 0.5)
    for one in s["splats"]:
        age, k, far, along, beside, power = one
        one[0] = age = age + dt_run
        if age <= 0:
            continue  # still in the air
        size = (1.3, 1.1, 0.95)[k] * power * (1 - np.exp(-age / 0.07)) * (1 + 0.25 * h.level * (one is s["splats"][-1]))
        life = (3.6, 2.6, 1.9)[k]
        fade = np.clip(1 - age / life, 0, 1)
        blot = inside(far - size * fade**0.4)
        run = 1.5 * (age / life) ** 1.5 * power  # then it lets go and dribbles
        dribble = (beside < 0.12) * (along > 0) * inside(along - run) * (along > run - 0.5)
        amount = np.maximum(blot * (0.35 + 0.75 * np.exp(-age / 0.5)), dribble * 0.8) * fade
        amount *= f.knob["spit"] * sc.hero_light * alive * (0.5 + 0.5 * storm)
        here = amount > 0.02  # a splat covers what's under it, it doesn't blend
        rgb[here] *= (1 - np.minimum(1, amount[here] * 1.6))[:, None]
        paint(rgb, c[NAMES[k]], amount * 1.6)
        paint(rgb, c["zest"], inside(far - 0.4 * size) * np.exp(-age / 0.12) * 0.9 * power * sc.hero_light * alive)
    s["splats"] = [o for o in s["splats"] if o[0] < (3.6, 2.6, 1.9)[o[1]]]
    if sc.togo < 1.0 and storm < 0.5:
        rgb *= np.clip(3 * sc.togo - 2, 0, 1)  # the lid goes on: a black beat before it bursts
    f.light("spit", c[NAMES[s["turn"] % 3]], 0.3 + 0.7 * h.level)
