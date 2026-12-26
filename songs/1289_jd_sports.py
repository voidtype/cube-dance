"""The stockroom of a high street shoe shop. The front of the cube is a wall of matching boxes: thin cheap-white
edges, one lime size sticker each, and lids that pop in turn on the beat. Somebody wants the pink one in the
middle. It's tugged on every bass note, a bit further each time, and the wall leans with it and holds. The drop
brings the lot down: boxes in lime and hazard pink tumble lid over box down the front posts and heap up along the
floor. Every eight bars the staff try something else: a conveyor that shoves the whole wall round one box a beat,
or every lid in the shop flapping at once. The second time it comes down off the sides as well.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "jd sports", "artist": "counsel pop", "bpm": 126.0, "seconds": 255}
SWATCHES = {"tube": "#dfe8ff", "lime": "#a4ff00", "hazard": "#ff1470", "card": "#5c6680"}
KNOBS = {"mess": Knob(1.0, 0.3, 1.5), "stickers": Knob(1.0, 0.0, 1.5)}
PADS = {"topple": Pad("fire", "hazard")}
BOX = 0.45  # metres, six to a side
MANY = 14


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    rng = cube.rng
    # A shelf number for every light: 24 boxes round the front, 24 round the back, 6 on each rail between
    u, v = (x + 1.35) / BOX, (y + 1.35) / BOX
    ring = np.select([(y >= np.abs(x)), (x >= np.abs(y)), (-y >= np.abs(x))], [u, 6 + (6 - v), 12 + (6 - u)], 18 + v)
    ends = np.abs(z) > 0.95
    shelf = np.where(ends, np.clip(ring, 0, 23.999) + 24 * (z < 0),
                     48 + 6 * (2 * (x > 0) + (y > 0)) + np.clip((1.35 - z) / BOX, 0, 5.999))
    stock = np.zeros(72, int)  # 0 dark, 1 white, 2 lime, 3 pink, never two alike side by side
    for i in range(1, 72):
        stock[i] = (stock[i - 1] + rng.integers(1, 4)) % 4
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "p": p, "x": x, "y": y, "z": z,
            "front": z > 0.95, "ends": ends, "shelf": shelf.astype(np.float32), "stock": stock,
            "base": np.where(ends, 24.0 * (z < 0), 48 + 6.0 * (2 * (x > 0) + (y > 0))),
            "size": np.where(ends, 24.0, 6.0),
            "tug": 0.0, "speed": 0.0, "pull": 1.0, "worn": 0.0, "heap": 0.0, "belt": 0.0, "belt_to": 0.0, "next": 0,
            "age": np.full(MANY, 99.0), "from": np.zeros((MANY, 3), np.float32), "roll": np.zeros(MANY),
            "yaw": np.zeros(MANY), "kind": np.arange(MANY) % 2, "late": 9.0}


def topple(st, rng, sides):
    """One more box comes off the top shelf, mostly down a front post."""
    i = st["next"] % MANY
    st["next"] += 1
    n = st["next"]
    if sides and n % 3 == 0:
        spot = (1.15 * (-1) ** (n // 3), 1.75, float(rng.uniform(-1.2, 0.4)))
    elif n % 4 == 1:
        spot = (float(rng.uniform(-0.6, 0.6)), 1.75, 1.12)
    else:
        spot = (1.12 * (-1) ** n, 1.75, 1.12)
    st["from"][i] = spot
    st["age"][i], st["kind"][i] = 0.0, n // 2 % 2
    st["roll"][i], st["yaw"][i] = rng.choice([-1, 1]) * rng.uniform(1.4, 2.6), rng.uniform(-0.4, 0.4)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["age"][:] = 99.0
        st.update(tug=0.0, speed=0.0, worn=0.0, heap=0.0)
    drive, storm = s.drive, s.storm
    squeeze = float(np.clip(1 - s.togo / 14, 0, 1)) if s.togo < 90 else 0.0
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    falling = storm > 0.5
    scene = s.scene % 4 if falling else -1   # 0 and 2 topple, 1 conveyor, 3 lids

    # --- the tug of war over the middle box, on a spring ---
    if h.note and not falling:
        st["worn"] = min(1.0, st["worn"] + 0.012)
        st["pull"] = -st["pull"]
        st["speed"] += st["pull"] * (1.6 + 3.0 * st["worn"] + 2.5 * squeeze)
    if s.drop:
        st["worn"] = 0.0
    left = beats
    while left > 1e-6:
        step = min(left, 0.03)
        st["speed"] += (-90 * st["tug"] - 7 * st["speed"]) * step
        st["tug"] = float(np.clip(st["tug"] + st["speed"] * step, -0.7, 0.7))
        left -= step

    # --- the wall ---
    lean = st["tug"] * np.exp(-1.6 * np.abs(x)) * front
    st["belt"] += (st["belt_to"] - st["belt"]) * (1 - np.exp(-beats / 0.12))
    if ear.beat and scene == 1:
        st["belt_to"] += -1.0 if f.reverse else 1.0
    along = (st["shelf"] - st["base"] - lean / BOX * np.sign(y) - st["belt"]) % st["size"]
    number = along.astype(int)
    part = along - number
    cell = (number + st["base"].astype(int)) % 72
    line = (np.abs(part - 0.5) > 0.40)
    wall = 1 - storm if scene != 1 else 1.0
    kick = ear.thump * drive
    if wall > 0.02:
        hold = wall * alive * (1 - 0.72 * squeeze)
        rgb += c["tube"] * (line * hold * np.where(front, 0.75, 0.22 * ear.thump * drive))[:, None]
        sticker = np.abs(part - 0.70) < 0.09
        rgb += c["lime"] * (sticker * hold * k["stickers"] * np.where(front, 0.9, 0.25))[:, None]
        if scene != 1:
            # Lids pop two boxes apart, a different set each beat. With no beat, one torch goes along the shelf.
            if drive > 0.3:
                pop = (cell + ear.beats) % 3 == 0
                flap = pop * (part < 0.25 + 0.65 * ear.thump) * (0.30 + 0.45 * kick)
                rgb += c["tube"] * (flap * hold * np.where(front, 1.0, 0.30))[:, None]
                alt = (cell + ear.beats) % 6 == 1
                rgb += c["lime"] * (alt * front * ear.crack * drive * hold * 0.9)[:, None]
            else:
                st["belt_to"] = st["belt"] = round(st["belt"])
                torch = np.abs((st["shelf"] - 0.5 * f.t / s.span) % 24 - 12)
                rgb += c["tube"] * (front * (torch < 2.0) * hold * 0.55)[:, None]
                rgb += c["card"] * (front * hold * 0.24)[:, None]

    # --- everything the staff try during the chorus ---
    if falling and scene in (1, 3):
        kind = st["stock"][cell]
        if scene == 3:
            kind = (kind + ear.beats) % 4
            show = part < 0.35 + 0.65 * max(ear.thump, ear.crack)
        else:
            show = ~line
        power = storm * alive * np.where(front, 1.0, 0.4 * (cell % 2))
        rgb += c["lime"] * ((kind == 2) * show * power * (0.65 + 0.35 * ear.thump))[:, None]
        rgb += c["hazard"] * ((kind == 3) * show * power * (0.65 + 0.35 * h.level))[:, None]
        rgb += c["tube"] * ((kind == 1) * show * front * power * 0.8 * ear.crack)[:, None]

    # --- the collapse ---
    st["late"] += beats
    if s.drop or f.pad["topple"].pressed:
        for _ in range(5):
            topple(st, rng, s.drops >= 2)
        st["age"][st["age"] < 0.01] = np.linspace(0, 1.1, int((st["age"] < 0.01).sum()))
        st["heap"] = 0.25
    if scene in (0, 2) and (ear.kick or ear.snap or ear.beat) and st["late"] > 0.3:
        topple(st, rng, s.drops >= 2 or scene == 2)
        topple(st, rng, False)
        st["late"] = 0.0
    before = st["age"].copy()
    st["age"] += beats
    landed = int(((before < 1.9) & (st["age"] >= 1.9)).sum())
    aim = 0.10 if not falling else 1.0
    st["heap"] = float(np.clip(st["heap"] + 0.035 * landed - beats * (0.004 if scene in (0, 2) else 0.06), 0, aim if falling else 1.0))

    if st["heap"] > 0.02 and scene in (0, 2, -1):
        # What has landed: a crooked pile, jumping with each kick
        a, b = np.floor((x + 0.25 * y + z) / BOX + 9).astype(int), np.floor((y + 0.12 * x) / BOX + 9).astype(int)
        top = -1.35 + 0.42 + 0.9 * st["heap"] + 0.16 * ((a * 7) % 3 - 1) + 0.12 * kick
        pile = (y < top) * np.where(front, 1.0, 0.35 * (s.drops >= 2)) * min(1.0, 3 * st["heap"]) * alive
        pink = (a + b) % 2 == 0
        seam = np.abs(((y + 0.12 * x) / BOX + 9) % 1 - 0.5) > 0.42
        body = np.where(pink[:, None], c["hazard"], c["lime"]) * (0.55 + 0.45 * kick)
        rgb += np.where(seam[:, None], c["tube"] * 0.6, body) * pile[:, None]

    size = 0.36 * (0.85 + 0.15 * k["mess"]) * f.size
    for i in np.flatnonzero(st["age"] < 2.0):
        gone = float(st["age"][i])
        spot = st["from"][i]
        high = spot[1] - 0.35 * gone - 0.62 * gone * gone
        turn = st["roll"][i] * gone
        near = np.flatnonzero((np.abs(x - spot[0]) < 0.62) & (np.abs(y - high) < 0.62) & (np.abs(z - spot[2]) < 0.55))
        if not len(near):
            continue
        u, v = x[near] - spot[0], y[near] - high
        co, si = np.cos(turn), np.sin(turn)
        u, v = u * co + v * si, v * co - u * si
        shape = (np.abs(u) < size * 1.15) & (np.abs(v) < size)
        lid = shape & (v > size * 0.45)
        tone = c["hazard"] if st["kind"][i] else c["lime"]
        spare = c["tube"]
        rgb[near] = np.where(shape[:, None], np.where(lid[:, None], spare * 0.95, tone), rgb[near])

    rgb *= s.light

    # --- the pink box in the middle, last, so it's always what you see ---
    if not falling:
        wide = np.abs(x - st["tug"]) < BOX * 0.55
        high = front & (np.abs(y) > 0.95)
        shine = (0.55 + 0.45 * h.level) * alive * s.hero_light
        block = high & wide
        rgb[block] = c["hazard"] * shine
        # How far it has worked loose shows as a gap on either side
        gap = high & ~wide & (np.abs(x - st["tug"]) < BOX * 0.55 + 0.12 + 0.15 * st["worn"])
        rgb[gap] = 0
    f.light("topple", c["hazard"], 0.3 + 0.7 * st["worn"])
