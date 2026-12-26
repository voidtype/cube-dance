"""Kallisto, the most cratered moon there is, and the planet it circles. Each snare is an impact on the front of the
cube: two rings of dirty ice race out, freeze where they stop and stay carved there under the next ones. The kick
shakes every frozen ring. In the breakdown the impacts are slow, wide and far apart.

At the drop the ground tips away and a gigantic cream and rust striped planet rises over the edge until its limb
stands high on the posts. The kick drags its cream zones round, the bass makes the rust belts boil, and the snares
now burn dark bruises with glowing rims into the cloud. Its axis leans over and its great red spot comes round as the
scenes change, and from the second drop on the moon itself crosses in front, a black ball with a rim of ice.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kallisto", "artist": "Camo & Krooked & Mefjus", "bpm": 175, "seconds": 345}
SWATCHES = {"ice": "#9fc3da", "fresh": "#eaf8ff", "dust": "#5b4a58", "cream": "#ffd59a", "rust": "#c9430f",
            "spot": "#ff2a08", "air": "#ffb060"}
RINGS = 4
# Bands from pole to pole: (height where it ends, kind), 0 dark, 1 cream, 2 rust
BANDS = ((-1.80, 2), (-1.36, 0), (-0.95, 1), (-0.84, 0), (-0.42, 2), (-0.30, 0), (0.15, 1), (0.27, 0), (0.70, 2),
         (0.82, 0), (1.25, 1), (1.36, 0), (1.80, 2))
FINE = 128  # table steps in a metre


def setup(cube):
    heights = np.arange(-2 * FINE, 2 * FINE) / FINE
    kind = np.zeros(len(heights), int)
    below = -9.0
    for end, k in BANDS:
        kind[(heights >= below) & (heights < end)] = k
        below = end
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    st = {
        "hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
        "cream": (kind == 1).astype(np.float32), "rust": (kind == 2).astype(np.float32),
        "front": z > 1.0,
        "near": np.where(z > 1.0, 1.0, 0.65).astype(np.float32), "round": 0.10 * x * x + 0.10 * (1.3 - z), "rng": cube.rng,
        "far": np.full((RINGS, cube.n), 9.0, np.float32), "age": np.full(RINGS, 99.0), "size": np.ones(RINGS),
        "slow": np.ones(RINGS), "next": 0, "wait": 9.0, "shake": 0.0, "spin": 0.0, "lean": 0.0, "boil": 0.0,
        "tip": 0.0, "moon": 0.0, "scar": np.zeros((2, 2)), "scars": np.full(2, 99.0), "mark": 0,
    }
    for size in (0.95, 0.6, 0.8):  # it has been hit before
        impact(st, cube, size, 1.0)
    st["age"][:3] = (3, 4, 5)
    return st


def impact(st, cube, size, slow):
    """A new hit somewhere on the front face, over the oldest one."""
    k, rng = st["next"], st["rng"]
    a = rng.uniform(0, 2 * np.pi)
    cx, cy = np.cos(a), np.sin(a)
    big = 1.15 / max(abs(cx), abs(cy))
    off = np.square(st["x"] - cx * big) + np.square(st["y"] - cy * big) + np.square((st["z"] - 1.2) * 0.8)
    st["far"][k] = np.sqrt(off)
    st["age"][k], st["size"][k], st["slow"][k] = 0.0, size, slow
    st["next"], st["wait"] = (k + 1) % RINGS, 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    if f.discontinuity:
        st["age"][:] = 6.0
        st["scars"][:] = 99.0
    st["age"] += step
    st["scars"] += step
    st["wait"] += step
    planet = s.drops > 0 and s.storm > 0.45
    low = s.drive < 0.45

    # What hits, and when
    if low and st["wait"] > 4 and (ear.snap or ear.kick or h.note):
        impact(st, f.cube, st["rng"].uniform(1.1, 1.8), 5.0)
    elif not low and ear.snap and st["wait"] > 1.5:
        impact(st, f.cube, st["rng"].uniform(0.75, 1.25), 0.7)
    if ear.kick:
        st["shake"] = 1.0
    if ear.snap and planet:
        k = st["mark"]
        side = 1 if k % 2 else -1
        st["scar"][k] = (side * 1.12, st["rng"].uniform(-0.9, 0.5))
        st["scars"][k] = 0.0
        st["mark"] = (k + 1) % 2
    st["shake"] *= np.exp(-step / 0.4)
    st["spin"] += step * (0.22 + 0.9 * st["shake"])
    st["boil"] += step * (0.15 + 0.8 * h.level)
    st["moon"] += step / 16
    shake = st["shake"]
    build = float(np.clip(1 - s.togo / 16, 0, 1)) if s.togo < 90 else 0.0
    st["tip"] += (build - st["tip"]) * (1 - np.exp(-step / 1.0))

    # The horizon. In the ice it's far below; at the drop the limb climbs the posts.
    scene = (s.scene + s.drops) % 4
    goal = (0.0, 0.42, -0.12, -0.5)[scene] if planet else 0.0
    st["lean"] += (goal - st["lean"]) * (1 - np.exp(-step / 2.5))
    rise = 1 - np.exp(-s.since / 0.6) if planet else 0.0
    limb = float(-1.3 + 2.4 * rise + 0.06 * shake)

    # Frozen rings, two to a crater
    grow = 1 - np.exp(-st["age"] / st["slow"] * 1.6)
    ice = np.zeros(len(x), np.float32)
    hot = np.zeros(len(x), np.float32)
    for k in range(RINGS):
        if st["age"][k] > 60:
            continue
        r = float(st["size"][k] * grow[k] * (1 + 0.07 * shake))
        old = float(np.exp(-st["age"][k] / 22))
        gap = np.abs(st["far"][k] - r)
        inner = np.abs(st["far"][k] - r * 0.5)
        ring = np.maximum(np.clip(2.2 - gap / 0.085, 0, 1), 0.7 * np.clip(2.0 - inner / 0.065, 0, 1))
        young = float(np.exp(-st["age"][k] / st["slow"][k]))
        ice = np.maximum(ice, ring * (0.55 + 0.45 * young) * old)
        hot = np.maximum(hot, ring * young)
    ice *= st["near"] * float(0.85 + 0.5 * s.drive * shake + 0.2 * low)
    # Dirty ground glow, leaning as the drop comes
    ground = np.clip((-0.55 - (y + x * 0.9 * st["tip"])) * 6, 0, 1) * front * float(0.22 + 0.35 * ear.rumble)

    if planet:
        ca, sa = float(np.cos(st["lean"])), float(np.sin(st["lean"]))
        u, v = x * ca + y * sa, y * ca - x * sa
        # A curved limb: lower at the sides of the disc and towards the back
        top = limb - st["round"]
        body = np.clip((top - y) * 14, 0, 1)
        whole = float(1 + 0.35 * np.exp(-s.since / 6))  # it arrives blazing
        swirl = 0.06 * np.sin(2.6 * (u + z) - st["spin"] * 2.6) + 0.03 * np.sin(5.3 * (u - z) + st["boil"] * 4)
        drift = 0.25 * np.sin(st["boil"] * 0.5) if scene == 3 else 0.0
        row = np.clip(((v + swirl + drift) * FINE + 2 * FINE).astype(np.int32), 0, 4 * FINE - 1)
        streak = 0.85 + 0.15 * np.sin(7 * (u + 0.6 * z) - st["spin"] * 9)
        cream = st["cream"][row] * streak * float(0.62 + 0.38 * shake)
        rust = st["rust"][row] * float(0.55 + 0.75 * h.level) * (1.7 - streak)
        depth = np.where(front, np.float32(1), np.float32(0.5))
        cream *= whole * body * depth * np.where(front, 1.0, 0.0 if scene % 2 else 0.8)
        rust *= whole * body * depth
        # The great red spot comes round
        eye = np.zeros(len(x), np.float32)
        if scene in (2, 3):
            sx = (st["spin"] * 0.45 % 1.0) * 4.4 - 2.2
            d = np.sqrt(np.square((u - sx) / 0.62) + np.square((v + 0.95) / 0.36))
            eye = np.clip((1 - d) * 8, 0, 1) * front * body
            rim = np.clip(1.6 - np.abs(d - 1.15) / 0.12, 0, 1) * front * body
            cream = cream * (1 - eye) + rim * 0.8
            rust *= 1 - eye
        for k in range(2):
            age = st["scars"][k]
            if age < 5:
                sx, sy = st["scar"][k]
                d = np.hypot(x - sx, y - sy)
                r = 0.42 * (1 - np.exp(-age / 0.2))
                hole = np.clip((r - d) * 14, 0, 1) * np.clip(5 - age, 0, 1)
                rim = np.clip(1.6 - np.abs(d - r) / 0.09, 0, 1) * np.exp(-age / 1.2) * front
                cream *= 1 - hole
                rust *= 1 - hole
                hot = np.maximum(hot, rim)
                ice = np.maximum(ice * (1 - hole), rim)
        air = np.clip(1.5 - np.abs(y - top) / 0.05, 0, 1) * np.where(front, 1.0, 0.4)
        sky = np.clip((y - top) * 14, 0, 1)
        ice = np.where(hot > 0.6, ice, ice * sky)
        ground *= 0
        if s.drops > 1:  # the moon crosses
            mx = 1.9 * np.sin(st["moon"] * 2 * np.pi)
            my = 0.95 * np.cos(st["moon"] * 4 * np.pi)
            d = np.sqrt(np.square(x - mx) + np.square(y - my) + np.square(z - 1.2))
            dark = np.clip((d - 0.42) * 14, 0, 1)
            cream, rust, eye, air, ice = (v_ * dark for v_ in (cream, rust, eye, air, ice))
            ice = np.maximum(ice, np.clip(1.6 - np.abs(d - 0.44) / 0.06, 0, 1))
        rgb += cream[:, None] * c["cream"]
        rgb += rust[:, None] * c["rust"]
        rgb += eye[:, None] * c["spot"]
        rgb += air[:, None] * c["air"]

    hot = np.clip(hot, 0, 1)[:, None]
    rgb += ice[:, None] * (c["ice"] + (c["fresh"] - c["ice"]) * hot)
    rgb += ground[:, None] * c["dust"]
    rgb *= max(s.light, 0.3 * s.hero_light) * (1 - 0.35 * build)
    np.clip(rgb, 0, 1, out=rgb)
