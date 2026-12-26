"""Grinding teeth in the night. The front of the cube is a mouth: a row of blunt ivory blocks under the
roof, another over the floor, and the four front corners are long teeth that slam shut on every kick,
halfway up the posts. The bass drags the two rows sideways against each other in jerks and bulges the jaw
muscles dull red up the back; the snare sprays chalky sparks off the bite. The drop cracks the tooth: a
jagged nerve-hot line rips from the top centre down both posts to the floor, and from then on pain shoots
down it on the beat. The second time the crack goes all the way through to the back."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mat Zo - Illusion of Depth - 05 Bruxism", "artist": "", "bpm": 128.0, "seconds": 181}
SWATCHES = {"ivory": "#fff0d2", "gum": "#7a0a10", "nerve": "#ff1e2d", "hot": "#ffd0c0", "chalk": "#a9d4ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    front, back = z > 0.55, z < -0.55
    row = np.abs(y) > 0.62                               # the two rows, and what stands between them
    ahead = front & (np.abs(x) <= np.abs(z) + 0.4)
    along = np.where(ahead, x, z * np.sign(x))           # round the bend and back along the sides
    down = np.abs(np.arctan2(x, y)) / np.pi              # 0 top centre, 1 floor centre, both ways round
    deep = np.maximum(np.abs(x), np.abs(y))              # across the thickness of the frame
    zig = np.abs((down * 13) % 2 - 1) * 0.30 + 0.68 + 0.04 * np.sin(down * 97)
    return {"hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "row": row, "along": along,
            "front": front.astype(np.float32), "back": back.astype(np.float32), "down": down.astype(np.float32),
            "jag": np.clip(1.6 - np.abs(deep - zig) * 11, 0, 1).astype(np.float32), "grain": at.grain,
            "upper": y > 0, "bite": 0.0, "drag": 0.0, "slip": 0.0, "muscle": 0.0, "split": 0.0, "rip": 9.0,
            "pain": [], "spark": 0.0, "seed": 0.0, "beats": 0, "thin": 0.0, "chew": 0.0, "side": np.zeros(2),
            "held": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, x, y = s.ear, st["x"], st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["pain"], st["split"], st["rip"], st["thin"] = [], 0.0, 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    go = s.drive > 0.4
    scene = s.scene % 4 if s.drops or go else 0

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the jaw
    if ear.beat and go:
        st["beats"] += 1
        st["side"][:] = 1.0 if scene != 1 else st["side"]
        st["side"][st["beats"] % 2] = 1.0                # one scene chews left, right, left, right
        st["slip"] = 1.0
        if st["split"] > 0.4:
            st["pain"] = st["pain"][-2:] + [0.0]
    st["side"] *= np.exp(-beats / 0.42)
    st["slip"] *= np.exp(-beats / 0.25)
    ease("muscle", ear.rumble * (0.25 + 0.75 * s.drive), 0.2)
    st["chew"] += beats / 16
    # stick, then slip: the rows only slide when something pushes
    st["drag"] += beats * (0.10 + s.drive * (0.25 * ear.rumble + 1.1 * st["slip"]) * (1 if st["beats"] // 8 % 2 else -1))
    # with no weight under it the mouth clenches and goes dark, waiting
    st["held"] = st["held"] + beats if ear.rumble < 0.25 or not go else 0.0
    waiting = st["held"] > 3
    ease("thin", float(waiting), 1.2 if waiting else 0.25)
    if s.drop:
        st["split"], st["rip"], st["thin"], st["side"][:] = 1.0, 0.0, 0.0, 1.0
    elif not go:
        st["split"] *= np.exp(-beats / 3)
    elif s.drops:
        ease("split", 1.0, 2.0)
    st["rip"] += beats
    thin = st["thin"]

    shut = np.where(x < 0, st["side"][0], st["side"][1])
    slow = 0.5 + 0.5 * np.cos(2 * np.pi * st["chew"])
    gape = (0.80 - 0.74 * shut) * s.drive + (1 - s.drive) * (0.30 + 0.45 * slow)
    if scene == 2:
        gape = gape * 0.6
    tilt = (0.45 if scene == 2 else 0.18) * np.sin(2 * np.pi * st["beats"] / 8) * s.drive
    split = st["split"]
    line = tilt * np.sign(x) + 0.12 * split * np.sign(x) * (1 if st["beats"] % 2 else -1) * s.drive
    off = y - line

    # --- the teeth: blocks along the rows, long ones up the posts
    many = 4.5 if scene == 2 else 3.0
    cell = (st["along"] * many / 2 + np.where(st["upper"], st["drag"], 0.5 - st["drag"])) % 1.0
    block = np.clip(np.minimum(cell - 0.13, 0.70 - cell) * 16, 0, 1)
    long = np.clip((np.abs(off) - gape) * 16, 0, 1) * np.clip((0.60 - np.abs(y)) * 30, 0, 1)
    clench = float(st["side"].max())
    near = st["front"] + (1 - st["front"]) * 0.75 * max(0.0, clench - 0.45) * s.drive * (s.drops > 0)
    tooth = np.where(st["row"], block, long) * near
    lit = alive * (0.42 if s.drops else 0.30) * (1 + 0.70 * shut * s.drive) * (1 - 0.78 * thin) * (1 - 0.25 * split)
    rgb += c["ivory"] * (tooth * lit)[:, None]
    gum = np.clip(1.5 - np.abs(np.abs(y) - 0.63) * 24, 0, 1) * st["front"]
    rgb += c["gum"] * (gum * alive * (1 - thin) * 0.9)[:, None]

    # --- muscles: they swell up the back posts from the hinge
    swell = st["muscle"] * (1 - 0.7 * thin)
    lump = np.clip((0.15 + 0.75 * swell - np.abs(y + 0.1)) * 8, 0, 1) * st["back"]
    rgb += c["gum"] * (lump * alive * (0.4 + 0.9 * swell))[:, None]

    # --- chalk off the bite
    if ear.snap and go:
        st["spark"], st["seed"] = 1.0, float(f.cube.rng.random())
    st["spark"] *= np.exp(-beats / 0.35)
    if st["spark"] > 0.03:
        reach = 0.15 + 0.75 * (1 - st["spark"])
        dust = ((st["grain"] * 37 + st["seed"]) % 1.0 < 0.55) * np.clip((reach - np.abs(off)) * 8, 0, 1)
        dust = dust * (st["front"] + 0.35 * (1 - st["front"]))
        rgb += c["chalk"] * (dust * st["spark"] * alive * 1.1)[:, None]
    if go:                                               # and a white-hot line where they touch
        touch = np.clip(1.5 - np.abs(off) * 11, 0, 1) * np.clip(shut * 2 - 0.9, 0, 1) * st["front"]
        rgb += c["chalk"] * (touch * alive)[:, None]

    # --- the crack, over everything
    if split > 0.02:
        where = st["front"] + st["back"] * (0.8 if s.drops >= 2 else 0.0)
        torn = np.clip((st["rip"] * 1.4 - st["down"]) * 20, 0, 1)
        jag = st["jag"] * where * torn * split * alive
        rgb *= (1 - 0.85 * jag)[:, None]
        rgb += c["nerve"] * (jag * 0.75)[:, None]
        for k, age in enumerate(st["pain"]):
            st["pain"][k] = age = age + beats
            if age < 1.4:
                gone = age * (1.3 if scene != 3 else 1.9) - (st["down"] if scene != 3 else 1 - st["down"])
                jolt = np.clip(gone * 14, 0, 1) * np.clip(1 - gone / 0.30, 0, 1) * where * split * alive
                rgb *= (1 - 0.7 * jolt)[:, None]
                rgb += c["nerve"] * (jolt * 0.95)[:, None]
                rgb += c["hot"] * (jolt * st["jag"])[:, None]
        if st["rip"] < 1.0:
            tip = np.clip(1.5 - np.abs(st["rip"] * 1.4 - st["down"]) * 12, 0, 1) * where
            rgb += c["hot"] * (tip * alive)[:, None]
    rgb *= s.light
