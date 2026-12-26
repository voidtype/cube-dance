"""What you see when you push your fingers into your eyes. Two thumbs press in at the front posts, never at
the same height: sore maroon dents, and out of the left one crawls a checked mustard lattice, out of the
right one bruise-violet rings. They slide, bulge and turn inside out on the snare. The two eyes never match. Each kick shoves the dents deeper.
Before a chorus the lattice shrinks back to two sore spots. Then both thumbs lean in: the lattice swallows the
cube and white forks jab out of the thumbs, along the front and off to the back of the skull. Hands off,
and two green ghosts with dark middles hang where the thumbs were, fading, till the next shove."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Duality", "artist": "Slipknot", "bpm": 145.43, "seconds": 252}
SWATCHES = {"maroon": "#a00828", "mustard": "#f0a800", "bruise": "#6a28ff", "fork": "#fff4e6", "ghost": "#18e070"}


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    left = p[:, 0] < 0
    thumbs = np.array([[-1.3, 0.45, 1.3], [1.3, -0.25, 1.3]], np.float32)
    own = thumbs[np.where(left, 0, 1)]
    gap = p - own
    r = np.hypot(np.abs(gap[:, 0]) + np.abs(gap[:, 2]), gap[:, 1])  # distance as it's walked round the frame
    away = gap / (np.linalg.norm(gap, axis=1)[:, None] + 1e-3)
    # The right eye's lattice is tilted
    a, b = np.cos(0.7), np.sin(0.7)
    tilt = p @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]], np.float32).T
    way = away @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]], np.float32).T
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    noise = cube.rng.random((97, len(cube.runs)))
    walk = [np.abs(p - t).sum(axis=1) for t in thumbs.astype(np.float32)]
    forks = [[noise[(d * 5 + 31 * k).astype(int) % 97, run] < 0.42 for k in range(3)] for d in walk]
    return {"hero": Hero("voice"), "score": Score(), "left": left, "eyes": (np.flatnonzero(left), np.flatnonzero(~left)), "r": r.astype(np.float32), "walk": walk,
            "forks": forks, "p": np.where(left[:, None], p, tilt).astype(np.float32),
            "away": np.where(left[:, None], away, way).astype(np.float32),
            "bulge": np.exp(-r / 0.9).astype(np.float32), "slide": 0.0, "press": 0.0, "flip": 1.0, "reach": 0.4,
            "rings": [], "jabs": [], "side": 0, "ghost": 0.0, "drift": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, r, left = s.ear, st["r"], st["left"]
    beats = dt / s.span
    if f.discontinuity:
        st["rings"], st["jabs"], st["ghost"] = [], [], 0.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    big = float(np.clip((storm - 0.6) / 0.3, 0, 1))  # a real chorus
    hold = float(np.clip(s.togo / 8, 0, 1))

    # --- the shove -----------------------------------------------------------
    st["press"] = 1.0 if ear.beat else st["press"] * np.exp(-beats / 0.45)
    press = st["press"] * s.drive
    if ear.snap and s.drive > 0.3:
        st["flip"] = -st["flip"]
    if s.drop:
        st["reach"] = 3.2
    goal = (0.35 + 1.45 * s.drive + 0.75 * big) * (0.3 + 0.7 * hold)
    st["reach"] += (goal - st["reach"]) * (1 - np.exp(-beats / (0.8 if goal > st["reach"] else 1.5)))
    reach = st["reach"] * (1 + 0.16 * press)
    st["slide"] += beats * (0.05 + 0.13 * s.drive + 0.12 * big)
    st["drift"] += beats * 0.10

    # --- the lattice: checks, then bulging rings, then fat checks ------------------
    scene = int(s.scene) % 3
    if s.drive > 0.05:
        shine = s.drive * alive
        for eye, colour, way in ((st["eyes"][0], c["mustard"], 1.0), (st["eyes"][1], c["bruise"], -1.4)):
            at = eye[r[eye] < reach]
            d, q = r[at], st["p"][at] + st["away"][at] * (st["bulge"][at] * (0.25 + 0.55 * press))[:, None]
            slide = way * st["slide"]
            # The left eye sees checks, fat checks, rings. The right one is always a scene out of step.
            look = scene if way > 0 else (scene + 2) % 3
            if look == 2:
                wave = np.sin(TAU * (d / 0.62 - 2.2 * st["slide"])) * np.sign(np.sin(TAU * (q[:, 1] + q[:, 0]) / 0.9 + 0.4))
            else:
                cell = 0.36 if look == 1 else 0.23
                wave = (np.sin(np.pi * (q[:, 0] + slide) / cell + 0.8) * np.sin(np.pi * (q[:, 1] - 0.7 * slide) / cell + 0.8)
                        * np.sin(np.pi * (q[:, 2] + 0.4 * slide) / cell + 0.8))
            check = np.clip(wave * st["flip"] * 14 - (4.5 if look == 2 else 2.0), 0, 1) * np.clip((reach - d) * 6, 0, 1)
            glow = check * (0.45 + 0.35 * press + 0.2 * big) * (0.45 + 0.55 * hold) * (0.6 + 0.4 * np.clip(1.6 - d / reach, 0, 1))
            # What isn't lattice is sore, close to the thumb
            sore = np.clip((0.42 + 0.45 * press + 0.25 * big - d) * 5, 0, 1) * (1 - check) * (0.35 + 0.65 * press)
            rgb[at] += colour * (glow * shine)[:, None] + c["maroon"] * (sore * shine)[:, None]

    # --- each word presses a ring out of both eyes --------------------------------------
    if h.note:
        st["rings"] = st["rings"][-3:] + [0.0]
    rings = []
    for age in st["rings"]:
        age += beats
        if age < 2.5:
            rings.append(age)
            at = np.flatnonzero(np.abs(r - 0.15 - 0.75 * age) < 0.2)
            ring = np.clip(1.5 - np.abs(r[at] - 0.15 - 0.75 * age) / 0.13, 0, 1)
            rgb[at] += c["maroon"] * (ring * (1 - age / 2.5) * alive * (1.0 - 0.5 * s.drive))[:, None]
    st["rings"] = rings

    # --- hands off: two green ghosts with dark middles --------------------------------
    off = 1.0 if s.drive < 0.4 and s.opened > 8 else 0.0
    st["ghost"] += (off - st["ghost"]) * (1 - np.exp(-beats / (1.0 if off else 5.0)))
    if st["ghost"] > 0.02:
        size = 0.85 + 0.12 * np.sin(st["drift"] * TAU / 4)
        d = np.where(left, r, r * 0.88 + 0.12 * np.sin(st["drift"]))
        halo = np.clip((size + 0.45 - d) * 3, 0, 1) * np.clip((d - 0.38) * 6, 0, 1)
        halo += 0.35 * np.clip(1 - np.abs(d - 2.6) / 0.35, 0, 1)
        rgb += c["ghost"] * (halo * st["ghost"] * (0.35 + 0.35 * h.level) * alive * np.exp(-s.calm / 60))[:, None]

    # --- white forks, thumb to the back of the skull -----------------------------------
    if s.drop:
        st["jabs"] = [[0.0, 0, 0], [0.0, 1, 1]]
    elif ear.beat and (big > 0.5 or s.drive > 0.7 and s.togo > 8 and ear.beats % 4 == 0):
        st["side"] += 1
        both = s.drops >= 2 and big > 0.5 and ear.beats % 4 == 0
        st["jabs"] = st["jabs"][-2:] + [[0.0, k, int(f.cube.rng.integers(3))] for k in ((0, 1) if both else (st["side"] % 2,))]
    live = []
    for jab in st["jabs"]:
        jab[0] += beats
        age, k, which = jab
        if age < 1.6:
            live.append(jab)
            d = st["walk"][k]
            at = np.flatnonzero((d < age * 7.5 + 0.4) & (d > age * 7.5 - 3.4))
            d = d[at]
            body = np.clip((age * 7.5 + 0.4 - d) * 5, 0, 1) * np.clip((d - age * 7.5 + 3.4) * 1.2, 0, 1)
            fork = body * st["forks"][k][which][at] * min(1.0, 1.7 - age)
            rgb[at] = rgb[at] * (1 - 0.8 * body * min(1, 1.6 - age))[:, None] + c["fork"] * (fork * (0.55 + 0.6 * big) * alive)[:, None]
    st["jabs"] = live
    rgb *= s.light

    # --- the eyes themselves: the voice, white hot under the thumbs -------------------------
    at = np.flatnonzero(r < 0.5)
    eye = np.clip((0.20 + 0.28 * h.level - r[at]) * 9, 0, 1) * h.shine
    rgb[at] += (c["mustard"] * 0.6 + c["fork"] * 0.4) * (eye * alive * s.hero_light)[:, None]
