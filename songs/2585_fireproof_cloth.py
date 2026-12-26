"""The emperor's tablecloth, washed by throwing it on the fire.

A grubby woven cloth is slung over the top of the cube, blotched with wine and gravy, above a low bank of
flame. The bass feeds the fire, each kick sends a gulp of it up the posts, and each snare chars one stain:
it curls into a glowing ring and drops off as an ember. Before the drop the fire sinks to a thread.
Then the cloth is thrown into the heart of it. The frame behind roars red and the front face is one
square of cold white weave, untouched. Later the square folds corner to corner, is dragged back and forth
through the furnace, and tumbles as a flat sheet, always white. The last fires burn hotter, into gold.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Walk in the Fire (Original Mix)", "artist": "Dirtyphonics", "bpm": 175.1, "seconds": 296}
SWATCHES = {"cold": "#e6f2ff", "grubby": "#8c7a5c", "wine": "#a00838", "gravy": "#6e2c04",
            "red": "#ff1800", "orange": "#ff6a08", "gold": "#ffc040"}
STAINS = 9


def _tongues(rng):
    """Smooth noise, taller than it is wide, that wraps both ways and has every level equally often."""
    noise = np.fft.rfft2(rng.standard_normal((128, 128)))
    fy, fx = np.fft.fftfreq(128)[:, None] * 128, np.fft.rfftfreq(128)[None] * 128
    tex = np.fft.irfft2(noise * np.exp(-np.square(fy / 7) - np.square(fx / 13)))
    return (np.argsort(np.argsort(tex.ravel())).reshape(tex.shape) / tex.size).astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 1.0
    # Over and under: cells along each edge, and neighbouring strips are out of step
    strip = np.round((np.abs(x) + np.abs(y) + np.abs(z)) / 0.09).astype(int)
    thread = np.floor((x + y + z + 4) / 0.17).astype(int)
    spots = np.array([[-1.25, 0.75, 1.3], [-0.6, 1.3, 1.3], [0.25, 1.3, 1.3], [1.3, 0.95, 1.3], [1.3, 0.25, 1.3],
                      [-1.3, 0.1, 1.3], [0.85, 1.3, 1.3], [1.3, 1.25, 0.95], [-1.3, 1.25, 0.95]], np.float32)
    size = np.array([0.30, 0.24, 0.32, 0.26, 0.24, 0.26, 0.22, 0.34, 0.34], np.float32)
    far = np.stack([np.linalg.norm(cube.xyz - p, axis=1) for p in spots]).astype(np.float32) / size[:, None]
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube),
        "xyz": cube.xyz.astype(np.float32), "x": x, "y": y, "z": z, "y01": cube.xyz01[:, 1].astype(np.float32),
        "front": front, "weave": (thread + strip // 3) % 2 == 0, "thread": thread,
        "tex": _tongues(cube.rng), "col": (np.arctan2(z, x) / (2 * np.pi) * 128).astype(int) % 128,
        "spots": spots, "close": [np.flatnonzero(d < 1.6) for d in far], "far": [d[d < 1.6] for d in far], "burnt": np.full(STAINS, -1.0), "order": cube.rng.permutation(STAINS),
        "rise": 0.0, "level": 0.25, "gulps": [], "sway": 0.0, "snare": 0.0, "turn": 0.0, "rest": 0.0, "count": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gulps"].clear()
        st["burnt"][:] = -1.0
        st["rest"] = 0.0
    x, y, z, y01, front = st["x"], st["y"], st["z"], st["y01"], st["front"]
    storm, drive = s.storm, s.drive
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(s.togo / 10, 0, 1)) if s.togo < 90 else 1.0
    thrown = storm > 0.6 and s.drops > 0
    scene = (s.scene + s.drops - 1) % 4 if thrown else 0
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.5)
    st["sway"] += beats
    snare = st["snare"]

    # --- where the cloth is: 0 to 1 for every light ------------------------------------
    if not thrown:
        hem = -0.05 + 0.55 * (x / 1.3) ** 2 * -1 + 0.14 * np.sin(2.4 * x + st["sway"] * np.pi / 8) - 0.16 * snare * drive
        cloth = np.clip((y - hem - 0.35 * (z < 1.0)) * 20, 0, 1) * (z > 0.75)
    elif scene == 0:  # hangs square and still
        cloth = front.astype(np.float32)
    elif scene == 1:  # folded corner to corner, the other way every two beats
        fold = x + y if ear.beats // 2 % 2 == 0 else y - x
        cloth = np.clip((fold * (1 if ear.beats // 4 % 2 == 0 else -1) + 0.35) * 14, 0, 1) * front
    elif scene == 2:  # dragged into the furnace and back
        st["turn"] += beats / 4
        there = 0.35 + 0.95 * np.cos(2 * np.pi * st["turn"])
        cloth = np.maximum(np.clip((0.36 - np.abs(z - there)) * 14, 0, 1), 0.0)
    else:  # tumbles as a flat sheet
        st["turn"] += beats / 8
        flat = turned(st["xyz"], roll=2 * np.pi * st["turn"], pitch=0.5 * np.sin(np.pi * st["turn"]), at=(0, 0, 0.5))
        cloth = inside(slab(flat, 0.36), 0.04)

    # --- the fire ------------------------------------------------------------------------
    if thrown:
        want = 0.55 + 0.45 * h.level
    else:
        want = 0.12 + (0.12 + 0.30 * h.level) * drive + 0.10 * (1 - drive) * ear.voice
    want *= 0.12 + 0.88 * hold
    st["level"] += (want - st["level"]) * (1 - np.exp(-beats / (0.15 if want > st["level"] else 0.6)))
    st["rise"] += beats * (0.35 + 0.55 * max(drive, storm)) * 24
    row = (y01 * 34 - st["rise"]).astype(int) % 128
    tex = st["tex"][row, st["col"]]
    heat = np.clip((st["level"] * (0.45 + 1.1 * tex) - y01) * 9, 0, 1)
    if thrown:  # the roar has holes in it
        heat *= np.clip((tex - 0.60 + 0.10 * front) * 10, 0, 1)
    else:
        heat *= np.clip((tex - 0.62 + 0.20 * front) * 10, 0, 1)
    if ear.kick and drive > 0.4:
        st["gulps"] = st["gulps"][-2:] + [0.0]
    st["gulps"] = [g + beats for g in st["gulps"] if g < 1.5]
    gulp = np.zeros_like(y01)
    for age in st["gulps"]:
        gulp = np.maximum(gulp, np.clip(1 - np.abs(y01 - 0.95 * age + 0.05) / 0.10, 0, 1) * (1 - age / 1.6))
    gulp *= np.where(front, 1.0, tex > 0.5) * hold * max(drive, storm)
    hot = np.clip(1.25 - y01 / max(0.1, st["level"]), 0, 1) * (0.35 + 0.18 * min(3, s.drops) * thrown)
    flame = c["red"] + (c["orange"] - c["red"]) * hot[:, None]
    over = (st["thread"] + int(st["sway"] * 2)) % 4 < 2  # threads on top, slipping along
    if scene != 0 or not thrown:
        over = np.ones(len(y), bool)
    room = 1 - cloth * over * (0.97 if thrown else 0.75)  # fire shows between the threads and never on them
    deep = np.where(front, 1.0, 0.8)
    heat = np.where(heat < 0.25, 0, heat)  # hard sides
    rgb += flame * (heat * room * deep * alive * (0.62 + 0.38 * ear.thump))[:, None]
    rgb += (c["gold"] if s.drops > 2 and thrown else c["orange"]) * (gulp * room * deep * alive)[:, None]

    # --- the cloth itself -------------------------------------------------------------------
    if thrown:
        cold = over * (0.70 + 0.30 * snare)
        rgb *= (1 - cloth * over)[:, None]
        rgb += c["cold"] * (cloth * cold * np.where(z > 0, 1.0, 0.75) * alive)[:, None]
    else:
        clean = float((st["burnt"] >= 1.5).mean())
        shade = c["grubby"] * (1 - clean) + c["cold"] * clean
        thread = np.where(st["weave"], 0.34 + 0.40 * snare * drive + 0.12 * ear.voice, 0.05)
        rgb += shade * (cloth * thread * alive * (0.35 + 0.65 * hold))[:, None]
        _stains(f, st, s, rgb, cloth, alive, beats, hold)
    rgb *= max(s.light, 0.0)


def _stains(f, st, s, rgb, cloth, alive, beats, hold):
    """Each one is a blot, then a glowing ring that closes, then an ember falling to the fire."""
    c, burnt, ear = f.colour, st["burnt"], s.ear
    hit = ear.snap if s.drive > 0.5 else ear.beat and ear.beats % 4 == 0
    if hit:
        st["count"] += 1
        left = [i for i in st["order"] if burnt[i] < 0]
        if left and st["count"] % 2 == 0:
            burnt[left[0]] = 0.0
    burnt[burnt >= 0] += beats * 0.5
    if (burnt >= 0).all() and burnt.min() > 1.5:  # clean for four bars, and then dinner is served again
        st["rest"] += beats
        if st["rest"] > 16:
            burnt[:] = -1.0
            st["rest"] = 0.0
    for i in range(STAINS):
        age, far, near = burnt[i], st["far"][i], st["close"][i]
        if age < 0:
            blot = np.clip((1 - far) * 8, 0, 1) * cloth[near]
            rgb[near] *= (1 - blot)[:, None]
            rgb[near] += (c["wine"] if i % 2 else c["gravy"]) * (blot * alive * (0.65 + 0.35 * ear.thump) * (0.4 + 0.6 * hold))[:, None]
        elif age < 1:
            size = 1.15 * (1 - age)
            ring = np.clip(1 - np.abs(far - size) / 0.35, 0, 1)
            rgb[near] += c["gold"] * (ring * alive * hold)[:, None]
        elif age < 2.2:
            spot = st["spots"][i]
            drop = spot[1] - 2.2 * (age - 1) ** 1.4
            ember = (np.abs(st["y"] - drop) < 0.13) & (np.abs(st["x"] - spot[0]) < 0.35) & (np.abs(st["z"] - spot[2]) < 0.35)
            rgb[ember] += c["orange"] * (alive * hold)
