"""Hunting for a voice with a crystal radio. A rough lump of lead-grey crystal, all little cubes, sits in one bottom
front corner, and a hair of copper wire reaches over the frame to poke at it: here, no, here. Every poke scratches
dirty white. Now and then a word gets through as thin aqua ripples up the far front post, lost before the top.
At the drop the whisker digs into the sweet spot: light runs out through the crystal in square steps, a step wave on
every kick, and what she says climbs all the aerials at once, tall and aqua. The second time there's a crystal in both
corners, two whiskers, and the steps meet in the middle of the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Things You Say (Dirty South Remix)", "artist": "Cicada", "bpm": 128.0, "seconds": 299}
SWATCHES = {"lead": "#5c6474", "glint": "#c9d2dc", "copper": "#ff7a30", "scratch": "#d8cba4", "aqua": "#00ffd0", "sea": "#007a86"}
STEP = 0.17   # metres, the side of one little cube


def crystal(cube, corner, rng):
    """How many little cubes each light is from the corner, and a shade for each cube."""
    away = np.abs(cube.xyz - cube.corner_xyz[corner])
    cells = np.floor(away / STEP).astype(int)
    shade = rng.random((18, 18, 18))[tuple(np.clip(cells, 0, 17).T)]
    reach = cells.max(axis=1) + 0.5 * np.sort(cells, axis=1)[:, 1]
    return (reach + 2.6 * (shade - 0.5) * (reach > 1)).astype(np.float32), shade.astype(np.float32)


def wire(cube, stops):
    legs = [cube.route(a, b) for a, b in zip(stops, stops[1:])]
    return np.concatenate([i for i, _ in legs]), np.concatenate([k + d for k, (_, d) in enumerate(legs)]).astype(np.float32)


def setup(cube):
    g = Place(cube)
    lumps = [crystal(cube, 5, cube.rng), crystal(cube, 1, cube.rng)]
    # the wire is a hair, so only one strip of each girder carries it: the one nearest the crowd
    thin = np.where(g.corner, 0.45, 0.0).astype(np.float32)
    for e in range(12):
        strips = [r for r in cube.runs if g.edge[r.start] == e and not g.corner[r].any()]
        if strips:
            thin[max(strips, key=lambda r: float(cube.xyz[r, 2].mean()))] = 1.0
    # every whisker starts in a top corner; the last stop is the crystal
    wires = [[wire(cube, (3, 7, 5)), wire(cube, (7, 3, 1, 5))], [wire(cube, (7, 3, 1)), wire(cube, (3, 7, 5, 1))]]
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": g, "lumps": lumps, "wires": wires, "thin": thin,
            "rung": (np.floor((g.y + 1) * 1.3 / STEP) * STEP / 2.6).astype(np.float32),
            "hair": (g.grain * 40).astype(np.float32), "front": np.where(g.z > 0.75, 1.0, 0.5).astype(np.float32),
            "poke": 9.0, "spot": 0.3, "tip": 0.3, "which": 0, "pokes": 0, "words": [], "steps": [], "kick": 0.0, "snap": 0.0,
            "say": 0.0, "bass": 0.0, "idle": 0.0, "dug": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, rng = st["hero"], st["at"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    if f.discontinuity:
        st["words"], st["steps"], st["dug"] = [], [], 0.0
    ease = lambda name, to, up, down: st.__setitem__(name, st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down))))
    st["kick"] = 1.0 if ear.beat and drive > 0.4 else st["kick"] * np.exp(-beats / 0.40)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.30)
    ease("say", h.level * (0.4 + 0.6 * h.on), 0.12, 0.6)
    ease("bass", ear.rumble, 0.15, 0.4)
    ease("dug", float(storm > 0.6), 0.2, 2.0)   # 1 while the whisker sits on the sweet spot
    dug, togo = st["dug"], s.togo
    build = 1 - togo / 8 if 0 < togo < 8 else 0.0
    both = s.drops > 1
    lumps = [0, 1] if both and storm > 0.3 else [0]
    front, y = st["front"], g.y

    # --- the whisker pokes: on every other beat with drums, by itself in the quiet, faster as the drop comes near
    st["idle"] += beats
    st["poke"] += beats
    if s.drop or st["idle"] > (2.0 - 1.5 * build if dug < 0.5 else 4.0) and (ear.beat or drive < 0.4):
        st["idle"] = st["poke"] = 0.0
        st["pokes"] += 1
        st["which"] = 0 if s.drop else int(rng.integers(2))
        st["spot"] = 0.02 if s.drop or dug > 0.5 else float(rng.uniform(0.10, 0.42))
    # it draws back, then stabs
    st["tip"] = st["spot"] + 0.22 * (1 - dug) * (np.clip(st["poke"] - 1.0, 0, 1) ** 2 + max(0.0, 1 - st["poke"] / 0.15))

    # --- the crystal: lumps of dull lead, a few cubes glinting, swelling a cube or two with the bass
    size = 4.6 + 1.4 * st["bass"] * drive + 1.6 * dug - 2.2 * build
    for k in lumps:
        reach, shade = st["lumps"][k]
        body = reach < size
        twist = (shade * 7 + 0.12 * st["pokes"]) % 1.0
        glint = body * (twist > 0.80 - 0.25 * drive)
        rgb += c["lead"] * (body * (0.35 + 0.65 * shade) * (0.75 + 0.35 * st["kick"]) * alive)[:, None]
        rgb += c["glint"] * (glint * (0.30 + 0.55 * st["kick"] * drive) * alive)[:, None]

    # --- light goes out through it in square steps, on the beat
    if s.drop:
        st["steps"] = [[0.0, 2.0]]
    elif ear.beat and drive > 0.4:
        st["steps"] = st["steps"][-3:] + [[0.0, 1.0]]
    for one in st["steps"]:
        one[0] += beats
        age, force = one
        edge = np.floor(age * 11)
        limit = 26.0 if storm > 0.4 else 9.0   # in a verse it dies a few cubes out
        wide = 3.0 + 1.5 * storm + 5 * (force > 1)
        for k in lumps:
            reach, shade = st["lumps"][k]
            on = (reach < edge) & (reach > edge - wide)
            fade = np.clip(1.1 - edge / limit, 0, 1) * (0.30 + 0.75 * storm)
            if fade > 0.01:
                tone = c["sea"] + (c["aqua"] - c["sea"]) * min(1.0, 0.25 + 0.6 * dug) if storm > 0.3 else c["glint"] * 0.7
                rgb += tone * (on * fade * (0.55 + 0.45 * shade) * front * alive)[:, None]
    st["steps"] = [o for o in st["steps"] if o[0] < 2.6]

    # --- the scratch where the wire touches
    paths = [st["wires"][k][st["which"]] for k in lumps]
    crackle = np.sin(st["hair"] + 23.0 * (st["pokes"] % 50)) > 0.1
    touch = np.exp(-st["poke"] / (0.35 + 0.5 * dug))
    if build:   # narrow and dark, with only the wire hunting
        rgb *= 0.65 - 0.5 * build
    rgb *= s.light
    for idx, along in paths:
        end = along[-1] - st["tip"]
        thread = (along < end) * st["thin"][idx] * (0.42 + 0.35 * (1 - build) * st["snap"] * drive) * (1 - 0.35 * dug)
        tip = np.clip(1 - np.abs(along - end) / 0.05, 0, 1)
        shine = np.clip(1 - np.abs(along - end * min(1.0, st["poke"] / 0.5)) / 0.10, 0, 1) * (st["poke"] < 0.6)
        spark = (np.abs(along - end) < 0.20) * crackle[idx] * touch
        glow = c["copper"] * (thread + 0.9 * tip + 0.8 * shine * (1 - 0.6 * dug))[:, None] + c["scratch"] * spark[:, None]
        rgb[idx] = np.maximum(rgb[idx], glow * (alive * max(s.light, s.hero_light * 0.7)))

    # --- the voice. Before: thin ripples up the far front post that never reach the top. After: every aerial, tall
    if h.note:
        st["words"] = st["words"][-5:] + [[0.0, 0.55 + 0.45 * h.pitch]]
    aerial = g.post | g.corner
    far = aerial & (g.x < -0.75) & (g.z > 0.75)
    rung = st["rung"]
    voice = np.zeros(f.cube.n, np.float32)
    top = 0.62 + 0.45 * dug
    for one in st["words"]:
        one[0] += beats
        at = one[0] * (0.42 + 0.25 * dug)
        ripple = np.abs(rung - at) < 0.045 + 0.05 * dug
        voice = np.maximum(voice, ripple * float(np.clip((top - at) / 0.25, 0, 1)) * one[1])
    st["words"] = [o for o in st["words"] if o[0] < 3]
    column = (rung < (0.12 + 0.28 * (1 - dug) + 0.95 * dug) * st["say"]) * (0.45 + 0.35 * dug)
    voice = np.maximum(voice, column * st["say"])
    where = far * (1 - dug) + dug * aerial * front
    # on the sweet spot her words also run along the top girders, out from the aerials to the middle
    crown = (y > 0.8) * ~g.corner * front * dug * (g.arm < 1.15 * st["say"])
    voice = np.maximum(voice * where, crown * (0.35 + 0.5 * st["say"])) * alive * s.hero_light * (1 - 0.5 * build)
    rgb *= (1 - 0.75 * np.minimum(voice, 1))[:, None]
    rgb += (c["aqua"] * (0.75 + 0.35 * dug)) * voice[:, None]
