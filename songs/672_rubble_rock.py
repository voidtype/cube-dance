"""A lump of asteroid the size of the cube. It's grey, pitted and potato-shaped, it goes end over end a notch
on every beat, and the frame only lights where it cuts through the rock. The sun never moves, so one side is
bone grey and the other is black, and facets go out one by one as they turn away.

The riff runs through the cracks: each note is a hot ring that spreads along the seams. Before a drop the rock
closes up and turns its black side to the crowd, with one hair of orange left. Then it bursts. The lumps jump
apart with vermilion between them, and the rubble rocks from side to side in step: half the lumps are thrown on
the kick, the other half glow hot on the snare. Later the two halves of the cube rock against each other, and
then it clumps together again and spins with its cracks still open. The second time it bursts it never stops
tumbling, backwards.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "02-15 - Ferry Corsten - Rock Your Body, Rock", "artist": "", "bpm": 132.0, "seconds": 216}
SWATCHES = {"rock": "#a9b6c6", "bone": "#e8ecef", "shade": "#141c2c", "seam": "#ff3a00", "hot": "#ffb060"}
SIDE, REACH, LUMPS = 80, 2.5, 20


def setup(cube):
    """The rock is worked out once on a grid of little cells, then turned and looked up."""
    rng = np.random.default_rng(672)
    way = rng.standard_normal((LUMPS * 6, 3))
    way /= np.linalg.norm(way, axis=1)[:, None]
    seeds = [way[0]]
    for _ in range(LUMPS - 1):   # spread the lumps out evenly
        gap = np.min([np.linalg.norm(way - q, axis=1) for q in seeds], axis=0)
        seeds.append(way[int(gap.argmax())])
    facing = np.array(seeds, np.float32)
    seeds = (facing * rng.uniform(1.45, 2.0, LUMPS)[:, None]).astype(np.float32)
    line = ((np.arange(SIDE) + .5) / SIDE * 2 - 1).astype(np.float32) * REACH
    grid = np.stack(np.meshgrid(line, line, line, indexing="ij"), -1).reshape(-1, 3)
    first = np.full(len(grid), 99, np.float32)
    second, lump = first.copy(), np.zeros(len(grid), np.int16)
    for i, q in enumerate(seeds):
        d = np.sqrt(np.square(grid - q).sum(axis=1))
        closer = d < first
        second = np.where(closer, first, np.minimum(second, d))
        lump[closer], first = i, np.where(closer, d, first)
    pit = np.ones(len(grid), np.float32)
    for i in range(6):   # craters: a black bowl with a pale lip
        d = np.sqrt(np.square(grid - facing[i * 3] * 1.9 - rng.normal(0, .25, 3).astype(np.float32)).sum(axis=1))
        size = .30 + .16 * rng.random()
        pit = np.where(d < size, .06, np.where(d < size + .09, 1.45, pit))
    bumpy = .11 * np.sin(grid[:, 0] * 2.7 + 1) * np.sin(grid[:, 1] * 3.1) + .10 * np.sin(grid[:, 2] * 2.3 + grid[:, 0] * 1.9)
    round_ = np.sqrt(np.square(grid / np.array([2.5, 1.45, 3.3], np.float32)).sum(axis=1)) + bumpy
    xyz = np.array(cube.xyz, np.float32)
    left = np.flatnonzero(xyz[:, 0] < 0)
    right = np.flatnonzero(xyz[:, 0] >= 0)
    return {"hero": Hero("lead", 280, 900), "score": Score(), "at": Place(cube), "xyz": xyz, "halves": (left, right),
            "facing": facing, "lump": lump, "seam": ((second - first) / 2).astype(np.float32), "pit": pit,
            "round": round_.astype(np.float32), "from_front": np.linalg.norm(xyz - np.array([0, 0, 1.3], np.float32), axis=1),
            "angle": 0.0, "goal": 0.0, "sway": 0.0, "sway_goal": 0.0, "side": 1, "gap": 0.0, "open": 0.0, "size": 1.0, "kick": 0.0,
            "snare": 0.0, "rings": [], "yaw": 0.0, "clock": 0.0}


def _look(st, xyz, yaw, roll, gap):
    """Which lump each light is in, how far it is from a crack, and so on, with the rock turned like this."""
    p = turned(xyz, yaw, .22 * np.sin(yaw * 1.7), roll) / np.float32(1 + gap)
    cell = np.clip((p + REACH) * np.float32(SIDE / 2 / REACH), 0, SIDE - 1).astype(np.int32)
    k = (cell[:, 0] * SIDE + cell[:, 1]) * SIDE + cell[:, 2]
    sun = turned(np.array([[-.56, .50, .66]]), yaw, .22 * np.sin(yaw * 1.7), roll)[0]
    lit = np.clip(st["facing"] @ sun * 1.9 - .12, 0, 1).astype(np.float32)
    lump = st["lump"][k]
    return lump, st["seam"][k], st["pit"][k], st["round"][k], lit[lump]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, warm = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(rings=[], open=0.0, gap=0.0, size=1.0, kick=0.0, snare=0.0)
    st["clock"] += beats
    ease = lambda name, to, slow: st.__setitem__(name, st[name] + (to - st[name]) * (1 - float(np.exp(-beats / slow))))
    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * float(np.exp(-beats / .40))
    st["snare"] = 1.0 if ear.snap else st["snare"] * float(np.exp(-beats / .38))
    burst = s.drops > 0 and s.storm > .4 and s.togo > 8
    act = (s.scene + (2 if s.drops > 1 else 0)) % 3 if burst else -1
    hold = float(np.clip((s.togo - .5) / 7, 0, 1)) if s.togo < 8 else 1.0

    # --- how it moves: a notch on every beat, not a smooth spin ----------------------------------
    turn = -1 if s.drops > 1 else 1
    if ear.beat:
        st["side"] = -st["side"]
        if s.drive > .4 or burst:
            st["goal"] += turn * np.pi / (8 if act != 2 else 4) * (1.0 if act in (-1, 2) or s.drops > 1 else .12)
        st["sway_goal"] = st["side"] * (.42 if burst else .10)
    if s.drive < .4 and not burst:
        st["goal"] += turn * beats * np.pi / 14
    if s.drop:
        st["side"], st["sway_goal"] = 1, .6
    ease("angle", st["goal"], .16)
    ease("sway", st["sway_goal"], .17)
    st["yaw"] += beats * .035
    ease("open", 1.0 if burst else 0.0, .15 if burst else 1.5)
    thrown = 1.1 * float(np.exp(-s.since / .9)) if s.drops else 0.0
    ease("gap", st["open"] * ((.10 if act == 2 else .20) + .14 * st["kick"]) + .5 * thrown * st["open"], .08)
    ease("size", (.80 + .10 * s.drive + .07 * st["kick"] * s.drive + .07 * st["open"]) * (.72 + .28 * hold), .15)
    gap, opened = st["gap"], st["open"]

    # --- the rock --------------------------------------------------------------------------------
    if act == 1:    # the two halves of the cube rock against each other
        lump, seam, pit, far, sunny = (np.empty(f.cube.n, t) for t in (np.int16, np.float32, np.float32, np.float32, np.float32))
        for idx, sign in zip(st["halves"], (1, -1)):
            for whole, part in zip((lump, seam, pit, far, sunny), _look(st, st["xyz"][idx], st["yaw"], st["angle"] + sign * st["sway"], gap)):
                whole[idx] = part
    else:
        lump, seam, pit, far, sunny = _look(st, st["xyz"], st["yaw"], st["angle"] + st["sway"], gap)
    body = np.clip((np.float32(st["size"]) - far) * 14, 0, 1)
    apart = np.float32(.02 + .34 * gap)
    solid = body * np.clip((seam - apart) * 30, 0, 1)
    odd = lump % 2 == 1
    beat = np.where(odd, np.float32(.42 - .30 * opened + .40 * st["snare"]), np.float32(.36 - .24 * opened + (.64 + .24 * opened) * st["kick"])) if s.drive > .4 or burst else np.float32(.55)
    stone = solid * sunny * pit * beat * np.float32(warm * (.25 + .75 * hold) * (.95 + .25 * opened))
    rgb += stone[:, None] * (c["bone"] if burst else c["rock"])
    rim = body * np.clip(1.4 - np.abs(np.float32(st["size"]) - far) * 14, 0, 1)   # a thin edge round the black side
    rgb += (rim * np.float32(.16 * warm * hold))[:, None] * c["rock"]
    rgb += (solid * np.float32(.10 * warm * hold))[:, None] * c["shade"]
    # hot lumps on the snare
    heat = st["snare"] * (.85 if burst else .40 * s.drive) * hold
    if heat > .02:
        rgb += (solid * odd * pit * (1 - .85 * sunny) * np.float32(heat * warm))[:, None] * c["seam"]
    # and the cracks themselves
    crack = np.clip(1.5 - seam / np.float32(.025 + .07 * gap + .03 * ear.rumble * opened), 0, 1) * np.clip((np.float32(st["size"] + .12 * opened) - far) * 14, 0, 1)
    spread = np.clip((s.since * 2.4 + .9 - st["from_front"]) * 5, 0, 1) if burst and s.since < 2 else np.float32(1)
    glow = opened * (.65 + .35 * ear.rumble) + (1 - opened) * (.05 + .25 * (1 - s.drive) * warm)
    rgb += (crack * spread * np.float32(glow * warm))[:, None] * c["seam"]
    rgb *= s.light
    if hold < 1:   # closed up, with one hair of orange left at the front
        hair = np.clip(1.5 - seam / np.float32(.05), 0, 1) * (st["from_front"] < 2.1)
        rgb += (hair * np.float32(.50 * (1 - hold) * warm))[:, None] * c["seam"]

    # --- the riff: rings that run out along the cracks -------------------------------------------
    if h.note:
        st["rings"] = st["rings"][-1:] + [0.0]
    st["rings"] = [a + beats for a in st["rings"] if a < 1.5]
    if st["rings"]:
        wide = np.clip(1.5 - seam / np.float32(.10 - .02 * opened), 0, 1) * (far < st["size"] + .15)
        ring = np.zeros(f.cube.n, np.float32)
        for a in st["rings"]:
            np.maximum(ring, np.clip(1.6 - np.abs(st["from_front"] - np.float32(1.2 + a * 1.4)) * 6, 0, 1) * np.float32(1.25 - .8 * a), out=ring)
        bright = (wide * ring * np.float32(warm * s.hero_light * (.35 + .65 * hold)))[:, None]
        rgb *= 1 - .6 * np.minimum(bright, 1)
        rgb += bright * c["hot"]
    np.clip(rgb, 0, 1, out=rgb)
