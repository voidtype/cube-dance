"""A teapot glaze that has gone crazy. A smooth celadon skin, almost dark, with one wet gleam sliding over
it. It cools too fast, so a hairline pings across a corner, white at the tip and tea brown behind. Maybe
that's all. Then another meets it at a right angle, tick, tick, until the net is everywhere and every
stab lights the one tile it is under. Once the drums are in, kick and snare knock on tiles at the front.

The drop pops the tiles off their bed. They hang a finger's width out, knocking about on the kick, with
hot tangerine clay in the gaps, and each stab makes one whole layer of them jump. Then half of them fall
off and leave their outlines, then the rows slide past each other. The second drop is the pot turned
inside out: tiles of glowing clay, with cold celadon running in the cracks.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Crazy Maybe - No Mana Remix", "artist": "Feed Me, Kill The Noise, Anjulie, No Mana", "bpm": 128, "seconds": 286}
SWATCHES = {"celadon": "#6fe0a8", "deep": "#1f9c78", "tea": "#b0501a", "clay": "#ff5a0a", "wet": "#d8ffe9"}


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    p = turned(xyz, 0.42, 0.24, 0.16)  # three families of cracks, square to each other but not to the cube
    axes = turned(np.eye(3, dtype=np.float32), 0.42, 0.24, 0.16).T
    places = ((-1.15, -0.38, 0.33, 1.12), (-1.05, -0.45, 0.22, 0.98), (-1.2, -0.5, 0.36, 1.05))
    far, start, normal, layer = [], [], [], []
    front = cube.corner_xyz[7]
    for k in range(3):
        layer.append(sum((p[:, k] > v).astype(int) for v in places[k]))
        for v in places[k]:
            d = p[:, k] - v
            on = np.flatnonzero(np.abs(d) < 0.03)
            # each crack starts from the light on its plane that is nearest the front corner, give or take
            o = xyz[on[np.argmin(np.linalg.norm(xyz[on] - front, axis=1) + 0.8 * rng.random(len(on)))]]
            far.append(d), normal.append(axes[k]), start.append(np.linalg.norm(xyz - o, axis=1))
    layer = np.stack(layer, 1)
    _, cell = np.unique(layer @ np.array([25, 5, 1]), return_inverse=True)
    many = cell.max() + 1
    count = np.bincount(cell, minlength=many)
    kind = np.zeros((many, 3), int)
    kind[cell] = layer
    far = np.stack(far, 1).astype(np.float32)
    # cracks come in the order they would reach out from the front corner, families taking turns
    order = np.array([3, 6, 10, 2, 11, 7, 1, 5, 9, 0, 4, 8])
    big = np.flatnonzero(count > 70)
    middle = np.stack([xyz[cell == b].mean(0) for b in big])
    ahead = big[middle[:, 2] > 0.35]
    return {
        "knock": ahead[rng.permutation(len(ahead))], "taps": 0,
        "hero": Hero("stab", 300, 1600), "score": Score(), "at": Place(cube), "xyz": xyz,
        "far": np.abs(far[:, order]), "side": np.sign(far[:, order]).astype(np.float32), "normal": np.stack(normal)[order].astype(np.float32),
        "start": np.stack(start, 1).astype(np.float32)[:, order], "cell": cell, "kind": kind, "many": many,
        "big": big[np.argsort(np.linalg.norm(middle - front, axis=1))], "green": rng.uniform(0.35, 1.0, many).astype(np.float32),
        "flip": rng.random(many), "aim": np.zeros((many, 3), np.float32), "off": np.zeros((many, 3), np.float32),
        "hot": np.zeros(many, np.float32), "reach": np.zeros(12, np.float32), "cracks": 0, "wait": 0.0, "pop": 0.0,
        "slow": 0.0, "place": 0, "row": 0, "gone": np.zeros(many, np.float32), "ping": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, cell, many = s.ear, f.dt / s.span, st["cell"], st["many"]
    if f.discontinuity:
        for k in ("reach", "off", "aim", "hot", "gone"):
            st[k][:] = 0
        st.update(cracks=0, wait=0.0, pop=0.0, ping=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.drops and s.storm > 0.45
    scene = (s.scene % 4) if storm else 0
    inside_out = storm and s.drops % 2 == 0
    st["slow"] += beats
    st["wait"] += beats

    # --- cracking: one ping, a long wait, then quicker and quicker
    if s.drop:
        st["cracks"], st["reach"][:], st["pop"] = 12, 9.0, 1.0
    calm = 6 < s.calm < 60 and s.drops > 0 and s.togo > 34
    if calm:  # the kiln heals it, back to the first hairline
        st["reach"] += (np.where(np.arange(12) < 1, 2.2, 0) - st["reach"]) * (1 - np.exp(-beats / 5))
        st["cracks"] = 1
    else:
        pause = (3.0, 14.0, 8.0)[st["cracks"]] if st["cracks"] < 3 else 7.0
        if st["cracks"] > 1 and (s.drops or s.drive > 0.6):  # hurried: the net races towards the drop
            pause = min(pause, 1.5 if s.togo < 34 else 4.0)
        if st["cracks"] < 12 and st["wait"] > pause and alive > 0.3 and (h.note or ear.snap or ear.beat and st["wait"] > pause + 3):
            st["cracks"] += 1
            st["wait"], st["ping"] = 0.0, 1.0
            st["reach"][st["cracks"] - 1] = 0.05
        k = np.arange(12) < st["cracks"]
        st["reach"][k] += beats * 1.5 + 0.10 * beats * st["reach"][k]
        st["reach"] = np.minimum(st["reach"], 9.0)
    reach = st["reach"]
    st["ping"] *= np.exp(-beats / 0.8)

    # --- the tiles: loose when popped, knocked about on every beat
    st["pop"] += (float(storm) - st["pop"]) * (1 - np.exp(-beats / (0.2 if storm else 1.5)))
    pop = st["pop"]
    if storm and ear.beat:
        if scene == 2:  # rows slide past each other, a different way each bar
            way = ear.beats // 4 % 3
            push = np.where((st["kind"][:, way] + ear.beats) % 2, 0.17, -0.17)
            st["aim"][:] = 0
            st["aim"] += push[:, None] * st["normal"][[0, 1, 2]][(way + 1) % 3]
        else:
            st["aim"][:] = f.cube.rng.normal(0, 0.045, (many, 3))
    if not storm:
        st["aim"][:] = 0
    st["off"] += (st["aim"] - st["off"]) * (1 - np.exp(-beats / 0.16))
    gone = (st["flip"] < 0.5) if ear.beats // 8 % 2 else (st["flip"] >= 0.5)
    st["gone"] += (float(storm and scene == 1) * gone - st["gone"]) * (1 - np.exp(-beats / 0.3))

    # --- the stab: the tile it's under, or in the drop one whole layer
    st["hot"] *= np.exp(-beats / (1.2 if h.on else 0.45))
    if h.note:
        st["place"] += 1
        st["hot"] *= 0.3
        if storm:
            st["row"] = (st["row"] + 2) % 5
            st["hot"][st["kind"][:, s.scene % 3] == st["row"]] = 1.0
        else:
            near = st["big"][: 4 + 2 * st["cracks"]]
            st["hot"][near[st["place"] * 3 % len(near)]] = 1.0
    if (ear.kick or ear.snap) and s.drive > 0.5 and s.togo > 4:  # a knuckle on the pot
        st["taps"] += 1
        some = st["knock"][(st["taps"] * 2 + np.arange(2)) % len(st["knock"])]
        st["hot"] *= 0.45  # so a drum roll moves about and never fills the pot
        st["hot"][some] = np.maximum(st["hot"][some], 0.8 if ear.snap else 0.55)
    hot = st["hot"]

    # --- draw it
    white, green, deep, brown, orange = (np.zeros(f.cube.n, np.float32) for _ in range(5))
    x = st["xyz"]
    t = st["slow"]
    if pop < 0.97:
        spot = np.array([1.1 * np.cos(0.11 * t + 0.6), 0.75 * np.sin(0.07 * t + 1.2), 1.25 * np.sin(0.11 * t + 0.9)], np.float32)
        d = np.sqrt(np.square(x - spot).sum(1))
        gleam = np.clip((0.78 - d) * 9, 0, 1) * (0.35 + 0.65 * np.clip((d - 0.3) * 3, 0, 1))
        calmly = (1 - pop) * alive
        cracked = min(1.0, st["cracks"] / 9)
        deep += (0.05 + 0.42 * gleam * (1 - 0.35 * h.shine)) * calmly
        deep += calmly * cracked * 0.24 * (st["green"][cell] > 0.72)  # some tiles crazed darker than others
        wide = 0.045 + 0.05 * ear.thump * s.drive
        for k in np.flatnonzero(reach > 0.02):
            on = np.flatnonzero(st["far"][:, k] < wide)
            behind = reach[k] - st["start"][on, k]
            line, tip = behind > 0, np.clip(1 - np.abs(behind - 0.12) / 0.16, 0, 1)
            fresh = 1.0 if k == st["cracks"] - 1 else 0.0
            deep[on] *= 1 - line
            brown[on] = np.maximum(brown[on], line * calmly * (0.75 + 0.5 * fresh * st["ping"]))
            white[on] = np.maximum(white[on], tip * calmly * (0.5 + 0.8 * fresh))
    if pop > 0.03:
        shift = (st["off"] @ st["normal"].T)[cell]  # how far each tile leans towards each of its cracks
        edge = (st["far"] - st["side"] * shift).min(1)
        blast = np.exp(-s.since / 1.1)
        gap = pop * (0.026 + 0.024 * ear.thump + 0.07 * blast)
        jump = hot[cell]
        tile = np.clip((edge - gap - 0.04 * jump) * 45, 0, 1)
        clay = (1 - tile) * np.clip((edge + 0.10) * 30, 0, 1)
        missing = st["gone"][cell]
        rimmed = np.clip(1 - np.abs(edge - gap - 0.03) * 22, 0, 1)
        face = tile * (1 - missing) * np.where(st["green"][cell] > 0.80, 0.60, 0.03)
        heat = clay * (0.55 + 0.45 * ear.thump + 0.3 * blast) + missing * rimmed * 0.8
        dim = 1 - 0.35 * h.shine
        if inside_out:
            orange += pop * dim * face * 1.5
            green += pop * heat * 0.62
        else:
            green += pop * dim * face
            orange += pop * heat
    rgb += white[:, None] * c["wet"] + green[:, None] * c["celadon"]
    rgb += deep[:, None] * c["deep"] + brown[:, None] * c["tea"] + orange[:, None] * c["clay"]
    rgb *= s.light
    glow = hot[cell] * alive * s.hero_light
    if pop > 0.03:
        glow = glow * (tile * pop + (1 - pop))
    rgb += glow[:, None] * (c["clay"] * 0.85 + c["wet"] * 0.35 if inside_out else c["wet"] * 0.95)
