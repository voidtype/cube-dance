"""A teapot glaze that has gone crazy. A smooth celadon skin, almost dark, with one wet gleam sliding over
it. It cools too fast, so a hairline pings across a corner, white at the tip and tea brown behind. Maybe
that's all. Then another meets it at a right angle, tick, tick, until the net is everywhere and every
stab lights the one tile it is under. Once the drums are in, kick and snare knock on tiles at the front.

The drop pops the glaze off in eight great tiles round the front, solid celadon, each half a rail long, with a
thick seam of hot tangerine clay between neighbours. Every kick knocks them about and every stab bleaches one.
Then half of them fall off and leave their outlines, changing places every eight beats. Then whole rows slide
past each other. The second drop is the pot turned inside out: tiles of glowing clay, cold celadon seams.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Crazy Maybe - No Mana Remix", "artist": "Feed Me, Kill The Noise, Anjulie, No Mana", "bpm": 128, "seconds": 286}
SWATCHES = {"celadon": "#6fe0a8", "deep": "#1f9c78", "tea": "#b0501a", "clay": "#ff5a0a", "wet": "#d8ffe9"}


def setup(cube):
    rng, xyz = cube.rng, cube.xyz.astype(np.float32)
    p = turned(xyz, 0.42, 0.24, 0.16)  # three families of cracks, square to each other but not to the cube
    places = ((-1.15, -0.38, 0.33, 1.12), (-1.05, -0.45, 0.22, 0.98), (-1.2, -0.5, 0.36, 1.05))
    far, start, layer = [], [], []
    front = cube.corner_xyz[7]
    for k in range(3):
        layer.append(sum((p[:, k] > v).astype(int) for v in places[k]))
        for v in places[k]:
            d = p[:, k] - v
            on = np.flatnonzero(np.abs(d) < 0.03)
            # each crack starts from the light on its plane that is nearest the front corner, give or take
            o = xyz[on[np.argmin(np.linalg.norm(xyz[on] - front, axis=1) + 0.8 * rng.random(len(on)))]]
            far.append(d), start.append(np.linalg.norm(xyz - o, axis=1))
    layer = np.stack(layer, 1)
    _, cell = np.unique(layer @ np.array([25, 5, 1]), return_inverse=True)
    many = cell.max() + 1
    count = np.bincount(cell, minlength=many)
    far = np.stack(far, 1).astype(np.float32)
    # cracks come in the order they would reach out from the front corner, families taking turns
    order = np.array([3, 6, 10, 2, 11, 7, 1, 5, 9, 0, 4, 8])
    big = np.flatnonzero(count > 70)
    middle = np.stack([xyz[cell == b].mean(0) for b in big])
    ahead = big[middle[:, 2] > 0.35]
    # Round the front face as a square, for the eight great tiles, and in rows for when they slide
    g = Place(cube)
    size = np.maximum(np.abs(g.x), np.abs(g.y)) + 1e-6
    u, v = g.x / size, g.y / size
    lap = np.where(v >= 1 - 1e-5, u + 1, np.where(u >= 1 - 1e-5, 3 - v, np.where(v <= -1 + 1e-5, 5 - u, 7 + v)))
    face = np.flatnonzero(g.z > 0.7)
    rail = np.flatnonzero((g.z <= 0.7) & (g.z > -0.7))
    return {
        "front": face, "rail": rail, "tile": np.floor(lap[face] + 0.5).astype(int) % 8,
        "q": ((lap[face] + 0.5) % 1 - 0.5).astype(np.float32), "rim": size[face] > 0.93, "fx": g.x[face], "fy": g.y[face],
        "band": np.clip(np.floor((g.y[face] + 1) * 2), 0, 3).astype(int), "deepness": (1 - g.z[rail]) / 2,
        "nudge": np.zeros(8), "want": np.zeros(8), "wet8": np.zeros(8, np.float32), "shift": 0.0, "slid": 0,
        "knock": ahead[rng.permutation(len(ahead))], "taps": 0,
        "hero": Hero("stab", 300, 1600), "score": Score(), "at": g, "xyz": xyz,
        "far": np.abs(far[:, order]),
        "start": np.stack(start, 1).astype(np.float32)[:, order], "cell": cell,
        "big": big[np.argsort(np.linalg.norm(middle - front, axis=1))], "green": rng.uniform(0.35, 1.0, many).astype(np.float32),
        "hot": np.zeros(many, np.float32), "reach": np.zeros(12, np.float32), "cracks": 0, "wait": 0.0, "pop": 0.0,
        "slow": 0.0, "place": 0, "ping": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, cell = s.ear, f.dt / s.span, st["cell"]
    if f.discontinuity:
        for k in ("reach", "hot", "nudge", "wet8"):
            st[k][:] = 0
        st.update(cracks=0, wait=0.0, pop=0.0, ping=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.drops and s.storm > 0.45
    scene = (0, 1, 2, 1)[s.scene % 4] if storm else 0
    inside_out = s.drops >= 2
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
        st["want"] = f.cube.rng.uniform(-0.09, 0.09, 8)
        st["slid"] += 1
    st["nudge"] += (st["want"] - st["nudge"]) * (1 - np.exp(-beats / 0.12))
    st["shift"] += (st["slid"] * 0.25 - st["shift"]) * (1 - np.exp(-beats / 0.15))

    # --- the stab: the tile it's under
    st["hot"] *= np.exp(-beats / (1.2 if h.on else 0.45))
    st["wet8"] *= np.exp(-beats / 0.5)
    if h.note:
        st["place"] += 1
        st["hot"] *= 0.3
        if storm:
            st["wet8"][st["place"] * 3 % 8] = 1.0
        else:
            near = st["big"][: 4 + 2 * st["cracks"]]
            st["hot"][near[st["place"] * 3 % len(near)]] = 1.0
    if (ear.kick or ear.snap) and s.drive > 0.5 and s.togo > 8 and not storm:  # a knuckle on the pot
        st["taps"] += 1
        some = st["knock"][(st["taps"] * 2 + np.arange(2)) % len(st["knock"])]
        st["hot"] *= 0.45  # so a drum roll moves about and never fills the pot
        st["hot"][some] = np.maximum(st["hot"][some], 0.8 if ear.snap else 0.55)
    hot = st["hot"]

    # --- draw it
    white, deep, brown = (np.zeros(f.cube.n, np.float32) for _ in range(3))
    x = st["xyz"]
    t = st["slow"]
    breath = 0.15 + 0.85 * np.clip((s.togo - 1) / 7, 0, 1)   # held for eight beats before a drop
    if pop < 0.97:
        spot = np.array([1.1 * np.cos(0.11 * t + 0.6), 0.75 * np.sin(0.07 * t + 1.2), 1.25 * np.sin(0.11 * t + 0.9)], np.float32)
        d = np.sqrt(np.square(x - spot).sum(1))
        gleam = np.clip((0.78 - d) * 9, 0, 1) * (0.35 + 0.65 * np.clip((d - 0.3) * 3, 0, 1))
        calmly = (1 - pop) * alive * 0.75 * breath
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
    rgb += white[:, None] * c["wet"]
    rgb += deep[:, None] * c["deep"] + brown[:, None] * c["tea"]
    if pop > 0.03:
        i, q, tile = st["front"], st["q"], st["tile"]
        blast = float(np.exp(-s.since / 1.5))
        glaze, bed = (c["clay"], c["celadon"]) if inside_out else (c["celadon"], c["clay"])
        half = 0.37 - 0.03 * ear.thump - 0.07 * blast   # the seam opens on each kick
        if scene == 2:   # rows, every other one going the other way, a quarter tile a beat
            way = np.where(st["band"] % 2, 1, -1)
            along = st["fx"] * 1.25 + way * st["shift"] + 0.25
            solid = np.abs(along % 1 - 0.5) < 0.36
            seam = ~solid
            shade = np.where(st["band"] % 2, 0.95, 0.70)
            wet = st["wet8"][(st["band"] * 2 + np.floor(along).astype(int)) % 8]
        else:
            off = np.abs(q - st["nudge"][tile])
            solid = off < half
            seam = (np.abs(q) > 0.36) & ~solid
            shade = (0.68 + 0.14 * (tile % 3))
            wet = st["wet8"][tile]
            if scene == 1:   # half of them have dropped off, and only the outline is left
                gone = (tile + ear.beats // 8) % 2 == 0
                line = solid & gone & (st["rim"] | (off > half - 0.05))
                solid = solid & ~gone
                rgb[i] += glaze * (line * 0.40 * pop)[:, None]
        lit = pop * (1 - 0.2 * h.shine)
        rgb[i] += (glaze + (c["wet"] - glaze) * (0.75 * wet * s.hero_light)[:, None]) * (solid * shade * lit)[:, None]
        rgb[i] += bed * (seam * pop * (0.80 + 0.20 * ear.thump))[:, None]
        # behind the tiles the bed glows a little way down the rails, further on the kick
        r = st["rail"]
        rgb[r] += bed * ((st["deepness"] < 0.20 + 0.16 * ear.thump + 0.5 * blast) * pop * 0.6)[:, None]
    rgb *= s.light
    glow = hot[cell] * alive * s.hero_light
    rgb += glow[:, None] * c["wet"] * (0.8 * (1 - pop) * breath)
    np.clip(rgb, 0, 1, out=rgb)
