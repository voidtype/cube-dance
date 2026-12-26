"""Banksia cones only open in a bushfire. Eight grey, woody lumps sit shut on the corners while a ragged
crimson fire crawls up from the floor, leaping at every kick and leaving black behind it, and the cones
stand dark against it with only their seams starting to glow. The fire sinks away before the drop, then
races up the whole frame, and as it passes each cone the seams split like mouths, white-hot inside. From
then on each bass note opens a mouth, the front ones first, and snares throw winged seeds up the posts,
spinning as they climb on the heat. Later the fire runs round the frame, and then burns from the crown
down. In the quiet after it, seeds sink through the dark and the first green shoots climb the front posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Red Heat", "artist": "Noisia", "bpm": 128.0, "seconds": 207}
SWATCHES = {"wood": "#6a5a50", "crimson": "#f0061c", "flame": "#ff5200", "white": "#fff0c4", "seed": "#ffcf70", "shoot": "#4dff3a"}
SEEDS = 36
# Corners in the order the bass opens them: front low left, front high right, front low right, front high left
ORDER = (1, 7, 5, 3)


def _patches(rng):
    """Smooth noise that wraps both ways, every level equally common."""
    n = np.fft.rfft2(rng.standard_normal((64, 256)))
    fy, fx = np.fft.fftfreq(64)[:, None] * 64, np.fft.rfftfreq(256)[None] * 256
    t = np.fft.irfft2(n * np.exp(-np.square(fy / 5) - np.square(fx / 34)))
    return (np.argsort(np.argsort(t.ravel())).reshape(t.shape) / t.size).astype(np.float32)


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    rng = cube.rng
    gaps = np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2)
    near = gaps.argmin(axis=1)
    d = gaps.min(axis=1)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    # Mouths: slanted seams wound round each cone, alternate ones higher
    c = cube.corner_xyz[near]
    lean = np.arctan2(z - c[:, 2], x - c[:, 0]) / TAU
    seam = np.abs((d / 0.19 + lean * 2 + near * 0.37) % 1.0 - 0.5) * 2  # 0 in the middle of a mouth
    px, pz = np.abs(x) > 0.96, np.abs(z) > 0.96
    post = px & pz
    which = np.where(z > 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3))
    turn = np.arctan2(z - np.sign(z) * 1.15, x - np.sign(x) * 1.15)
    around = np.arctan2(x, z) / TAU % 1.0  # 0 in the middle of the front
    size = np.where(cube.corner_xyz[:, 1] > 0, 0.62, 0.56)[near]
    cone = np.clip((size - d) * 30, 0, 1).astype(np.float32)
    on = np.flatnonzero(cone > 0)
    grain = rng.random(cube.n).astype(np.float32)
    bark = (0.10 + 0.20 * (seam > 0.55) * (0.5 + 0.5 * grain)) * cone
    return {"hero": Hero("bass", 45, 260), "score": Score(), "y": y, "z": z, "x": x, "near": near[on], "on": on, "cone": cone[on],
            "bare": 1 - 0.86 * cone, "seam": seam[on].astype(np.float32), "around": around.astype(np.float32), "post": post,
            "slit": (cone * np.clip((0.24 - seam) * 9, 0, 1))[on].astype(np.float32), "low": 0.15 * (y[on] < 0).astype(np.float32),
            "bark": bark[on, None].astype(np.float32), "steps": (y * 11).astype(int),
            "posts": np.flatnonzero(post), "which": which[post], "cos": np.cos(turn[post])[:, None], "sin": np.sin(turn[post])[:, None], "tex": _patches(rng),
            "col": (around * 256).astype(int) % 256, "col2": ((around * 256).astype(int) * 2 + 40) % 256, "rng": rng,
            "high": cube.corner_xyz[:, 1], "open": np.zeros(8), "leap": 0.0, "rise": 0.0, "burn": -1.25, "lap": 0.0,
            "seeds": np.zeros((SEEDS, 5)), "next": 0, "mouth": 0, "grow": 0.0, "climb": 0.0, "bite": 0.0}


def throw(s, many, fast, top=False):
    """Seeds: post, height, speed, spin, life in beats. Two in three are at the front."""
    for _ in range(many):
        k = s["next"] % SEEDS
        s["next"] += 1
        at = k % 2 if k % 3 else 2 + k // 3 % 2
        s["seeds"][k] = (at, 1.2 if top else -1.0 + 0.5 * s["rng"].random(), fast * (0.8 + 0.5 * s["rng"].random()),
                         TAU * s["rng"].random(), 1.0)


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, beats, y = m.ear, f.dt / m.span, s["y"]
    if f.discontinuity:
        s["open"][:], s["seeds"][:], s["grow"], s["burn"], s["climb"] = 0, 0, 0.0, -1.25, 0.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    busy = max(m.drive, m.storm)
    hot = float(np.clip((busy - 0.35) / 0.3, 0, 1))
    after = m.drops > 0
    storm = hot if after and m.storm > 0.35 else 0.0
    scene = m.scene % 3 if storm else 0

    # --- the fire ---
    if ear.kick and hot > 0.2:
        s["leap"] = 1.0
    s["leap"] *= np.exp(-beats / 0.55)
    s["climb"] = min(1.0, s["climb"] + beats / 56) if hot > 0.3 and not storm else 0.0 if storm else s["climb"]
    ending = m.togo < 8 and m.since > 8
    goal = -1.15 + 1.45 * s["climb"] if hot > 0.3 else -1.3
    if storm:
        goal = -0.70 + 0.30 * ear.rumble
    if ending:
        goal = -1.55 + 0.05 * m.togo
    s["burn"] += (goal - s["burn"]) * (1 - np.exp(-beats / (1.0 if goal < s["burn"] else 2.0)))
    s["rise"] += beats * way * (0.35 + 0.65 * hot)
    s["lap"] += beats * way / 8
    tex, col = s["tex"], s["col"]
    tongues = tex[int(s["rise"] * 9) % 64, (col + int(s["rise"] * 5)) % 256]
    teeth = np.square(tongues) * (0.75 + 0.60 * s["leap"]) * (0.45 + 0.55 * hot)
    top = s["burn"] + teeth + 0.30 * s["leap"] * hot
    height, sign = y, 1
    thick = 0.85
    if scene == 1:  # it runs round the frame, two fronts of it, and always lights the floor
        gone = (s["around"] * 2 - s["lap"]) % 1.0
        top = np.where(gone < 0.42, 2.0 * np.clip(1 - gone / 0.42, 0, 1) ** 0.6 - 0.9 + teeth, top - 0.15)
        thick = 1.3
    elif scene == 2:  # crown fire: it hangs from the top and drips down
        height, sign = -y, -1
    if m.since < 2.4 and m.drops:  # the race up the frame
        height, sign = y, 1
        top = -1.4 + 1.9 * m.since + teeth
        thick = 1.15
    depth = top - height
    lick = tex[(s["steps"] * sign - int(s["rise"] * 24)) % 64, s["col2"]]
    body = np.clip(depth * 22, 0, 1) * np.clip((thick - depth) * 5, 0, 1) * (np.clip((lick - 0.13) * 9, 0, 1))
    tip = np.clip(1 - depth / 0.22, 0, 1)
    fire = body * s["bare"] * (0.60 + 0.40 * s["leap"]) * (0.5 + 0.5 * max(hot, s["climb"]))
    paint = c["crimson"] + (c["flame"] - c["crimson"]) * tip[:, None]
    rgb += paint * (fire * alive)[:, None]
    if ending or hot < 0.5:  # embers still crawl along the floor and the cones
        ember = np.clip((lick - 0.80) * 9, 0, 1) * np.clip((0.1 - y) * 3, 0, 1) * s["bare"]
        rgb += c["crimson"] * (ember * 0.7 * alive * (1 - s["grow"]))[:, None]

    # --- the cones ---
    if m.drop:
        s["open"][:] = 0
        throw(s, 6, 1.6)
    if h.note and hot > 0.2:
        s["mouth"] += 1
    s["open"] *= np.exp(-beats / 0.6)
    if storm:
        if m.since < 4:  # split as the fire goes by
            s["open"] = np.maximum(s["open"], np.clip(((-1.4 + 1.9 * m.since) - s["high"]) * 3, 0, 1) * (0.75 + 0.25 * s["leap"]))
        elif h.on or s["leap"] > 0.95:
            a = ORDER[s["mouth"] % 4]
            b = ORDER[(s["mouth"] + 1) % 4]
            wide = 0.55 + 0.45 * h.level
            for k, w in ((a, wide), (a ^ 1, wide), (b, 0.45 * wide)):
                s["open"][k] = max(s["open"][k], w)
        if s["leap"] > 0.95:  # a kick bites with both low ones, or both high ones
            for k in ((1, 5) if ear.beats % 2 else (3, 7)):
                s["open"][k] = 1.0
    on, seam, gape = s["on"], s["seam"], s["open"][s["near"]].astype(np.float32)
    part = rgb[on] + c["wood"] * (s["bark"] * (1.5 * alive))
    # Shut, a seam is a thin line that warms as the fire gets near
    warm = np.minimum(0.25 + 1.1 * s["climb"] + 0.4 * h.level + s["low"], 1.1) if not storm else 0.35
    warm *= 1 - 0.8 * s["grow"]
    part += c["crimson"] * (s["slit"] * (warm * alive * (1 - gape)))[:, None]
    lips = 1.02 * gape
    mouth = s["cone"] * np.clip((lips - seam) * 7, 0, 1) * (gape > 0.06)
    core = np.clip(1.25 - seam / np.maximum(0.62 * lips, 0.05), 0, 1)
    part *= m.light * (1 - 0.75 * mouth[:, None])
    part += (c["flame"] + (c["white"] - c["flame"]) * core[:, None]) * (mouth * (0.45 + 0.7 * gape) * (alive * m.hero_light))[:, None]
    rgb *= m.light
    rgb[on] = part

    # --- winged seeds, going up on the heat or sinking in the quiet ---
    if ear.snap and storm and s["bite"] <= 0:
        throw(s, 5, 1.5)
        s["bite"] = 0.8
    s["bite"] -= beats
    calm = after and hot < 0.4 and alive > 0.3
    if calm and s["bite"] < -1.5:
        throw(s, 2, -0.22, top=True)
        s["bite"] = 0.0
    seeds, idx = s["seeds"], s["posts"]
    seeds[:, 1] += seeds[:, 2] * beats * way
    seeds[:, 3] += beats * way * (3.2 if storm else 1.4)
    seeds[(np.abs(seeds[:, 1]) > 1.42), 4] = 0
    live = seeds[seeds[:, 4] > 0]
    if len(live):
        off = y[idx][:, None] - live[None, :, 1]
        blade = s["cos"] * np.cos(live[None, :, 3]).astype(np.float32) + s["sin"] * np.sin(live[None, :, 3]).astype(np.float32)
        lit = (np.abs(off - 0.10 * blade) < 0.105) & (s["which"][:, None] == live[None, :, 0]) & (blade > -0.1)
        rgb[idx] += c["seed"] * (lit.any(axis=1) * 1.05 * alive * m.hero_light)[:, None]

    # --- after the fire: green shoots, a little more for every breath of bass ---
    s["grow"] = min(1.0, s["grow"] + beats / 26 * (0.5 + h.level)) if calm else max(0.0, s["grow"] - beats / 1.5)
    if s["grow"] > 0.01:
        px, py, front = s["x"][idx], y[idx], s["z"][idx] > 0
        tall = -1.4 + s["grow"] * (1.0 + 1.25 * front) + 0.10 * np.sign(px)
        leaf = np.abs((py * 2.6 + 0.25 * np.sign(px)) % 1.0 - 0.5) < 0.36
        stem = np.clip((tall - py) * 20, 0, 1) * leaf
        rgb[idx] += c["shoot"] * (stem * (0.45 + 0.45 * h.level) * alive * m.hero_light)[:, None]
