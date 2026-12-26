"""A traffic cone forgotten on a verge in the first snow, then the best dessert in the world.

At first one squat orange cone with two silvery bands stands on the floor, wide as the cube, and big slow
flakes slide along the roof, slip off its corners and drift down the posts. Every clear note lets a flake go.
The kick makes the cone hop, the snare shakes a flurry off it, and the snow climbs until only a white hill
with an orange blush is left. The drop turns the cone over in one real somersault: point down, heaped to the
roof with crushed blue-white ice, tipping from side to side, and every snare throws a splat of syrup on the
ice that runs down the front posts. Each scene has another flavour. In the verses it lands and is snowed in again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Snowcone", "artist": "Deadmau5", "bpm": 98, "seconds": 304}
SWATCHES = {"cone": "#ff4a00", "band": "#dfe8ff", "snow": "#c4dcff", "ice": "#5ea2ff",
            "cherry": "#ff0838", "berry": "#2410ff", "lime": "#5cff00", "grape": "#b400ff"}
FLAVOURS = ("cherry", "berry", "lime", "grape")
FLAKES = 12
H = 1.3


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    rng = cube.rng
    cell = np.floor((p + 1.5) / 0.13).astype(int)
    lumps = rng.random((24, 24, 24)).astype(np.float32)[cell[:, 0], cell[:, 1], cell[:, 2]]
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube),
            "x": p[:, 0], "y": p[:, 1], "z": p[:, 2], "lumps": lumps,
            "near": np.clip((p[:, 2] + 1.0) / 2.1, 0.06, 1).astype(np.float32),
            "front": np.flatnonzero(p[:, 2] > 0.9),
            "paths": [np.flatnonzero((v * p[:, 2] > 1.0) & ((np.abs(p[:, 0]) > 1.0) | (p[:, 1] > 1.0))) for v in (1, -1)],
            "flip": 0.0, "over": False, "fill": 0.0, "hop": 0.0, "tip": 0.0, "flurry": 9.0, "side": 1.0,
            "start": rng.uniform(-1.2, 1.2, FLAKES), "gone": np.linspace(0, 3.6, FLAKES),
            "back": np.arange(FLAKES) % 4 == 3, "next": 0,
            "splats": [], "last": 0, "alive": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, lumps = st["x"], st["y"], st["z"], st["lumps"]
    if f.discontinuity:
        st["splats"].clear()
        st["fill"], st["flurry"] = 0.0, 9.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, time):  # time in beats
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / time)))

    # --- which way up -----------------------------------------------------------
    if s.drop or s.storm > 0.75:
        st["over"] = True
    elif s.storm < 0.62:
        st["over"] = False
    ease("flip", float(st["over"]), 0.22 if st["over"] else 0.9)
    flip = st["flip"]
    if st["over"]:
        st["fill"] = 0.0
    else:
        st["fill"] = min(1.0, st["fill"] + beats * (0.004 + 0.011 * s.drive))
    st["hop"] = 1.0 if ear.kick else float(st["hop"] * np.exp(-beats / 0.35))
    if ear.snap:
        st["flurry"], st["side"] = 0.0, -st["side"]
        if flip > 0.5:
            st["splats"] = st["splats"][-2:] + [[st["side"] * (0.35 + 0.55 * ((st["last"] * 0.618) % 1)), 0.0, st["last"]]]
            st["last"] += 1
    st["flurry"] += beats
    ease("tip", 0.30 * np.sin(np.pi * (ear.beats + f.audio.beat) / 4) * flip, 0.5)

    # The last beats before a drop: the snow wins, and only a low drift is left
    bury = float(np.clip((9 - s.togo) / 6, 0, 1)) if s.togo < 90 else 0.0
    bury = 0.0 if st["over"] else bury

    # --- the cone, a real one, turned over about the crowd's line of sight -------
    turn = np.pi * flip + st["tip"]
    ca, sa = float(np.cos(turn)), float(np.sin(turn))
    up = y * ca - x * sa                         # along the cone, from its base at -1.3
    off = np.hypot(x * ca + y * sa, z)
    drive, alive = float(s.drive), float(alive)
    tall = -0.42 + 0.45 * st["hop"] * drive + 0.25 * flip - 0.9 * bury
    skin = (1.84 - 1.25 * (up - tall)) - off     # inside is positive
    body = np.clip(skin / 0.04, 0, 1)
    bands = np.clip(1.6 - np.abs(up - tall + 0.10) / 0.09, 0, 1) + np.clip(1.6 - np.abs(up - tall + 0.52) / 0.09, 0, 1)
    glow = (0.30 + 0.25 * s.drive + 0.45 * st["hop"] * s.drive) * (0.4 + 0.6 * alive)
    lit = body * st["near"]
    rim = np.clip(1.4 - np.abs(skin) / 0.09, 0, 1) * st["near"]
    rgb += ((glow * lit + 0.6 * rim) * alive)[:, None] * c["cone"]
    band = np.clip(bands, 0, 1) * lit
    rgb *= (1 - band)[:, None]
    rgb += (band * (0.55 + 0.45 * st["hop"]) * alive)[:, None] * c["band"]

    # --- the drift on the ground --------------------------------------------------
    deep = st["fill"] * 0.75 + 0.08
    if flip < 0.98:
        line = -1.36 + deep * (1 - 0.8 * bury) + 0.10 * np.sin(2.3 * x + 0.8) + 0.10 * lumps
        drift = np.clip((line - y) / 0.05, 0, 1) * (1 - flip)
        rgb *= (1 - 0.86 * drift)[:, None]
        rgb += (drift * st["near"] * (0.20 + 0.42 * lumps + 0.25 * st["hop"] * s.drive) * alive * (1 - 0.5 * bury))[:, None] * c["snow"]
        # the snare shakes a flurry loose, up one side and then the other
        if st["flurry"] < 1.6:
            a = st["flurry"]
            top = tall - 0.1 + 1.5 * a * (1.5 - 0.62 * a)
            puff = np.clip(1.3 - np.abs(y - top) / 0.32, 0, 1) * (lumps > 0.4) * (x * st["side"] > 0.2) * st["near"]
            rgb += (puff * (1 - a / 1.6) * s.drive * (1 - flip) * (1 - bury))[:, None] * c["snow"]

    # --- a heap of crushed ice, scooped up by the drop -----------------------------
    if flip > 0.02:
        rim_y = 0.80 - 0.84 * float(np.sin(st["tip"])) * x + 0.10 * st["hop"]
        heap = np.clip((y - rim_y) / 0.05, 0, 1) * np.clip(2 * flip - 0.6, 0, 1)
        rgb *= (1 - 0.92 * heap)[:, None]
        crush = np.where(lumps > 0.42 - 0.14 * st["hop"], 0.45 + 0.85 * (lumps - 0.3), 0.03)
        rgb += (heap * crush * st["near"] * (0.65 + 0.35 * st["hop"]) * alive)[:, None] * c["ice"]
        rgb += (heap * (lumps > 0.86) * st["near"] * (0.5 + 0.5 * h.level) * alive)[:, None] * c["snow"]
        # syrup: a splat on the ice that spreads, then runs down the front posts
        F = st["front"]
        fx, fy, fl, edge, paint = x[F], y[F], lumps[F], rim_y[F], rgb[F]
        for splat in st["splats"]:
            splat[1] += beats
            a, at = float(splat[1]), float(splat[0])
            if a > 6:
                continue
            wide = 0.55 * (1 - float(np.exp(-a / 0.3)))
            on_ice = np.clip((wide - np.abs(fx - at)) / 0.05, 0, 1) * (fy > edge)
            run = (fx * at > 0) * (np.abs(fx) > 1.0) * np.clip((fy - 1.2 + 0.7 * a) / 0.05, 0, 1) * (fy < edge + 0.05) * (0.6 + 0.4 * fl)
            wet = np.clip(on_ice + run, 0, 1) * (min(1.0, (6 - a) / 2.5) * flip)
            paint *= (1 - wet)[:, None]
            flavour = FLAVOURS[(s.scene + s.drops - 1 + (splat[2] % 2) * (s.drops > 1)) % 4]
            paint += (wet * float(0.65 + 0.35 * np.exp(-a / 0.6)))[:, None] * c[flavour]
        rgb[F] = paint

    rgb *= s.light

    # --- the flakes: each note lets one go ------------------------------------------
    st["gone"] += beats * (0.36 + 0.25 * s.drive)
    if h.note or (ear.beat and ear.beats % 2 == 0):
        k = st["next"]
        if st["gone"][k] > 1.6:
            st["gone"][k], st["start"][k] = 0.0, f.cube.rng.uniform(-1.0, 1.0)
            st["next"] = (k + 1) % FLAKES
    for back, path in enumerate(st["paths"]):
        px, py, paint = x[path], y[path], rgb[path]
        for k in np.flatnonzero(st["back"] == bool(back)):
            a, u = float(st["gone"][k]), float(st["start"][k])
            side = 1.0 if u > 0 else -1.0
            fall = a - (H - abs(u)) * 1.1
            gx, gy = (u + side * a / 1.1, H) if fall < 0 else (side * H, H - fall)
            if gy < -1.3 + deep or flip > 0.5 and (gy < -1.2 or gy > 0.5):
                continue
            gap = np.hypot(px - gx, py - gy)
            dot = np.clip(1.6 - gap / 0.13, 0, 1) * min(1.0, 4 * a + 0.3)
            tail = 0.35 * np.clip(1 - gap / 0.42, 0, 1) * ((py > gy) if fall > 0 else (px * side < gx * side))
            both = np.maximum(dot, tail)[:, None] * float(alive * s.hero_light * (1 - 0.8 * bury) * (0.4 if back else 1))
            paint *= 1 - 0.8 * both
            paint += both * float(0.75 + 0.25 * h.level)
        rgb[path] = paint
    np.clip(rgb, 0, 1, out=rgb)
