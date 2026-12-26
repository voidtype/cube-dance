"""A two-ply rope coming undone. On one front post a rust strand and a sea-blue one are wound so tightly they look like one
thing. The rope runs on round the front, and every four bars it loses another turn: the twist gets longer and black opens between
the strands, until they only touch at the crossings, which glint for the voice. Then the last turn lets go. Rust whips off
along the roof and blue along the floor, opposite ways, each with the other's kink, until they're wound up again to part once
more, from the other post and with a wilder kink."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Go Your Own Way - 2004 Remastered Edition", "artist": "Fleetwood Mac", "bpm": 135.51, "seconds": 224}
SWATCHES = {"rust": "#e8420a", "sea": "#3fb4d8", "cream": "#fff0d2", "deep": "#0c3a5a"}
TURNS = (3.5, 2.5, 1.5, 0.75)       # twists in each edge, one step every four bars
GAPS = (0.14, 0.42, 0.62, 0.78)     # how much black there is between the strands


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    a = float(np.abs(xyz).max())
    # Which way each light's edge runs: the axis it's furthest from the end of
    along = np.abs(xyz).argmin(axis=1)
    front = z > 0
    # Up the left front post, over the roof, down the right one and back along the floor
    p = np.select([(along == 1) & (x < 0), (along == 0) & (y > 0), (along == 1) & (x >= 0), (along == 0) & (y <= 0)],
                  [(y + a) / (2 * a), 1 + (x + a) / (2 * a), 2 + (a - y) / (2 * a), 3 + (a - x) / (2 * a)], 0.0)
    corner = np.where(y > 0, np.where(x < 0, 1.0, 2.0), np.where(x < 0, 0.0, 3.0))
    p = np.where(along == 2, corner + (a - z) / (2 * a), np.where(front, p, p + 1))
    across = np.where(along == 1, np.abs(x) - 1.15, np.abs(y) - 1.15)
    across = np.clip(across / 0.18, -1.2, 1.2)     # the truss is 36 cm wide
    lap = np.where(z >= np.abs(x), x, np.where(x > np.abs(z), 2 * a - z, np.where(-z >= np.abs(x), 4 * a - x, 6 * a + z))) / (2 * a) % 4
    level = np.where(along == 2, 0.75, np.where(front, 1.0, 0.0))
    return {"voice": Hero("voice", 260, 1300), "score": Score(fade=False), "y": y, "p": p.astype(np.float32),
            "across": across.astype(np.float32), "lap": lap.astype(np.float32), "level": level.astype(np.float32),
            "square": front & (along != 2),
            "side": np.where(z > 0.95, 1.0, np.where(z > -0.95, 0.75, 0.5)).astype(np.float32),
            "turns": 3.5, "swing": 0.14, "roll": 0.0, "pull": 0.0, "crack": 0.0, "count": 0, "free": 0.0,
            "whips": [], "short": 0.0, "long": 0.0, "swell": 0.0, "sides": 0.0, "drift": 0.0}


def render(f, rgb):
    st, c, v = f.state, f.colour, f.state["voice"]
    s = st["score"].follow(f, v)
    ear, beats = s.ear, f.dt / s.span
    y, p = st["y"], st["p"]
    if f.discontinuity:
        st["whips"].clear()
        st.update(count=0, free=0.0, turns=3.5, swing=0.14, sides=0.0, short=0.0, long=0.0)
    alive = min(1.0, 4 * f.energy)
    if ear.beat and alive > 0.3:
        st["count"] += 1
    n = st["count"]
    # A chorus is only a little louder than a verse here, so compare the last seconds with the last half minute
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy * 0.3
    st["short"] += (loud - st["short"]) * (1 - np.exp(-f.dt / 1.5))
    st["long"] += (loud - st["long"]) * (1 - np.exp(-f.dt / 18))
    up = np.clip((st["short"] / max(st["long"], 1e-3) - 0.98) * 6, 0, 1)
    st["swell"] += (up - st["swell"]) * (1 - np.exp(-beats / 3))
    swell = st["swell"]

    lap_, m = n // 128, n % 128            # wound up and let go once every 32 bars
    act = min(m // 16, 3)
    loose = m >= 64
    st["free"] = min(1.0, st["free"] + beats / 2) if loose else max(0.0, st["free"] - beats / 2)
    free = st["free"]
    sides = float(act >= 2 or loose or lap_ > 0)
    st["sides"] += (sides - st["sides"]) * (1 - np.exp(-beats / 2))
    ease = 1 - np.exp(-beats / 1.2)
    st["turns"] += (TURNS[act] - st["turns"]) * ease
    st["swing"] += (GAPS[act] - st["swing"]) * ease
    if ear.kick:
        st["pull"] = 1.0
    if ear.snap:
        st["crack"] = 1.0
        st["whips"] = st["whips"][-3:] + [0.0]
    st["pull"] *= np.exp(-beats / 0.4)
    st["crack"] *= np.exp(-beats / 0.4)
    st["roll"] += beats * (0.10 + 0.45 * st["pull"] + 0.25 * v.level)
    st["drift"] += beats * (0.10 + 0.10 * s.drive + 0.25 * st["pull"])
    rust = np.zeros_like(y)
    sea = np.zeros_like(y)
    glint = np.zeros_like(y)

    if free < 1:
        # --- still a rope. It starts on one post and runs on round the front, then down the sides
        reach = 1.0 if n < 16 else 1.0 + (n - 16 + float(f.audio.beat or 0)) * 0.6
        q = p if lap_ % 2 == 0 else 3 - p
        # The lay of the rope: each strand crosses the truss on a slant
        angle = float(2 * np.pi * st["turns"]) * q - float(2 * np.pi * (st["roll"] % 1.0)) + 0.9 * st["across"]
        wave_ = np.sin(angle)
        gap = float(st["swing"] - 0.16 * st["pull"])
        here = np.clip((float(reach) - p) * 12, 0, 1) * np.where(st["square"], 1.0, st["level"] * float(st["sides"])) * float(1 - free)
        rust += np.clip((wave_ - gap) * 5, 0, 1) * here
        sea += np.clip((-wave_ - gap) * 5, 0, 1) * here
        cross = np.clip((0.16 * float(1 + 1 / st["turns"]) - np.abs(wave_)) * 8, 0, 1) * here
        glint += cross * float(0.95 * v.level * (st["turns"] < 3) + 0.6 * st["crack"])
        if n >= 32:                 # the end not yet used hums underneath, so the kick has a floor
            sea += (y < -1.0) * 0.5 * st["pull"] * st["side"] * float(1 - free)
    if free > 0:
        # --- let go: opposite roads, each with the other's kink
        kink = float(0.42 + 0.14 * swell)
        bends = 2.5 if lap_ % 2 == 0 else 4.5
        a = bends * np.pi * st["lap"] - float(2 * np.pi * st["drift"])
        b = bends * np.pi * st["lap"] + float(2 * np.pi * st["drift"])
        high = 1.08 - kink * (1 + np.sin(a)) * free
        low = -1.08 + kink * (1 + np.sin(b)) * free
        wide = float(0.27 + 0.07 * st["pull"])
        out = np.abs((st["lap"] + 2) % 4 - 2)                # 0 at the front, 2 at the back
        shown = np.clip((free * 2.6 - out) * 6, 0, 1) * st["side"]
        rust += np.clip((wide - np.abs(y - high)) * 12, 0, 1) * shown
        sea += np.clip((wide - np.abs(y - low)) * 12, 0, 1) * shown
        # loose ends lie along the rails they left by
        rust += (y > 1.0) * float(0.12 + 0.4 * st["pull"]) * shown * st["square"]
        sea += (y < -1.0) * float(0.12 + 0.4 * st["pull"]) * shown * st["square"]
        for i, age in enumerate(st["whips"]):               # each snare cracks a bright bend out from the front
            glint += np.clip(1 - np.abs(out - age * 1.1) * 5, 0, 1) * (np.abs(y) > 0.95) * max(0.0, 1 - age / 1.9) * shown
        glint += np.clip(1 - np.abs(high - low) * 3, 0, 1) * (rust + sea > 0.5) * v.level
    st["whips"] = [w + beats for w in st["whips"] if w < 1.9]

    power = alive * (0.72 + 0.16 * swell + 0.12 * st["pull"]) * (0.6 if n < 16 else 1.0)
    rgb += c["rust"] * (np.minimum(rust, 1) * power)[:, None]
    rgb += c["sea"] * (np.minimum(sea, 1) * power)[:, None]
    g = np.minimum(glint, 1)
    rgb *= (1 - 0.7 * g)[:, None]
    rgb += c["cream"] * (g * alive)[:, None]
