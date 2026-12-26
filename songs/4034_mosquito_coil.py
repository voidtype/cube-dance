"""A mosquito coil on a verandah at night. A dark green coil runs once round the front of the frame and
then once round the back, and orange embers eat along it, biting further on every kick with a ring of
firelight. Behind them there's only pale ash. The guitar lets off threads of blue smoke that lean and climb the posts,
and the snare is a breath of wind that crosses the frame and blows sparks off the ember. When a coil is
finished the whole curl of ash drops to the floor in one piece, and a fresh green one winds itself on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Before Too Long", "artist": "Paul Kelly", "bpm": 133.6, "seconds": 203}
SWATCHES = {"coil": "#0c8a2a", "ember": "#ff4a00", "core": "#ffd070", "ash": "#b9b0a6", "smoke": "#2f6dff", "wind": "#a8d4ff"}
PATH = (1, 3, 7, 5, 1, 0, 2, 6, 4, 0)  # corners: round the front clockwise, back a side, round the back
HALF = 4.5  # edges for each of the two embers
BURN = 32   # beats a coil lasts


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    p = np.full(cube.n, -1.0, np.float32)
    for i, (a, b) in enumerate(zip(PATH[:-1], PATH[1:])):
        idx, along = cube.route(a, b)
        new = p[idx] < 0
        p[idx[new]] = i + along[new]
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": g, "p": p, "on": p >= 0,
            "half": np.where(p >= 0, p % HALF, 99.0).astype(np.float32), "corner_xyz": np.asarray(cube.corner_xyz),
            "dash": (np.abs((p * 6) % 1.0 - 0.5) < 0.33), "xyz": cube.xyz.astype(np.float32),
            "front": np.where(g.z > 0.7, 1.0, 0.24).astype(np.float32),
            "burnt": 0.0, "goal": 0.0, "fall": 9.0, "kick": 0.0, "snap": 0.0, "snaps": 0, "rise": 0.0, "busy": 0.0,
            "quiet": 9.0, "beats": 0.0, "shown": 0.0}


def spot(m, along):
    i = min(int(along), 8)
    a, b = m["corner_xyz"][PATH[i]], m["corner_xyz"][PATH[i + 1]]
    return a + (b - a) * (along - i)


def add(rgb, tone, much):
    """Add a colour only where there's any of it, which is far quicker than everywhere."""
    i = np.flatnonzero(much > 0.004)
    rgb[i] += np.outer(much[i], tone)


def render(f, rgb):
    m, c = f.state, f.colour
    g, h, front, half = m["at"], m["hero"], m["front"], m["half"]
    s = m["score"].follow(f, h)
    ear, beat = s.ear, f.dt / s.span
    if f.discontinuity:
        m.update(burnt=0.0, goal=0.0, fall=9.0, kick=0.0, snap=0.0)
    alive = min(1.0, 3 * f.energy)
    m["beats"] += beat
    m["quiet"] = 0.0 if ear.kick else m["quiet"] + beat
    want = max(s.drive, 0.8 * (m["quiet"] < 3)) * alive
    m["busy"] += (want - m["busy"]) * (1 - np.exp(-beat / 1.5))
    busy, storm = float(m["busy"]), float(s.storm)
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beat / 0.5)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beat / 0.6)
    m["snaps"] += ear.snap
    k, w = float(m["kick"]), float(m["snap"])

    # --- burning: a slow creep, and a bite on every beat -------------------------------------
    m["goal"] += beat * HALF / BURN * (0.35 if busy > 0.4 else 0.6)
    if ear.beat and busy > 0.4:
        m["goal"] += HALF / BURN * 0.65 * (1 + 0.5 * storm)
    m["burnt"] += (m["goal"] - m["burnt"]) * (1 - np.exp(-beat / 0.12))
    m["fall"] += beat
    if m["goal"] >= HALF or s.drop and m["goal"] > 0.6:
        m.update(goal=0.0, burnt=0.0, fall=0.0)
    burnt, fall = m["burnt"], m["fall"]
    fresh = np.clip((fall * 1.6 - half) * 6, 0, 1) if fall < 4 else 1.0  # the new coil winds on
    ahead = half > burnt

    # --- the coil. The bass rolls along what's left of it ------------------------------------------
    roll = 0.5 + 0.5 * np.sin(2 * np.pi * (m["p"] * 0.75 - float(m["beats"] * 0.5)))
    green = 0.13 + (0.32 + 0.75 * ear.rumble * busy) * roll ** 2
    add(rgb, c["coil"], ahead * m["on"] * m["dash"] * fresh * front * green * alive)
    ash = (~ahead) & m["on"] & (g.grain > 0.74)
    add(rgb, c["ash"], ash * front * (0.22 + 0.12 * w) * alive)
    if fall < 3:  # the old one goes down in one piece and breaks on the floor
        top = 1.15 - 0.62 * fall ** 2
        drop = np.abs(g.y - top) < 0.2
        dust = (g.y < -0.7) * (fall > 1.7) * (np.abs(g.x) < (fall - 1.7) * 1.8) * (1 - fall / 3) * 2
        add(rgb, c["ash"], (drop * 1.0 + dust) * front * alive)

    # --- smoke, leaning off to one side as it climbs --------------------------------------------------
    m["rise"] += beat * (0.10 + 0.22 * h.level)
    lean = 0.16 * np.sin(2.2 * g.y + float(m["rise"] * 10.2)) + 0.20 * g.x + 0.14 * g.z
    puff = np.abs((g.y * 0.75 - float(m["rise"] * 1.6) + lean) % 1.0 - 0.5) * 2
    wide = 0.05 + 0.17 * h.shine * (0.5 + 0.5 * h.level)
    smoke = np.clip((wide - puff) * 14, 0, 1) * (g.post | ~m["on"] | (g.y > 0.8))
    add(rgb, c["smoke"], smoke * (0.35 + 0.75 * h.level) * np.where(g.z > 0.7, 1.0, 0.5) * alive)

    # --- the wind on the snare, from the left, then from the right -----------------------------------
    side = 1 if m["snaps"] % 2 else -1
    gust = side * g.x + 0.35 * g.y - (1.5 - 3.0 * w)
    sheet = np.clip(1.4 - np.abs(gust) / 0.13, 0, 1)
    add(rgb, c["wind"], sheet * front * (w > 0.04) * busy * (0.45 + 0.4 * storm))

    rgb *= s.light
    # --- the embers -------------------------------------------------------------------------------------
    flare = max(k * busy, 0.6 * w * storm)
    for start, power in ((0.0, 1.0), (HALF, 0.75)):
        at = spot(m, start + min(burnt, HALF - 1e-3))
        away = np.sqrt(np.square(m["xyz"] - at).sum(axis=1))
        ring = np.clip(1.4 - np.abs(away - (1 - k) * 1.7) / 0.13, 0, 1) * (k > 0.1)
        near = np.clip(1.5 - away / (0.35 + 0.45 * flare), 0, 1)
        lit = np.flatnonzero(near)
        rgb[lit] *= (1 - 0.9 * near[lit])[:, None]
        add(rgb, c["ember"], (near * (0.9 + 0.5 * flare) + ring * k ** 0.7 * 0.9 * busy) * power * alive * s.hero_light)
        core = np.clip(1.5 - away / (0.13 + 0.14 * flare), 0, 1)
        add(rgb, c["core"], core * power * alive * s.hero_light)
        # sparks run on ahead along the coil
        lead = half - burnt
        mine = (m["p"] >= start) & (m["p"] < start + HALF)
        spark = mine & (g.grain > 0.72) & (np.abs(lead - (1 - w) * 1.5) < 0.22)
        add(rgb, c["core"], spark * w * busy * power * s.hero_light)
