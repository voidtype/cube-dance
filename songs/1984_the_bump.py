"""The Bump, 1974 style. Two chunky blocks, burnt orange and avocado, sway to opposite walls and swing in to knock hips
on the second beat: low, high, then one of each. Every knock shoves three supergraphic stripes out of the middle,
round the frame and away. On the drop one misses: the blocks go right through each other, out of the far wall and back
in from the other side, cream wherever they overlap. Later they bump head to foot, then as two couples at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "The Bump (Tonite Only Remix)", "artist": "Hook 'n' Sling & Kid Kenobi", "bpm": 128, "seconds": 377}
SWATCHES = {"orange": "#ff4a00", "avocado": "#6f9a00", "mustard": "#ffb000", "brown": "#8a2408", "cream": "#ffe6b0"}
WALL = 2.05  # metres from the middle to where a block is right out of the cube


def block(xyz, x, y, roll, wide, tall):
    """Metres to the skin of a dancer at x, y on the crowd's side, leaning by roll."""
    u, v = xyz[0] - np.float32(x), xyz[1] - np.float32(y)
    co, si = np.float32(np.cos(roll)), np.float32(np.sin(roll))
    d = np.maximum(np.abs(co * u + si * v) - np.float32(wide), np.abs(co * v - si * u) - np.float32(tall))
    return np.maximum(d, xyz[2])


def setup(cube):
    at = Place(cube)
    flat = np.minimum(np.abs(at.x), np.abs(at.z))
    climb = np.where(at.post, 2 + at.y, np.where(at.y < 0, flat, 4 - flat)).astype(np.float32)
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": at, "climb": climb,
            "xyz": (cube.xyz[:, 0].astype(np.float32), cube.xyz[:, 1].astype(np.float32),
                    (np.abs(cube.xyz[:, 2] - 0.7) - 0.75).astype(np.float32)),
            "front": np.where(at.z > 0.7, 1.0, 0.0).astype(np.float32),
            "sep": 1.0, "knocks": 0, "waves": [], "pass": 0.0, "fat": 0.0, "clap": 9.0, "wait": 9.0,
            "highs": np.array([-1.0, -1.0]), "power": 0.0}


def render(f, rgb):
    m, c, dt, a = f.state, f.colour, f.dt, f.audio
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, storm, drive = s.ear, s.storm, s.drive
    b = dt / s.span
    alive = min(1.0, 3 * f.energy)
    near = np.clip(s.togo / 4, 0, 1)
    if f.discontinuity:
        m["waves"].clear()
        m.update(clap=9.0, wait=9.0)
    if s.drop:
        m["pass"] = 0.0
    m["power"] += (max(drive, storm) - m["power"]) * (1 - np.exp(-b / 1.0))
    power = m["power"]
    ease = lambda beats: 1 - np.exp(-b / beats)
    dance = "bump" if storm < 0.5 else ("miss", "headfoot", "couples")[(s.scene + s.drops - 1) % 3]

    # Hips meet on every second beat and are furthest apart on the one between
    p = (ear.beats % 2 + float(a.beat)) / 2
    m["sep"] += (abs(np.sin(np.pi * p)) - m["sep"]) * ease(0.07)
    sep = m["sep"]
    m["fat"] += (h.level - m["fat"]) * ease(0.15)
    if ear.beat and ear.beats % 2 == 0:
        m["knocks"] += 1
        # low, low, high, high, then one of each
        step = m["knocks"] // 2 % 4
        high = np.array([(-1, -1), (1, 1), (-1, 1), (1, -1)][step], float)
        m["now"] = high
        if drive > 0.35 and near > 0.9:
            m["waves"] = m["waves"][-2:] + [[0.0, high[0] > 0 if dance != "couples" else None]]
    m["highs"] += (m.get("now", m["highs"]) - m["highs"]) * ease(0.3)

    # --- the two dancers: boxes in metres, squashed as they knock, fattened by the bass
    squash = np.clip(1 - sep * 3, 0, 1)
    wide = (0.44 + 0.08 * m["fat"] * power) * (0.45 + 0.55 * near) * (1 - 0.12 * squash)
    tall = (0.48 + 0.14 * m["fat"] * power + 0.10 * storm) * (0.45 + 0.55 * near) * (1 + 0.15 * squash)
    rock = 0.30 * sep * power
    out = wide + (0.60 + 0.30 * power) * sep + (1 - near) * 0.55  # before a drop they back off for a run-up
    dancers = []
    if dance == "miss":
        # a jump a beat, straight through each other and out of the walls
        m["pass"] += b
        beat = m["pass"]
        hop = np.floor(beat) + np.clip((beat % 1) * 1.8, 0, 1) ** 2 * (3 - 2 * np.clip((beat % 1) * 1.8, 0, 1))
        x = (hop * 0.82 + WALL * 0.6) % (2 * WALL) - WALL
        dancers = [("orange", x, 0.72 * m["highs"][0], 0.5 * np.sin(np.pi * hop)),
                   ("avocado", -x, -0.72 * m["highs"][0], -0.5 * np.sin(np.pi * hop))]
        wide, tall = wide * 1.4, tall * 1.2
    elif dance == "headfoot":
        # one hangs from the roof, one stands on the floor, and they swap posts
        side = 1 if m["knocks"] % 4 < 2 else -1
        lift = tall + 0.55 * sep
        dancers = [("orange", 0.85 * side, lift, rock), ("avocado", 0.85 * side, -lift, -rock),
                   ("avocado", -0.85 * side, 1.15 - 0.5 * sep, rock), ("orange", -0.85 * side, -1.15 + 0.5 * sep, -rock)]
        wide *= 0.9
    elif dance == "couples":
        dancers = [("orange", -out, -0.85, -rock), ("avocado", out, -0.85, rock),
                   ("avocado", -out, 0.85, rock), ("orange", out, 0.85, -rock)]
        tall *= 0.75
    else:
        dancers = [("orange", -out, 0.78 * m["highs"][0], -rock), ("avocado", out, 0.78 * m["highs"][1], rock)]

    # --- the stripes a knock shoves out: mustard, brown, cream, hard-edged, along the edge that was hit
    reach = m["front"] if storm < 0.5 else np.maximum(m["front"], 0.7)
    for wave in m["waves"]:
        wave[0] += b
        t = wave[0]
        way = m["climb"] if wave[1] is False else 4 - m["climb"] if wave[1] else np.minimum(m["climb"], 4 - m["climb"])
        head = 2.3 * t ** 0.8
        for i, (name, light) in enumerate((("cream", 0.9), ("mustard", 0.8), ("brown", 0.7))):
            back = head - 0.30 * i - way
            band = (back > 0) & (back < 0.24)
            idx = np.flatnonzero(band)
            fade = light * (0.35 + 0.65 * power) * min(1.0, 2.2 - t)
            rgb[idx] += c[name] * (reach[idx] * max(0.0, fade))[:, None]
    m["waves"] = [w for w in m["waves"] if w[0] < 2.2]

    # --- claps: the outline of the dance floor, on the crowd's side
    m["clap"] += b
    m["wait"] += b
    if ear.snap and m["wait"] > 1.4 and drive > 0.4:
        m["clap"] = m["wait"] = 0.0
    tile = (np.floor((g.x + 1) * 4) + np.floor((g.z + 1) * 4)) % 2 == ear.beats // 2 % 2
    rgb += c["mustard"] * (tile * (g.y < -0.86) * ~g.corner * np.exp(-m["clap"] / 0.5) * power * near * 0.7)[:, None]
    rgb *= s.light

    # --- the hips, last and brightest
    bodies = {}
    for name, x, y, roll in dancers:
        d = block(m["xyz"], x, y, roll, wide, tall)
        bodies[name] = np.minimum(bodies[name], d) if name in bodies else d
    both = None
    level = alive * s.hero_light
    for name, d in bodies.items():
        solid = inside(d)
        rgb *= (1 - solid)[:, None]
        rgb += c[name] * (solid * level * (0.42 + 0.35 * power + 0.25 * m["fat"]))[:, None]
        rim = skin(d + 0.05, 0.05) * (0.25 + 0.75 * squash)
        rgb += c["cream"] * (rim * level * power * 0.6)[:, None]
        both = solid if both is None else both * solid
    rgb += c["cream"] * (both * level)[:, None]
    # the miss: a bright hole in each side wall as the first one falls through
    if s.since < 2.5:
        hole = np.abs(np.abs(g.z) + np.abs(g.y) - 0.9 * s.since) < 0.16
        rgb += c["cream"] * (hole * (np.abs(g.x) > 0.7) * np.clip(1.4 - s.since / 2, 0, 1))[:, None]
