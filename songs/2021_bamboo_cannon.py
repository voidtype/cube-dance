"""A bamboo cannon, the kind let off in the village at new year. One jointed tube lies along a bottom edge
with its mouth half way across, and a small orange match climbs down the post to the hole at the back.
It touches: a hollow blue cough, nothing. Blow on the embers, try again. In the breakdown the gas builds
up blue in the bore while the match waits. The drop goes off: a fireball at the mouth, a tilted ring of
violet smoke bowls out across the cube, and the recoil makes every joint jump a notch. Each stab is a hot
spark that hops on by one joint, in the drop right out of the mouth, up a post and over the roof. The gun
is somewhere else every eight bars, and in the second drop two of them shoot at each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU, ball

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Angger_Dimas-Boom_Do_It_Like_That_Original_Mix_", "artist": "", "bpm": 128.0, "seconds": 261}
SWATCHES = {"bamboo": "#4f8f1c", "joint": "#d9e8a0", "fire": "#ff4d00", "white hot": "#fff0c8", "gas": "#1457ff",
            "smoke": "#7c34ff", "ash": "#4a22a0"}
KNOBS = {"sparks": Knob(1.0, 0, 1.5), "smoke": Knob(1.0, 0.2, 1.5)}
PADS = {"boom": Pad("fire", "fire"), "cough": Pad("fire", "gas")}
GUNS = ((4, 5, 7, 3), (1, 5, 7, 6), (5, 4, 6, 7), (5, 1, 3, 7))  # breech, along to, up to, over to
FACING = (3, 0, 1, 2)
LONG = 0.52  # the tube, in edges


def setup(cube):
    g = Place(cube)
    guns = []
    for a, b, up, over in GUNS:
        idx, along = cube.route(a, b)
        tube = along < LONG
        start, end = cube.corner_xyz[a], cube.corner_xyz[b]
        mouth = start + (end - start) * LONG
        aim = (end - start) / 2.6 + np.array([0, 0.45, 0])
        aim /= np.linalg.norm(aim)
        off = cube.xyz - mouth
        w = off @ aim
        wide = np.sqrt(np.maximum(np.square(off).sum(axis=1) - w**2, 0))
        trail = np.full(cube.n, -1.0, np.float32)
        for i, (p, q) in enumerate(((a, b), (b, up), (up, over))):
            j, t = cube.route(p, q)
            fresh = trail[j] < 0
            trail[j[fresh]] = i + t[fresh]
        post, high = cube.route(a, a ^ 2)
        guns.append({"idx": idx[tube], "along": along[tube] / LONG, "mouth": mouth, "breech": start,
                     "w": (w + 0.10 * wide**2).astype(np.float32), "wide": wide.astype(np.float32),
                     "far": np.linalg.norm(off, axis=1).astype(np.float32), "trail": trail, "post": post, "high": high,
                     "turn": np.arctan2(off @ np.cross(aim, [0, 1, 0]), off[:, 1]) / TAU})
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "at": g, "guns": guns, "rings": [], "puffs": [],
            "clock": 0.0, "tried": 0, "gun": 0, "kick": [0.0, 0.0], "slip": [0.0, 0.0], "step": 0, "sparks": [],
            "act": -1, "shot": 0, "gas": 0.0, "blow": 0.0, "haze": 0.0, "roll": 0.0}


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear = s.ear
    b = f.dt / s.span
    if f.discontinuity:
        for name in ("rings", "puffs", "sparks"):
            m[name].clear()
        m.update(act=-1, gas=0.0, haze=0.0)
    alive = min(1.0, 4 * f.energy)
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.4
    calm = s.drive < 0.5
    act = (s.scene + s.drops - 1) % 4 if wild else -1
    if act != m["act"]:
        if wild:
            m["gun"] = act
        m["act"] = act
        m["sparks"].clear()
    pair = [m["gun"]] + ([FACING[m["gun"]]] if wild and s.drops >= 2 else [])

    # --- when it goes off, and when it doesn't ---------------------------------------------------
    boom = -1
    if s.drop or f.pad["boom"].pressed:
        boom, m["shot"] = 0, 0
    elif wild and ear.beat:
        m["shot"] += 1
        every = 2 if len(pair) > 1 else 4
        if m["shot"] % every == 0:
            boom = m["shot"] // every % len(pair)
    if boom >= 0:
        m["rings"] = m["rings"][-3:] + [[0.0, pair[boom], m["shot"] == 0]]
        m["kick"][boom] = 1.0
        m["slip"][boom] += 1
        m["haze"] = 1.0
    for i in (0, 1):
        m["kick"][i] *= np.exp(-b / 0.5)
    was = m["clock"]
    m["clock"] = (was + b * (not wild)) % 16
    touch = was < 12 <= m["clock"]
    if (touch and not calm and not wild) or f.pad["cough"].pressed:
        m["puffs"] = m["puffs"][-2:] + [[0.0, m["gun"]]]
        m["tried"] += 1
        m["slip"][0] += 0.25
    m["gas"] += (min(1.0, s.calm / 28) * calm - m["gas"]) * (1 - np.exp(-b / (1.5 if calm else 0.1)))
    m["haze"] *= np.exp(-b / 5)
    m["roll"] += b * 0.22

    # --- the smoke: a tilted ring rolling away from the mouth --------------------------------------
    for ring in m["rings"]:
        ring[0] += b
    m["rings"] = [r for r in m["rings"] if r[0] < 4.2]
    for age, which, first in m["rings"]:
        gun = m["guns"][which]
        front = 3.3 * (1 - np.exp(-age / 1.6)) * 1.05 - 0.25
        reach = 0.7 + 3.4 * age
        gone = np.clip((4.2 - age) / 1.8, 0, 1)
        off = gun["w"] - front
        lump = (9 * gun["turn"] + m["roll"] * 4 + 1.2 * g.lane) % 1.0 < 0.40 + 0.5 * gone
        body = (np.abs(off) < 0.17 + 0.05 * age) & (gun["wide"] < reach) & lump
        wisp = (off < 0) & (off > -1.0) & (gun["wide"] < reach) & (((g.grain * 7 - m["roll"]) % 1.0) < 0.16 * gone)
        much = gone * k["smoke"] * alive
        rgb += (c["smoke"] * (1.1 * much)) * body[:, None]
        rgb += c["ash"] * (wisp * 0.9 * much)[:, None]
        rgb += c["white hot"] * (body * (np.abs(off) < 0.05) * np.clip(1 - age / 1.5, 0, 1) * 0.6)[:, None]
        if age < 0.7:  # the fireball itself
            size = (1.75 if first else 1.15) * np.sqrt(age / 0.7) + 0.2
            burn = 1 - age / 0.7
            rgb += c["fire"] * ((gun["far"] < size) * (gun["far"] > size * (1 - 1.4 * burn)) * 1.2)[:, None]
            rgb += c["white hot"] * ((gun["far"] < size * burn * 0.8) * 1.0)[:, None]

    # --- a cough: blue, hollow, and over at once --------------------------------------------------------
    for puff in m["puffs"]:
        puff[0] += b
    m["puffs"] = [p for p in m["puffs"] if p[0] < 2.2]
    for age, which in m["puffs"]:
        far = m["guns"][which]["far"]
        size = 0.25 + (1.0 + 0.22 * (m["tried"] % 4)) * (1 - np.exp(-age / 0.6))
        rgb += c["gas"] * ((np.abs(far - size) < 0.10) * np.clip(2.2 - age, 0, 1) * 1.2 * alive)[:, None]

    # --- the tube ------------------------------------------------------------------------------------------
    for i, which in enumerate(pair):
        gun = m["guns"][which]
        idx, along = gun["idx"], gun["along"]
        jump = m["slip"][i] + 0.35 * m["kick"][i] * np.cos(9 * m["kick"][i])
        cell = (along * 5 + jump) % 1.0
        joint = cell < 0.17
        lit = alive * (0.80 + 0.30 * ear.thump * s.drive + 0.5 * m["kick"][i])
        rgb[idx] += c["bamboo"] * (~joint * (cell > 0.24) * 0.75 * lit)[:, None]
        rgb[idx] += c["joint"] * (joint * 1.1 * lit)[:, None]
        if m["gas"] > 0.02:  # gas creeping up the bore, shivering
            full = along < m["gas"] + 0.03 * np.sin(TAU * 3 * m["clock"])
            rgb[idx] *= (1 - 0.9 * full)[:, None]
            rgb[idx] += c["gas"] * (full * (0.75 + 0.25 * np.sin(TAU * (2 * m["clock"] - 3 * along))) * 1.2)[:, None]
            halo = np.abs(gun["far"] - (0.3 + 0.35 * m["gas"] * (1 + np.sin(TAU * m["clock"] / 4)))) < 0.05
            rgb += c["gas"] * (halo * m["gas"] * 0.9)[:, None]
    # --- the match comes down the post at the back, and embers breathe after a miss
    if not wild:
        gun = m["guns"][m["gun"]]
        t = m["clock"]
        at = 0.95 - 0.83 * np.clip((t - 1) / 11, 0, 1) if not calm else 0.22 + 0.5 * (1 - m["gas"])
        there = np.clip(t, 0, 1) * (t < 12.4) if not calm else 1.0
        flick = 0.8 + 0.2 * np.sin(TAU * 1.7 * t)
        near = np.abs(gun["high"] - at)
        rgb[gun["post"]] += c["fire"] * ((near < 0.055) * there * flick * 1.2 * alive)[:, None]
        rgb[gun["post"]] += c["white hot"] * ((near < 0.02) * there * alive)[:, None]
        if t > 12.4 and not calm:
            breath = np.sin(np.pi * (t - 12.4) / 1.8) ** 2
            coal = ball(f.cube.xyz - gun["breech"], 0.25 + 0.25 * breath) < 0
            rgb += c["fire"] * (coal * (g.grain < 0.6) * (0.15 + 0.7 * breath) * alive)[:, None]
    if m["haze"] > 0.05 and not m["rings"]:
        rgb += c["ash"] * (((g.grain * 9 - m["roll"]) % 1.0 < 0.08) * (g.y > 0) * m["haze"] * alive)[:, None]
    rgb *= s.light

    # --- the stabs: a spark that hops on, joint by joint -----------------------------------------------------
    if h.note:
        m["step"] += 1
        m["sparks"] = m["sparks"][-4:] + [[0.0, m["step"]]]
    for one in m["sparks"]:
        one[0] += b
    m["sparks"] = [q for q in m["sparks"] if q[0] < 1.4]
    cells = 15 if wild else 3
    for which in pair:
        trail = m["guns"][which]["trail"]
        for age, step in m["sparks"]:
            glow = np.exp(-age / 0.40)
            hot = np.exp(-age / 0.14)
            cell = (trail * 5 >= step % cells) & (trail * 5 < step % cells + 0.86)
            much = glow * k["sparks"] * s.hero_light * alive
            rgb[cell] = rgb[cell] * (1 - 0.9 * glow * s.hero_light) + (c["fire"] + (c["white hot"] - c["fire"]) * hot) * (1.25 * much)
    f.light("boom", c["fire"], 0.3 + 0.7 * max(m["kick"]))
