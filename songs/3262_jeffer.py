"""Somebody has lost their mate at a festival campsite and is shouting his name. One white head torch
bobs along the front floor edge between glowing tents, stops, and throws a hard beam up at nothing.
A second joins from the other side, then an amber one, then a sleepy pink one, all pointing at the
wrong place. In the chorus the whole hill takes it up: beams snap about on every stab of the riff for
six beats, then slam together on one top corner, where a small lime figure has been standing the entire
time, and his answer rolls out across the front. Then everybody loses him again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jeffer", "artist": "Boys Noize", "bpm": 125.98, "seconds": 225}
SWATCHES = {"torch": "#fff6e8", "cold": "#a9d8ff", "amber": "#ff8a00", "sleepy": "#ff4f7a", "lime": "#7dff00",
            "tent_a": "#e0007a", "tent_b": "#00a88f", "tent_c": "#7a18ff", "hill": "#0b5a1c"}
CREW = ("torch", "cold", "amber", "sleepy")
WRONG = np.array([0.35, 0.65, 1.15, 1.4, 1.62, 2.45, 2.7, 0.9])  # places to look, round the front square


def spot(q):
    """A point on the front square: up the left post, along the top, down the right post."""
    q = float(np.clip(q, 0, 3))
    if q < 1:
        return np.array([-1, 2 * q - 1, 0.95], np.float32)
    if q < 2:
        return np.array([2 * q - 3, 1, 0.95], np.float32)
    return np.array([1, 5 - 2 * q, 0.95], np.float32)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    front = at.z > 0.6
    tents = []
    for name, mid, half in (("tent_a", -0.95, 0.62), ("tent_b", 0.0, 0.52), ("tent_c", 0.98, 0.66)):
        roof = 1 - np.abs(at.x - mid) / half
        tents.append((name, roof * np.where(at.z > -0.6, 1.0, 0.0), front))
    return {"hero": Hero("stab", 260, 1900), "score": Score(), "at": at, "p": p, "front": front.astype(np.float32),
            "tents": tents, "clock": 0.0, "aim": np.array([0.7, 2.3, 1.4, 1.6]), "to": np.array([0.7, 2.3, 1.4, 1.6]),
            "shouts": [], "jerk": 9.0, "found": 0.0, "turn": 0, "drift": 0.0,
            "near": np.flatnonzero(at.z > -0.45),
            "far": [np.sqrt(np.square(p - np.array(k, np.float32)).sum(1)).astype(np.float32)
                    for k in ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))],
            "who": [np.sqrt(np.square(p - np.array([sx, 1, 1], np.float32)).sum(1)) for sx in (1, -1)]}


def over(rgb, mask, colour, bright=1.0):
    at = np.flatnonzero(mask > 0.004)
    if len(at):
        m = np.minimum(mask[at], 1).astype(np.float32)[:, None]
        rgb[at] = rgb[at] * (1 - m) + m * (colour * np.float32(bright))


def beam(p, src, aim, start, spread):
    """A cone of light from src through aim, with a hard side."""
    d = aim - src
    d = d / (np.sqrt((d * d).sum()) + 1e-6)
    v = p - src
    along, far = v @ d, np.einsum("ij,ij->i", v, v)
    off = np.sqrt(np.maximum(far - along * along, 0))
    return np.clip((start + spread * along - off) * 16, 0, 1) * (along > -0.05), np.sqrt(far)


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h, g, p, front = st["hero"], st["at"], st["p"], st["front"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shouts"].clear()
        st["found"] = 0.0
    clock = st["clock"] + beats * (1.0 if s.drive > 0.4 else 0.5)
    if ear.beat and s.drive > 0.4:
        clock += 0.6 * (round(clock) - clock)
    if s.drop:
        clock = 6.0  # they start by finding him
        st["shouts"] = [[0.0, i, 1.0] for i in range(2)]
    st["clock"] = clock
    alive, drive, thump = min(1.0, 3 * f.energy), s.drive, ear.thump
    storm = float(np.clip((s.storm - 0.4) * 3, 0, 1))
    hush = 1 - float(np.clip((9 - s.togo) / 7, 0, 1)) if s.since > 2 else 1.0  # everyone holds their breath
    u, lap = clock % 8, int(clock // 8)
    side = 1 if s.drops >= 2 and s.scene % 2 else 0  # he wanders to the other corner later on
    who = st["who"][side]
    st["jerk"] += beats

    # --- the hill and its tents -------------------------------------------------------------
    st["drift"] += beats * 0.05
    ridge = -0.35 + 0.35 * np.sin(1.7 * g.x + 1.1 * g.z + 2 * st["drift"]) + 0.5 * (1 - drive)
    hill = np.clip((ridge - g.y) * 14, 0, 1) * front
    rgb += c["hill"] * (hill * alive * hush * (0.75 + 0.25 * ear.rumble))[:, None]
    for i, (name, roof, near) in enumerate(st["tents"]):
        puff = 0.42 + 0.30 * thump * drive + 0.35 * storm
        inside = np.clip((roof * puff * 1.6 - (g.y + 1)) * 12, 0, 1)
        glow = 0.30 + 0.30 * storm + 0.40 * thump * (1.0 if (ear.beats + i) % 3 == 0 or storm > 0.5 else 0.3)
        over(rgb, inside * alive * hush, c[name], glow * (0.45 + 0.55 * drive))

    # --- shouts: a hard shell of sound rolling out from whoever is calling -----------------------
    crew = 4 if storm > 0.5 else 1 + min(2, s.opened // 32) if drive > 0.4 else 1
    if s.drops and drive > 0.4:
        crew = max(crew, 3)
    if ear.beat and drive > 0.4 and int(round(clock)) % 4 == 0 and storm < 0.5:
        st["shouts"].append([0.0, (lap + int(u > 3)) % min(2, crew), 0.6])
    if ear.beat and storm > 0.5 and int(round(clock)) % 8 in (0, 2, 4):
        st["shouts"].append([0.0, int(round(clock)) // 2 % 2, 0.8])

    # --- where the torches point ---------------------------------------------------------------
    locked = storm > 0.5 and u >= 6
    home = 2.0 - side
    if (h.note or ear.snap) and st["jerk"] > 0.45 and not locked:
        st["jerk"], st["turn"] = 0.0, st["turn"] + 1
        pick = rng.permutation(len(WRONG))[:4]
        guess = WRONG[pick]
        away = np.abs(guess - home) > 0.3
        for i in range(4):
            if storm > 0.5 or i == st["turn"] % crew:
                st["to"][i] = guess[i] if away[i] else 1.5
    if locked:
        if st["found"] < 0.05:
            st["shouts"].append([0.0, 2, 1.0])
        st["to"][:] = home
        st["found"] = 1.0
    else:
        st["found"] *= np.exp(-beats / 0.25)
    st["aim"] += (st["to"] - st["aim"]) * (1 - np.exp(-beats / (0.10 if drive > 0.4 else 0.9)))
    found = st["found"] * storm

    for one in st["shouts"]:
        one[0] += beats
    st["shouts"] = [one for one in st["shouts"] if one[0] < 2.2][-4:]
    for age, k, loud in st["shouts"]:
        gap = st["far"][k + side if k == 2 else k]
        r = 1.5 * age
        ring = np.clip((r - gap) * 12, 0, 1) * np.clip((gap - r + 0.45) * 12, 0, 1)
        tone = c["lime"] if k == 2 else c[CREW[k]]
        over(rgb, ring * (0.35 + 0.65 * front) * alive * hush * loud * max(0.0, 1 - age / 2.2), tone, 0.75)

    # --- the torches ------------------------------------------------------------------------------
    walk = np.clip(u / 4, 0, 1) if drive > 0.4 else np.clip(u / 6, 0, 1)
    way = 1 if lap % 2 == 0 else -1
    wide = (0.13 + 0.05 * h.level + 0.03 * thump) * (0.35 + 0.65 * hush)
    near = st["near"]  # the torches only show towards the crowd
    lit, part, shine = np.zeros(len(near), np.float32), rgb[near], (0.25 + 0.75 * front[near]) * alive * hush
    q = p[near]
    for i in range(crew):
        if storm > 0.5:
            src = np.array([(-1, 1, 1, -1)[i], -1, (1, 1, -1, -1)[i]], np.float32)
            on = 1.0
        else:  # still walking: bob along the floor edge, one from each side
            x = way * (1 - 2 * (i % 2)) * (-0.95 + 1.9 * walk) * (1.0 if i < 2 else 0.35)
            src = np.array([x, -0.92 + 0.10 * abs(np.sin(np.pi * clock)), 0.97], np.float32)
            on = 0.45 + 0.55 * (walk >= 1 or i != lap % crew)
        ray, head = beam(q, src, spot(st["aim"][i]), 0.09, wide)
        ray *= shine * on
        both = np.minimum(ray, lit)
        lit = np.maximum(lit, ray)
        over(part, ray, c[CREW[i]], 0.72 + 0.28 * max(h.level, thump))
        over(part, both * 0.7, c["torch"], 1.0)
        over(part, np.clip((0.24 + 0.14 * thump * drive - head) * 14, 0, 1) * alive * hush, c[CREW[i]], 1.0)

    rgb[near] = part

    # --- and there he is ----------------------------------------------------------------------------
    rgb *= s.light
    if s.since < 1.2 and s.drops:  # the shout goes up the hill
        rgb *= np.clip((2.6 * s.since - 1 - g.y) * 8 + 1, 0.12, 1)[:, None]
    size = 0.30 + 0.05 * np.sin(np.pi * clock) + found * (0.35 + 0.25 * thump)
    dark = np.clip((size + 0.16 - who) * 14, 0, 1) * (0.6 + 0.4 * found)
    rgb *= (1 - dark)[:, None]
    over(rgb, np.clip((size - who) * 14, 0, 1) * alive * s.hero_light, c["lime"], 0.55 + 0.45 * max(found, thump * drive))
    if found > 0.02:  # he waves both arms
        arm = 0.75 + 0.55 * abs(np.sin(np.pi * clock))
        limbs = (np.abs(g.y - 1) < 0.12) & (g.z > 0.8) | (np.abs(g.x - 1 + 2 * side) < 0.12) & (g.z > 0.8)
        over(rgb, limbs * (who < arm) * found, c["lime"], 1.0)
