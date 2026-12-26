"""A sycamore seed: two joined rust-coloured dots, one wing each side, turning about a stem. It sweeps round the roof,
then twirls down past the posts, slower than it should, and the dark takes it just before the floor.
Every line of the voice lets another one go. In a breakdown the seeds gather along the roof and tremble, more and more
of them, until the drop: one gust strips the tree. Hundreds of pairs stream level along the frame and out through one
side, and the side they leave by burns. The kick fattens every seed and the snare stretches every wing. When the gust
eases the wind keeps half its strength, and the last few spin down fast through it, or are caught in an eddy at a post.
On the second gust the wind comes round and takes them out of the other pair of posts, bent upward and cold at the tips.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place, TAU

API = 1
SONG = {"title": "Lose You", "artist": "Kove", "bpm": 130, "seconds": 265}
SWATCHES = {"rust": "#e8480c", "wing": "#ffb04a", "dusk": "#16324f", "frost": "#a8e6d8"}


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    lanes = len(cube.runs)
    return {"hero": Hero("voice", 400, 1300), "score": Score(), "at": g, "seeds": [], "blow": 0.0, "clock": 0.0,
            "wait": 0.0, "side": 0, "gust": 0.0, "shift": (rng.random(lanes) * 3)[g.run].astype(np.float32),
            "pace": (0.75 + 0.5 * rng.random(lanes))[g.run].astype(np.float32),
            "around": g.around.astype(np.float32), "y": g.y.astype(np.float32),
            "x": g.x.astype(np.float32), "z": g.z.astype(np.float32),
            "edge": np.abs(g.x) + np.abs(g.z) + np.abs(g.y) > 1.8,
            "roof": ~g.post & (g.y > 0.86), "floor": ~g.post & (g.y < -0.86), "turn": 1}


def render(f, rgb):
    m, c, a = f.state, f.colour, f.audio
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        m["seeds"].clear()
        m["gust"] = 0.0
    m["clock"] += beats
    m["wait"] -= beats
    alive = min(1.0, 3 * f.energy)
    y, around, gx, gz = m["y"], m["around"], m["x"], m["z"]
    rust, wing, cold = (np.zeros(len(y), np.float32) for _ in range(3))  # coloured once, at the end
    storm = s.storm > 0.4
    if s.drop:
        m["side"] = s.drops % 2
        m["seeds"].clear()
        m["gust"] = 1.0
    scene = (s.scene + s.drops - 1) % 3 if storm else -1

    # --- the gust: pairs of dots running along the frame, all out through one side
    if storm:
        blowing = 1.0 if scene == 0 or s.since < 32 else 0.55
        blowing *= float(np.clip(s.togo / 16, 0.15, 1))  # the wind drops before the next gust
        m["gust"] += (blowing - m["gust"]) * (1 - np.exp(-beats / 1.2))
    else:
        m["gust"] *= np.exp(-beats / 1.0)
    gust = m["gust"]
    left = float(np.clip(1.6 - 1.6 * gust, 0, 1))  # how much of the falling is seen through the wind
    tips = wing if s.drops % 2 else cold
    m["blow"] += beats * (0.42 + 0.25 * s.ear.rumble)
    if gust > 0.02:
        along, over = (gx, gz) if m["side"] else (gz, -gx)
        sway = 0.10 * np.sin(3 * over + 2.2 * y + 0.8 * m["clock"])
        lift = 0.35 * y if s.drops % 2 == 0 else -0.15 * y
        # two seeds on each strip's length, each a rust dot and a paler one joined to it
        p = (m["blow"] * m["pace"] + m["shift"] - 0.5 * (along + lift) + sway) % 1.0
        fat = 0.065 + 0.035 * s.ear.thump
        nut = np.abs(p - 0.10) < fat
        blade = (p > 0.10 + fat) & (p < 0.31 + 0.14 * s.ear.crack)
        flat = np.abs(along) < 0.86
        # the near side is stripped bare first: only what's still flying is lit
        front = 1.0 if s.since > 2.5 else np.clip((s.since * 1.6 - 1.2 - along) * 6, 0, 1)
        some = np.where(flat, 1.0, np.where(along > 0, 0.8, 0.4)).astype(np.float32)
        power = gust * some * front * alive * (0.65 + 0.35 * s.ear.thump)
        rust += nut * power * 1.3
        tips += blade * power * (0.7 + 0.4 * s.ear.crack)
        # the side they leave by
        away = np.clip((along - 0.88) * 12, 0, 1) * m["edge"]
        slot = np.square(np.sin(np.pi * (3 * y + 3 * over) + 0.9 * m["clock"])) > 0.35
        burn = 1.6 * np.exp(-s.since / 2.0) + 0.75 * s.ear.thump
        rust += away * slot * burn * gust * alive
        if s.since < 1.6:  # the front itself, a hard edge crossing once
            wing += (np.abs(along - (s.since * 1.6 - 1.1)) < 0.10) * 1.2 * alive

    # --- the eddy: a whole post's worth, winding round one corner after another
    if scene == 2 and gust < 0.9:
        q = int(m["clock"] // 8) % 2
        here = (g.quarter == q) | (g.quarter == q + 2)  # one front post and the one behind it, then the others
        coil = (3 * y * 0.5 + 0.75 * m["clock"] + 0.5 * (g.run % 2)) % 1.0
        rust += here * (coil < 0.30) * (0.55 + 0.6 * s.ear.thump) * alive * left
        wing += here * (coil > 0.30) * (coil < 0.44) * (0.4 + 0.9 * h.level) * alive * left

    # --- the tree: seeds gathering on the roof before a drop
    if not storm and s.calm > 2 or s.togo < 16:
        full = np.clip(s.calm / 40, 0, 1) * 0.5 + 0.5 * np.clip(1 - s.togo / 16, 0, 1)
        slot = (around * 40 + 0.12 * np.sin(2.6 * m["clock"] + 40 * around)) % 1.0
        which = (np.floor(around * 40) * 0.618) % 1.0
        shown = m["roof"] & (which < full) & (slot < 0.55)
        hush = float(np.clip(s.togo / 6, 0.3, 1))  # the tree holds its breath
        glow = (0.35 + 0.5 * h.level + 0.5 * s.ear.thump) * alive * hush
        rust += shown * (slot < 0.3) * glow
        wing += shown * (slot >= 0.3) * glow

    # --- cold ground where a seed might land, and never does
    if not storm:
        ground = m["floor"] * (0.45 + 0.5 * s.ear.rumble) * alive * (np.abs(around * 8 % 1 - 0.5) < 0.32)
        rgb += np.multiply.outer(ground, c["dusk"])
    rgb *= s.light
    rust *= s.light
    wing *= s.light
    cold *= s.light

    # --- the falling ones
    fast = storm and scene != 0
    many = 6 if fast else 3
    if (h.note or not m["seeds"] and f.energy > 0.08) and m["wait"] <= 0 and len(m["seeds"]) < many and left > 0.4:
        m["turn"] = -m["turn"]
        m["seeds"].append([0.0, float(f.cube.rng.random()), m["turn"]])
        m["wait"] = 1.0 if fast else 3.0
    length = 7.0 if fast else 14.0
    for one in m["seeds"]:
        one[0] += beats / length
        one[1] += one[2] * beats * (0.34 if fast else 0.17)
    m["seeds"] = [one for one in m["seeds"] if one[0] < 1]
    for k, (age, angle, turn) in enumerate(m["seeds"]):
        fall = max(0.0, (age - 0.16) / 0.84)
        high = 0.97 - 1.72 * fall
        dark = np.clip((0.97 - age) / 0.10, 0, 1)
        power = dark * min(1.0, 14 * age) * (0.75 + 0.6 * h.level) * alive * s.hero_light * left
        if power < 0.02:
            continue
        # where the two wings point: a level bar on a stem, seen where it passes the frame
        behind = ((angle - around) * turn) % 0.5
        behind = np.where(behind > 0.47, 0.0, behind)
        sweep = np.square(np.clip(1.05 - behind / 0.25, 0, 1))
        rise = high + behind * 0.55
        tall = 0.17 if fall > 0 else 0.13
        at = np.abs(y - rise) < tall
        nut = at & (behind < 0.045)
        rust += at * sweep * power
        wing += nut * 1.1 * power
    rgb += np.stack((rust, wing, cold), 1) @ np.stack((c["rust"], c["wing"], c["frost"])).astype(np.float32)
