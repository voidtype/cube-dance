"""The sitter who moved. An old plate camera needs him still, and he can't manage it. A crisp bone-white figure
stands in the front of the cube: head on the top rail, two feet on the floor, a hand on each post. Each time he
shifts, a smoke-lilac copy stays behind in the old pose, until he's crowded by people he has just been. He leans
with the beat, they don't. The drop is the flash powder: one magnesium burst, and he's gone. There's a black hole
where he stood, and all the pale ones turn to face it and jump. On the next drop he runs, a new pose each beat.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Own Ghost", "artist": "Feed Me", "bpm": 117, "seconds": 256}
SWATCHES = {"bone": "#fff3dc", "smoke": "#a487e0", "lilac": "#c79bff", "plate": "#3c2a78", "flash": "#f2f8ff"}
MOST = 6


def pose(rng, old=None):
    """Where the head is, how far apart the feet are, and how high each hand is."""
    p = rng.uniform(-0.62, 0.62)
    if old is not None and abs(p - old[0]) < 0.3:
        p = old[0] - 0.45 * np.sign(old[0] or 1)
    return np.array([p, rng.uniform(0.17, 0.34), rng.uniform(-0.6, 0.75), rng.uniform(-0.6, 0.75)])


def setup(cube):
    g = Place(cube)
    ends = np.abs(g.z) > 0.72  # the front and back faces. He's fainter at the back, and mirrored.
    x = np.where(g.z > 0, g.x, -g.x).astype(np.float32)
    dim = np.where(g.z > 0, 1.0, 0.4).astype(np.float32)
    parts = {"head": np.flatnonzero(ends & (g.y > 0.72)), "feet": np.flatnonzero(ends & (g.y < -0.72)),
             "left": np.flatnonzero(ends & (x < -0.72)), "right": np.flatnonzero(ends & (x > 0.72))}
    where = {k: ((g.y if k in ("left", "right") else x)[i].astype(np.float32), dim[i]) for k, i in parts.items()}
    first = pose(cube.rng)
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "parts": parts, "where": where, "n": cube.n,
            "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "deep": ((1 - g.z) / 2).astype(np.float32),
            "rng": cube.rng, "now": first.copy(), "to": first, "ghosts": [], "wait": 0.0, "gone": False, "run": False,
            "gap": 0.0, "gap_to": 0.0, "burst": 9.0, "bx": 0.0, "scene": 0, "sway": 0.0, "jump": 0.0, "crack": 0.0,
            "look": 0.0}


def figure(m, out, who, gain, lean=0.0, lift=0.0, size=1.0):
    """Draw one figure as hard-sided marks where his limbs touch the frame."""
    head, feet, left, right = who
    marks = (("head", head + lean, 0.20), ("feet", head - feet, 0.12), ("feet", head + feet, 0.12),
             ("left", left + lift - 0.5 * lean, 0.17), ("right", right + lift + 0.5 * lean, 0.17))
    for name, at, wide in marks:
        place, dim = m["where"][name]
        lit = np.clip((float(wide * size) - np.abs(place - float(at))) * 22, 0, 1) * dim * float(gain)
        idx = m["parts"][name]
        out[idx] = np.maximum(out[idx], lit)


def render(f, rgb):
    m, c, rng = f.state, f.colour, f.state["rng"]
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ghosts = m["ghosts"]  # [pose, age in beats]
    if f.discontinuity:
        ghosts.clear()
        m["gone"] = False
        m["burst"] = 9.0
    alive = min(1.0, 3 * f.energy)
    coming = float(np.clip(s.togo / 8, 0, 1))
    loud = s.drive > 0.5
    m["wait"] += beats
    m["burst"] += beats
    m["jump"] = 1.0 if ear.kick else m["jump"] * np.exp(-beats / 0.45)
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.45)
    m["sway"] += np.pi * beats / 2

    if s.drop or s.storm > 0.75 and s.drops and not m["gone"]:
        m["gone"], m["run"], m["scene"] = True, s.drops % 2 == 0, s.scene
        m["gap"] = m["gap_to"] = m["bx"] = float(m["now"][0])
        if s.drop:
            m["burst"] = 0.0
        while len(ghosts) < MOST:
            ghosts.append([pose(rng), 0.0])
    elif s.storm < 0.5:
        m["gone"] = False
    empty = m["gone"] and not (m["run"] or s.scene % 4 == 3)
    if m["gone"] and s.scene != m["scene"]:  # somewhere else he isn't, and another plate goes off
        m["scene"] = s.scene
        m["gap_to"] = -0.55 if m["gap_to"] > 0 else 0.55
        m["burst"], m["bx"] = 0.0, m["gap_to"]

    # --- he moves, and the old pose stays ------------------------------------
    every = 0.9 if m["gone"] else 1.9 if loud and s.opened > 32 else 3.9 if loud else 7.5
    if m["wait"] > every and (ear.beat or ear.snap or h.note) and not empty and (coming > 0.5 or m["gone"]):
        ghosts.append([m["to"].copy(), 0.0])
        del ghosts[:-MOST]
        m["to"] = pose(rng, m["to"])
        m["wait"] = 0.0
    m["now"] += (m["to"] - m["now"]) * (1 - np.exp(-beats / 0.10))

    m["look"] += ((1.0 if empty else 0.0) - m["look"]) * (1 - np.exp(-beats / 0.6))
    m["gap"] += (m["gap_to"] - m["gap"]) * (1 - np.exp(-beats / 0.5))
    for k in ("jump", "crack", "sway", "look", "gap", "burst"):
        m[k] = float(m[k])  # plain numbers keep the arrays in single precision
    pale = np.zeros(m["n"], np.float32)
    for i, g in enumerate(ghosts):
        g[1] += beats
        old = 1 / (1 + g[1] / (6 if m["gone"] else 40))
        if m["look"] > 0.02:
            side = 1 if i % 2 else -1
            near = m["gap"] + side * (0.42 + 0.30 * (i // 2))
            turned = np.array([near, 0.13, g[0][2], g[0][3]])
            who = g[0] + (turned - g[0]) * m["look"]
            odd = (i + ear.beats) % 2
            hop = m["look"] * 0.55 * m["jump"] * (1 if odd else -0.5)
            figure(m, pale, who, 0.62 + 0.38 * m["jump"] * odd, -0.10 * side * m["jump"], hop, 0.62 + 0.3 * ear.rumble)
        elif i >= len(ghosts) - (4 if loud and not m["gone"] else 5):
            figure(m, pale, g[0], (0.62 if m["gone"] else 0.46) * (0.35 + 0.65 * old), size=0.8)
    thick = len(ghosts) / MOST
    tint = c["smoke"] + (c["lilac"] - c["smoke"]) * (m["jump"] if m["gone"] else 0.0)
    rgb += tint * (pale * alive * (1.0 if m["gone"] else 0.35 + 0.65 * coming))[:, None]
    # Smoke creeps back along the side rails as the room fills up
    if not m["gone"]:
        reach = 0.06 + 0.2 * thick * coming
        rgb += c["plate"] * (0.75 * alive * np.clip((reach - np.abs(m["deep"] - 0.5) * 0.9) * 10, 0, 1)
                             * (0.6 + 0.4 * ear.thump))[:, None]
    else:
        roll = (m["deep"] * 2.5 - m["sway"] / np.pi) % 1.0
        rail = np.clip(np.minimum(m["deep"], 1 - m["deep"]) * 12 - 0.8, 0, 1)
        rgb += c["smoke"] * (0.7 * alive * rail * np.clip((0.35 + 0.2 * ear.rumble - roll) * 14, 0, 1))[:, None]
        # each snare is a pinch of powder on both front posts
        spark = np.clip((0.22 - np.abs(m["y"] - 0.75 + 1.3 * (ear.beats // 2 % 2))) * 16, 0, 1) * (np.abs(m["x"]) > 0.8) * (m["deep"] < 0.25)
        rgb += c["flash"] * (m["crack"] * spark * alive)[:, None]
    if empty:  # the hole he left: nothing may light it
        hole = np.clip((np.abs(m["x"] - m["gap"]) - 0.2) * 20, 0, 1)
        rgb *= np.where((np.abs(m["y"]) > 0.72) & (m["deep"] < 0.3) & (np.abs(m["x"]) < 0.8), hole, 1)[:, None]
    # --- flash powder: a white shell that flies out from where he stood ------
    if m["burst"] < 4:
        out = np.sqrt(np.square(m["x"] - m["bx"]) + np.square(m["y"]) + np.square(2 * m["deep"]))
        shell = np.clip(1 - np.abs(out - 0.4 - 1.1 * m["burst"]) / 0.42, 0, 1) * max(0.0, 1 - m["burst"] / 4)
        rgb += c["flash"] * (1.2 * shell * alive)[:, None]
    rgb *= s.light

    if not empty:
        me = np.zeros(m["n"], np.float32)
        lean = 0.13 * np.sin(m["sway"]) * (0.3 + 0.7 * s.drive)
        figure(m, me, m["now"], 1.0, lean, 0.10 * m["jump"] * s.drive, 1 + 0.25 * h.shine)
        rgb *= (1 - np.clip(2 * me, 0, 1))[:, None]
        rgb += c["bone"] * (me * alive * s.hero_light * (0.8 + 0.2 * h.level))[:, None]
