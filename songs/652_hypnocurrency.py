"""A hypnotist's pendulum. One gold disc swings wall to wall across the front of the cube: down one post, along
the floor, up the other, leaving an amber smear, and every phrase it swings slower. Kicks push rings out of the
disc, the lead turns its eye white. The drop stops it dead in mid-air on a front post, and now it's the frame
that swings: nested violet squares rock round the still gold disc and pour out of it. The second drop winds
the squares into a spiral, and the disc snaps to the other post at every change of scene.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hypnocurrency", "artist": "Rezz & deadmau5", "bpm": 100, "seconds": 292}
SWATCHES = {"gold": "#ffae18", "amber": "#a83c00", "eye": "#fff4da", "violet": "#7a14ff", "orchid": "#e02cff", "ink": "#2a08b8"}
TAU = 2 * np.pi
H = 1.3


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("lead", 280, 900), "score": Score(), "at": g,
            "x": (g.x * H).astype(np.float32), "y": (g.y * H).astype(np.float32),
            "deep": ((1 - g.z) / 2).astype(np.float32),  # 0 on the crowd's face, 1 at the back
            "smear": np.zeros(cube.n, np.float32), "swing": 0.0, "roll": 0.0, "flow": 0.0, "still": False,
            "side": 1.0, "scene": 0, "rings": [], "slam": 0.0, "push": 0.0, "eye": 0.0, "gasp": 0.0}


def hang(theta):
    """Where a line hung from the middle of the top rail meets the frame."""
    if abs(np.tan(theta)) <= 0.5 and abs(theta) < 1:
        return 2 * H * np.tan(theta), -H
    return H * np.sign(theta), H - H / np.tan(abs(theta))


def render(f, rgb):
    m, c = f.state, f.colour
    h, x, y, deep = m["hero"], m["x"], m["y"], m["deep"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["rings"].clear()
        m["smear"][:] = 0
        m["still"] = False
    if s.drop or s.storm > 0.75 and s.drops:
        if not m["still"]:
            m["side"] = 1.0 if np.sin(m["swing"]) >= 0 else -1.0
            m["scene"] = s.scene
        m["still"] = True
    elif s.storm < 0.58:
        m["still"] = False
    if s.drop:
        m["slam"] = 1.0
        m["rings"].clear()
    m["slam"] *= float(np.exp(-beats / 3))
    m["push"] = 1.0 if ear.kick else float(m["push"] * np.exp(-beats / 0.45))
    m["eye"] = 1.0 if h.note else float(max(m["eye"] * np.exp(-beats / 0.5), 0.6 * h.shine))
    alive = min(1.0, 3 * f.energy)
    coming = float(np.clip(s.togo / 8, 0.0, 1.0))  # it holds its breath before a drop

    if m["still"]:
        if s.scene != m["scene"]:
            m["side"], m["scene"] = -m["side"], s.scene
        bx, by = map(float, hang(m["side"] * 0.92))
    else:
        slower = 4 + 2 * min(3, s.opened // 32 % 4)  # beats for there and back
        m["swing"] += TAU * beats / slower
        bx, by = map(float, hang(1.38 * np.sin(m["swing"])))

    # --- the frame swings round a disc that doesn't --------------------------
    out = np.hypot(x - bx, y - by)
    if m["still"]:
        m["roll"] += TAU * beats / 8
        m["flow"] += beats * (0.22 + 0.5 * m["push"])
        tip = 0.95 * np.sin(m["roll"])
        co, si = float(np.cos(tip)), float(np.sin(tip))
        dx, dy = x - bx, y - by
        a, b = co * dx + si * dy, co * dy - si * dx
        square = np.maximum(np.abs(a), np.abs(b)) + 0.9 * deep
        if s.drops % 2 == 0:  # the second time the squares have wound up into a spiral
            turn = np.arctan2(b, a) / TAU
            ring = square / 1.5 + 2 * turn - m["flow"]
        else:
            ring = square / (0.95 if s.scene % 2 == 0 else 1.25) - m["flow"]
        part = ring % 1.0
        wide = 0.42 + 0.12 * ear.rumble + 0.18 * m["slam"]
        lit = np.clip((wide - part) * 14, 0, 1) * np.clip(part * 14, 0, 1)
        lit *= np.clip((out - 0.72) * 10, 0, 1) * (1 - 0.35 * deep)
        odd = (np.floor(ring) % 2).astype(np.float32)
        tint = c["violet"] + odd[:, None] * (c["orchid"] - c["violet"])
        lead_edge = np.clip(1 - np.abs(part - wide + 0.06) / 0.07, 0, 1) * ear.crack * lit
        rgb += tint * (lit * alive * (0.62 + 0.38 * m["push"]))[:, None]
        rgb += c["eye"] * (0.7 * lead_edge)[:, None]
    # --- the swing: a smear behind, and rings pushed out by the kick ---------
    r = 0.52 + 0.14 * m["push"] + 0.12 * ear.rumble
    near = out + 1.1 * deep
    disc = np.clip((r - near) * 16, 0, 1)
    if not m["still"]:
        other = np.hypot(x + bx, y - by) + 1.1 * (1 - deep)  # its reflection in the back wall, the other way
        back = np.clip((r - other) * 16, 0, 1)
        m["smear"] *= float(np.exp(-beats / 0.55))
        np.maximum(m["smear"], np.maximum(disc, 0.8 * back), out=m["smear"])
        rgb += c["amber"] * (1.3 * alive * np.clip(m["smear"] - 0.28, 0, 1) * (0.35 + 0.65 * coming))[:, None]
        rgb += c["gold"] * (0.55 * alive * back * coming)[:, None]
    else:
        m["smear"] *= float(np.exp(-beats / 0.5))
    if ear.kick and not m["still"] and s.drive > 0.3:
        m["rings"].append([0.4, bx, by])
        del m["rings"][:-3]
    for ring in m["rings"]:
        ring[0] += 1.5 * beats
        gap = np.abs(np.hypot(x - ring[1], y - ring[2]) + 0.9 * deep - ring[0])
        line = np.clip((0.16 - gap) * 14, 0, 1) * max(0.0, 1 - ring[0] / 3.6)
        rgb += (0.6 * c["gold"] + 0.4 * c["violet"]) * (0.95 * coming * alive * line)[:, None]
    m["rings"] = [q for q in m["rings"] if q[0] < 3.6]
    # where the line is pinned
    pin = np.clip((0.13 - np.hypot(x, y - H) - 0.8 * deep) * 20, 0, 1)
    rgb += c["eye"] * (0.8 * alive * pin)[:, None]
    rgb *= s.light

    # --- the disc itself, always on top: gold, a dark ring, an eye -----------
    keep = 1 - np.clip((r + 0.08 - near) * 16, 0, 1)
    rgb *= keep[:, None]
    dark = np.clip(1 - np.abs(near - 0.3) / 0.05, 0, 1)
    glow = disc * (1 - 0.85 * dark) * alive * s.hero_light
    eye = np.clip((0.26 - near) * 16, 0, 1) * (0.25 + 0.75 * m["eye"])
    rgb += (c["gold"] + eye[:, None] * (c["eye"] - c["gold"])) * glow[:, None]
