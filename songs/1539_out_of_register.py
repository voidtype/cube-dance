"""A colour print out of register. One hard-edged drawing is printed three times, in process cyan, magenta
and yellow, by real ink rules: two plates overprint to red, green or blue, and all three make black. While the
press is lined up the cube is black with a thin paper-white outline and a sliver of colour at each side.
Every bass stab knocks one plate sideways and it swings back, the kick feeds the paper on, the snare
stamps the outline white. Before the drop the plates are squeezed into perfect black. The drop shoves them
apart in three directions into big blocks of ink, and every eight beats they slam together, fighting to be
the black one, and get thrown off again. The drawing changes every eight bars: blocks, crossed screens at
the printer's own angles, and a registration target opening from the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shift", "artist": "Noisia & IMANU", "bpm": 172.0, "seconds": 259}
SWATCHES = {"cyan": "#00d8ff", "magenta": "#ff0a8c", "yellow": "#ffd800", "paper": "#fff4e2"}

# Which way each plate is shoved, across and up. Every plate moves on both the rails and the posts.
WAYS = np.array([[-1.0, 0.45], [0.55, 1.0], [0.75, -1.0]], np.float32)
ANGLES = np.radians([22.0, 68.0, -45.0])  # the screens


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    upright = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1) == 1
    deep = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1) == 2
    # how far along its own edge each light is, and how much of each shove it feels
    along = np.where(upright, y, np.where(deep, z, x)).astype(np.float32)
    feel = np.stack((~upright, upright), 1).astype(np.float32)
    face = np.where(at.z > 0.8, 1.0, np.where(at.z < -0.8, 0.5, 0.72)).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "along": along, "feel": feel, "face": face, "off": np.zeros((3, 2), np.float32),
            "vel": np.zeros((3, 2), np.float32), "turn": 0, "feed": 0.0, "goal": 0.0, "wide": 0.05, "stamp": 0.0}


def drawing(st, kind, off, k, feed, apart, bold):
    """Metres from the sides of the drawing as plate k prints it, negative inside the ink."""
    if kind == 0:    # blocks sitting along every edge
        s, cell, duty = st["along"] - st["feel"] @ off + feed, 2.6, 0.20
    elif kind == 1:  # bars. Each plate has its own screen angle, and they only agree in register
        a = np.radians(35.0) + (ANGLES[k] - np.radians(35.0)) * apart
        s = ((st["x"] - off[0]) * np.float32(np.cos(a)) + (st["y"] - off[1]) * np.float32(np.sin(a))
             + 0.5 * st["z"] + feed)
        cell, duty = 2.2, 0.24
    else:            # the registration target, opening from the middle of the front
        s = np.hypot(st["x"] - off[0], st["y"] - off[1]) + 0.45 * (1.3 - st["z"]) - feed
        cell, duty = 1.9, 0.27
    s, duty = s / np.float32(cell), duty * bold
    return (np.abs(s - np.round(s)) - np.float32(duty / 2)) * np.float32(cell)


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, min(0.12, f.dt / s.span)
    off, vel = st["off"], st["vel"]
    if f.discontinuity:
        off[:] = 0
        vel[:] = 0
        st["feed"] = st["goal"] = 0.0

    # The press: how far apart the plates rest, and what knocks them
    squeeze = np.clip(s.togo / 8, 0, 1) if s.togo < 8 else 1.0
    warm = 0.35 + 0.65 * min(1.0, s.opened / 96)  # the press runs up to speed
    clash = s.storm > 0.6 and s.since % 8 >= 7.0 and s.since < 900
    wide = (0.05 + 0.15 * s.drive * warm + 0.12 * s.storm) * squeeze ** 1.5
    if s.since < 7:
        wide = 0.42
    if clash:
        wide = 0.0
    st["wide"] += (wide - st["wide"]) * (1 - np.exp(-step * 9))
    if h.note:
        k = st["turn"] % 3
        st["turn"] += 1
        vel[k] += WAYS[k] * (0.6 + 1.1 * s.drive) * (0.7 + 0.6 * h.pitch) * squeeze * warm
    if s.drop:
        vel += WAYS * 3.0
    pull = 4.6 if not clash else 9.0
    vel += ((WAYS * st["wide"] - off) * pull * pull - vel * 2 * (0.24 if not clash else 0.8) * pull) * step
    off += vel * step
    np.clip(off, -0.55, 0.55, out=off)

    # The kick feeds the paper on by a third of a block
    if ear.kick and s.drive > 0.3:
        st["goal"] += 0.29
    st["goal"] += 0.05 * step
    st["feed"] += (st["goal"] - st["feed"]) * (1 - np.exp(-step * 10))

    act = s.scene if s.since < 900 else ear.beats // 32
    kind = int(act) % 3
    apart = float(np.clip(np.abs(off).max() / 0.3, 0, 1))
    bold = 1.0 + 0.45 * s.storm * squeeze  # the drop is printed in bigger blocks
    ink = []
    for k in range(3):
        d = drawing(st, kind, off[k], k, np.float32(st["feed"]), apart, bold)
        ink.append(np.clip(0.5 - d * 40, 0, 1))
    c, m, y = ink
    bare = (1 - c) * (1 - m) * (1 - y)
    glow = st["face"] * np.float32((0.55 + 0.25 * s.drive + 0.2 * h.level) * squeeze ** 0.5)
    out = np.stack((1 - c - bare, 0.86 * (1 - m - bare), 1 - y - bare), 1)
    np.clip(out, 0, 1, out=out)
    rgb += out * glow[:, None]
    rgb *= s.light

    # The outline, where the drawing should have been
    st["stamp"] = 1.0 if (ear.snap and s.drive > 0.3) or s.drop else st["stamp"] * np.exp(-step / 0.35)
    d = np.abs(drawing(st, kind, np.zeros(2, np.float32), 0, np.float32(st["feed"]), 0.0, bold))
    line = np.clip(1.6 - d / (0.022 + 0.03 * st["stamp"]), 0, 1) * st["face"]
    line *= (0.38 + 0.62 * st["stamp"]) * s.hero_light * min(1.0, f.energy * 4)
    np.maximum(rgb, line[:, None] * f.colour["paper"], out=rgb)
