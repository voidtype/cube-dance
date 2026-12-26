"""A staircase that climbs all four sides of the cube and arrives back at its own bottom step. The stairs are
hard ash-violet treads that move up one step on every kick and never get any higher. One small candle-white
penitent goes round the front on his knees: half a step, sink, half a step, with the stone paling near his candle.
At the drop the stairs turn over: the same treads, thick and dark red, fall down every side and he is dragged
backwards with them. Later flights grow longer, then a second staircase crosses the first the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Repentance", "artist": "Mefjus InsideInfo", "bpm": 172, "seconds": 346}
SWATCHES = {"ash": "#8a62d8", "dusk": "#33206e", "candle": "#fff1d2", "blood": "#ff0a12", "clot": "#a00018", "ember": "#ff6a30"}
STEPS = 16  # treads in one lap of the cube, four on a side


def setup(cube):
    g = Place(cube)
    ax, az = np.abs(g.x), np.abs(g.z)
    front, side = g.z >= ax, ax > az
    u = np.where(front, (g.x + 1) / 2, np.where(side & (g.x > 0), 1 + (1 - g.z) / 2,
                 np.where(side, 3 + (g.z + 1) / 2, 2 + (1 - g.x) / 2)))
    step = np.minimum(np.floor(u * STEPS / 4), STEPS - 1).astype(np.float32)
    # His way round the front: along the floor, up the right, back along the top, down the left
    px, py = g.x * 1.3, g.y * 1.3
    return {"hero": Hero("stab", 280, 1400), "score": Score(), "step": step, "y": g.up.astype(np.float32),
            "px": px.astype(np.float32), "py": py.astype(np.float32), "deep": ((1 - g.z) / 2).astype(np.float32),
            "shift": 0.0, "goal": 0.0, "man": 0.0, "man_goal": 0.0, "worn": np.zeros(cube.n, np.float32),
            "kneel": 0.0, "down": False, "slam": 0.0, "flare": 0.0, "crack": 0.0, "beat": 0}


def spot(way):
    """A point on the front face's outline, 0-16 steps round."""
    leg, part = divmod(way / 4 % 4, 1.0)
    v = 2.6 * part - 1.3
    return ((v, -1.15), (1.15, v), (-v, 1.15), (-1.15, -v))[int(leg)]


def treads(step, y, runs, shift, thick):
    """Brightness of the treads, and which part is the front edge of each. The top joins the bottom."""
    high = (step * runs / STEPS + shift / 4) % 1.0
    off = (y - high + 0.5) % 1.0 - 0.5
    return np.clip((thick - np.abs(off)) * 22, 0, 1), np.clip(1 - np.abs(np.abs(off) - thick + 0.03) / 0.035, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["worn"][:] = 0
        m["down"] = False
    if s.drop or s.storm > 0.75 and s.drops:
        m["down"] = True
    elif s.storm < 0.5:
        m["down"] = False
    down = m["down"]
    if s.drop:
        m["slam"] = 1.0
    m["slam"] *= np.exp(-beats / 3)
    m["flare"] = 1.0 if h.note else m["flare"] * np.exp(-beats / 0.8)
    m["crack"] = 1.0 if ear.snap else m["crack"] * np.exp(-beats / 0.5)
    way = -1.0 if down else 1.0
    busy = s.drive > 0.45
    if busy and ear.kick:
        m["goal"] += way
    elif not busy:
        m["goal"] += way * beats / 8  # nobody's walking, the stairs only drift
    m["shift"] += (m["goal"] - m["shift"]) * (1 - np.exp(-beats / 0.16))
    if ear.beat:
        m["beat"] += 1
        # half a step on two beats, then two on his knees. The fall gives him no rest.
        if down or m["beat"] % 4 < 2:
            m["man_goal"] += way * (1.0 if down else 0.5)
            m["kneel"] = 1.0
    m["kneel"] *= np.exp(-beats / 0.9)
    m["man"] += (m["man_goal"] - m["man"]) * (1 - np.exp(-beats / 0.2))

    for k in ("slam", "flare", "crack", "goal", "shift", "man", "kneel"):
        m[k] = float(m[k])  # plain numbers keep the arrays in single precision
    alive = float(min(1.0, 3 * f.energy))
    coming = float(np.clip(s.togo / 8, 0, 1))
    y, step, deep = m["y"], m["step"], m["deep"]
    act = min(2, s.opened // 32)
    far = 1 - 0.45 * deep
    scene = s.scene % 4
    if down:
        runs = 4 if scene in (0, 3) else 2
        thick = 0.14 + 0.08 * ear.rumble + 0.07 * m["slam"]
        lit, nose = treads(step, 1 - y, runs, -m["shift"], thick)
        rgb += (c["blood"] * (0.68 + 0.32 * ear.thump)) * (lit * far * alive)[:, None]
        rgb += c["ember"] * (0.9 * m["crack"] * nose * far * alive)[:, None]
        if scene >= 2 or s.drops >= 3:  # another flight, crossing the first
            other, edge = treads(STEPS - 1 - step, 1 - y, runs, -m["shift"], 0.09 + 0.05 * m["crack"])
            rgb += c["ash"] * ((0.35 + 0.55 * m["crack"]) * other * (1 - lit) * alive)[:, None]
    else:
        thick = (0.085 + 0.025 * act + 0.05 * ear.rumble * s.drive) * (0.45 + 0.55 * coming)
        lit, nose = treads(step, y, 4, m["shift"], thick)
        rgb += (c["dusk"] + (c["ash"] - c["dusk"]) * (0.45 + 0.55 * ear.thump)) * (lit * far * alive * 0.8)[:, None]
        rgb += c["ash"] * (0.7 * m["crack"] * nose * far * alive * s.drive)[:, None]

    # --- the penitent, his candle, and the stone he has worn ------------------
    bx, by = spot(m["man"])
    gap = np.hypot(m["px"] - bx, m["py"] - by) + 1.4 * np.maximum(deep - 0.14, 0)
    halo = np.clip(1 - gap / (0.85 + 0.45 * m["flare"]), 0, 1)
    size = 0.28 + 0.06 * m["kneel"] + 0.05 * m["flare"]
    man = np.clip((size - gap) * 18, 0, 1)
    m["worn"] *= float(np.exp(-beats / (3 if down else 10)))
    np.maximum(m["worn"], man, out=m["worn"])
    trail = c["clot"] if down else c["ash"]
    rgb += trail * (0.5 * m["worn"] * alive)[:, None]
    rgb += c["candle"] * (halo * (0.12 + 0.6 * lit) * (0.5 + 0.5 * m["flare"]) * alive)[:, None]
    rgb *= s.light
    rgb *= (1 - np.clip((size + 0.1 - gap) * 18, 0, 1))[:, None]  # a dark line round him
    rgb += c["candle"] * (man * alive * s.hero_light * (0.8 + 0.2 * m["flare"]))[:, None]
