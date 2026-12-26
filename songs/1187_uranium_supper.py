"""Uranium glass laid for a dinner nobody came to. The table is pitch dark until a violet blacklight swings
under it, and goblets, a decanter and a cake dome stand up on the posts in sickly green, only where the
lamp is. When it swings back, one of them has moved. Bass fills the glasses, a kick makes the whole table
jump, and each eerie note rings a dish on the top front edge. The drop switches the lamp off: the set glows
by itself, lifts off the cloth with its reflection sinking away below, and unseen hands raise a toast."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Spooky Dub", "artist": "Ivy Lab", "bpm": 160, "seconds": 241}
SWATCHES = {"glass": "#5cff1e", "deep": "#0b7a2a", "lamp": "#6a14ff", "wine": "#a01cff", "ring": "#e6ffc0"}


def _china():
    """Three pieces from foot to top: how bright the glass is, and where it can hold wine."""
    v = (np.arange(128) + 0.5) / 128
    pick = lambda *parts: np.select([v < top for top, _ in parts], [b for _, b in parts], 0.0)
    goblet = pick((.08, 1.0), (.42, .30), (.92, .55), (1, 1.5))
    decanter = pick((.05, 1.0), (.55, .55), (.78, .30), (.84, 1.0), (.90, 0), (1, 1.5))
    dome = pick((.07, 1.0), (.48, .30), (.56, 1.3), (.93, .75), (1, 1.5))
    dome = np.where((v > .56) & (v < .93) & (v * 13.5 % 1 < 0.45), 0.0, dome)
    wine = [(v > a) & (v < b) for a, b in ((.42, .92), (.05, .55), (.56, .93))]
    fill = [np.clip((v - a) / (b - a), 0, 1) for a, b in ((.42, .92), (.05, .55), (.56, .93))]
    return np.array((goblet, decanter, dome), np.float32), np.array(wine), np.array(fill, np.float32)


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    posts = [np.flatnonzero((axis == 1) & (np.sign(g.x) == sx) & (np.sign(g.z) == sz))
             for sx, sz in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    glass, wine, fill = _china()
    return {"hero": Hero("lead", 320, 950), "score": Score(), "g": g, "posts": posts,
            "glass": glass, "wine": wine, "fill": fill,
            "cloth": np.flatnonzero((axis == 0) & (g.y < 0)), "shelf": np.flatnonzero((axis == 0) & (g.y > 0)),
            "rim": np.flatnonzero((axis == 0) & (g.y > 0) & (g.z > 0)),
            "sides": np.flatnonzero((axis == 2) & (g.y > 0)),
            "what": [0, 1, 2, 0], "swing": 0.0, "side": 1, "hop": 0.0, "fly": 0.0, "clink": 0.0, "n": 0, "ph": 1.0,
            "lift": np.zeros(4), "float": 0.0, "own": 0.0, "dishes": 0b01101101, "rings": [], "level": 0.0, "busy": 0.0}


def render(f, rgb):
    m, h, g, c = f.state, f.state["hero"], f.state["g"], f.colour
    s = m["score"].follow(f, h)
    ear, step = s.ear, min(0.15, f.dt / s.span)
    if f.discontinuity:
        m["rings"].clear()
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, beats):
        m[name] = m[name] + (to - m[name]) * (1 - np.exp(-step / beats))

    # Half-time drums leave long gaps, so the beat has to be gone for a while before it counts as gone
    ease("busy", float(max(ear.drive, s.drive) > 0.45), 0.6 if max(ear.drive, s.drive) > 0.45 else 5.0)
    busy = m["busy"]
    lifted = s.drops > 0 and (busy > 0.3 or s.since < 24)  # from the drop on, nobody needs the lamp
    ease("own", float(lifted), 0.15 if lifted else 3.0)
    ease("float", float(lifted), 0.5 if lifted else 3.0)
    scene = s.scene % 4 if lifted else -1

    m["ph"] += step
    if ear.beat:
        m["n"] += 1
        m["ph"] = 0.0
        if scene == 2 and m["n"] % 2 == 0:  # pass the port: every piece goes one place on
            m["what"] = m["what"][-1:] + m["what"][:-1]
    if ear.kick and busy > 0.4:
        m["fly"] = 1.9  # thrown up, and it falls back
    m["hop"] = max(0.0, m["hop"] + m["fly"] * step)
    m["fly"] = m["fly"] - 7.0 * step if m["hop"] > 0 else 0.0
    if ear.snap and busy > 0.4 and m["clink"] < 0.35:
        m["clink"] = 1.0
        d = m["dishes"]
        m["dishes"] = (d << 1 | d >> 7) & 255
    m["clink"] *= np.exp(-step / 0.45)
    ease("level", min(1.0, 1.15 * ear.rumble), 0.10)

    # --- the lamp: a slow swing, twice as quick with the drums, then two of them crossing ---
    m["swing"] += step * TAU / (10 - 5 * busy)
    lx = 1.12 * np.sin(m["swing"])
    side = 1 if lx > 0 else -1
    if side != m["side"]:  # behind its back, on the side it has just left
        m["side"] = side
        far = 0 if side > 0 else 1
        if not lifted:
            m["what"][far] = (m["what"][far] + 1) % 3
            m["what"][far + 2] = (m["what"][far + 2] + 2) % 3
    lamp = 1 - m["own"]
    two = ear.beats > 24 and busy > 0.5

    def beam(i):
        """Hard-edged, wider the further it is from the lamp under the table."""
        wide = 0.34 + 0.20 * (g.y[i] + 1)
        on = np.abs(g.x[i] - lx) < wide
        return on | (np.abs(g.x[i] + lx) < wide) if two else on

    # --- the glasses ---
    toast = np.zeros(4)
    if scene == 1:
        toast[[0, 3] if m["n"] // 2 % 2 else [1, 2]] = 0.62
    elif scene == 3:
        toast[:] = 0.55 if m["n"] % 4 < 2 else 0.0
    elif lifted:
        toast[:] = 0.14 * np.sin(m["swing"] + np.arange(4) * TAU / 4)
    m["lift"] += (toast - m["lift"]) * (1 - np.exp(-step / 0.22))
    own, up = m["own"], m["float"]
    tall = 1.35 - 0.42 * up
    beat = np.exp(-m["ph"] / 0.4)
    glow = (0.62 + 0.33 * beat + 0.35 * m["clink"]) * (1 + 0.35 * own)
    for k, i in enumerate(m["posts"]):
        y, kind = g.y[i], m["what"][k]
        table = -1.02 + 0.74 * up
        base = table + 0.30 * m["hop"] + up * (0.16 + m["lift"][k])
        v = (y - base) / tall
        light = np.where(beam(i), 1.0, (0.60 if two else 0.20) * busy) * lamp + own
        if up > 0.3:  # what's below the table is its reflection, sinking as it rises
            under = y < table
            v = np.where(under, (2 * table - y - base) / tall, v)
            light = light * np.where(under, 0.60, 1.0)
        on = (v >= 0) & (v < 1)
        j = np.clip(v * 128, 0, 127).astype(int)
        body = m["glass"][kind][j] * on * light
        wine = m["wine"][kind][j] & (m["fill"][kind][j] < m["level"]) & on
        far = 0.6 if k > 1 else 1.0
        rim = m["glass"][kind][j] > 1.2
        rgb[i] += np.where(rim[:, None], c["glass"] + (c["ring"] - c["glass"]) * m["clink"], c["glass"]) * (body * glow * far)[:, None]
        rgb[i[wine]] = c["wine"] * (light[wine] * (0.75 + 0.35 * beat) * far)[:, None]

    # --- dishes along the top edge, reshuffled by the snare ---
    i = m["shelf"]
    slot = (g.x[i] + 1) * 4
    k = np.clip(slot, 0, 7).astype(int)
    dish = ((m["dishes"] >> k) & 1).astype(bool) & (np.abs(slot - k - 0.5) < 0.36)
    light = np.where(beam(i), 0.8, 0.35 * two) * lamp + own * 0.85
    rgb[i] += (c["deep"] + (c["glass"] - c["deep"]) * (0.25 + 0.75 * m["clink"])) * (dish * light * glow * (0.35 + 0.65 * busy))[:, None]
    if own > 0.05:  # lit by itself, the set turns out to run all the way back
        i = m["sides"]
        slot = (g.z[i] + 1) * 4 - m["swing"] * 0.8
        rgb[i] += c["glass"] * ((np.abs(slot % 1 - 0.5) < 0.30) * own * (0.40 + 0.35 * beat))[:, None]
    # The clink itself runs along the side rails and is gone
    if m["clink"] > 0.12 and busy > 0.4:
        i = m["sides"]
        rgb[i] += c["glass"] * ((np.abs(g.z[i]) > 1.02 - 0.75 * m["clink"]) * m["clink"] * 0.8)[:, None]

    # --- the lamp itself under the cloth, and wine-dark cloth once it's off ---
    i = m["cloth"]
    if lamp > 0.05:
        for x in (lx, -lx) if two else (lx,):
            off = np.abs(g.x[i] - x)
            rgb[i] += c["lamp"] * ((off < 0.36) * lamp * (0.65 + 0.35 * beat))[:, None]
            rgb[i[off < 0.10]] = c["ring"] * (0.8 * lamp)
    if own > 0.05:
        fold = np.abs((g.x[i] * 3 + m["swing"] * 0.6) % 1 - 0.5) < 0.12 + 0.22 * m["level"]
        rgb[i] += c["lamp"] * (fold * own * (0.65 + 0.45 * beat))[:, None]
    rgb *= alive * s.light

    # --- the eerie notes: a dish that rings, where the pitch puts it ---
    if h.note:
        m["rings"] = m["rings"][-2:] + [[0.0, float(np.clip(h.pitch * 1.7 - 0.85, -0.8, 0.8))]]
    i = m["rim"]
    for one in m["rings"]:
        held = one is m["rings"][-1] and h.on
        one[0] += step * (0.25 if held else 1.0)
        off, fade = np.abs(g.x[i] - one[1]), np.exp(-one[0] / 0.9)
        if fade < 0.06:
            continue
        shine = fade * alive * s.hero_light
        rgb[i[off < 0.22]] = 0.0
        rgb[i[off < 0.16]] = c["ring"] * shine
        rgb[i[np.abs(off - 0.22 - 0.5 * one[0]) < 0.035]] = c["ring"] * (0.8 * shine)
