"""Silver going bad. A heart-shaped locket hangs in the frame and swings, mirror bright. Every
sung note lets a stain creep in from its rim: straw, bruise purple, soot. A thumb rubs a clean
streak that soon dulls again. The beat is a heart outline growing out through the frame, and two
raps, always two, knock the top front corners so flakes run down the posts. For a drop the soot
closes in, then a hot salt bath rises, the black boils off, and the halves of the lid swing open
on nothing at all.
"""
from types import SimpleNamespace

import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Tainted Love - Remastered 2008", "artist": "Soft Cell", "bpm": 145.25, "seconds": 153}
SWATCHES = {"silver": "#cfe0ff", "straw": "#ffc02e", "bruise": "#8a1fd0", "soot": "#1c0630", "salt": "#ff5a2a"}
KNOBS = {"stain": Knob(1.0, 0, 2), "shine": Knob(1.0, 0.3, 1.5)}
LEFT, RIGHT = 3, 7  # the two top front corners


def setup(cube):
    g = Place(cube)
    # The locket is the front three quarters of the frame. The back stays dark.
    here = np.flatnonzero(g.z > -0.5)
    g = SimpleNamespace(**{k: getattr(g, k)[here].astype(np.float32) for k in ("x", "y", "z", "up", "lane", "grain", "arm", "gaps")})
    # How far out the heart's outline is in every direction from its middle
    t = np.linspace(0, TAU, 721)
    hx = 16 * np.sin(t) ** 3
    hy = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t) + 2
    way, far = np.arctan2(hy, hx), np.hypot(hx, hy) / 15
    order = np.argsort(way)
    grid = np.linspace(-np.pi, np.pi, 1441)
    outline = np.interp(grid, way[order], far[order], period=TAU).astype(np.float32)
    # Hearts are measured by how much of the front they hold: 0 is the innermost light, 1 the outermost
    front = g.z > 0.6
    turn = ((np.arctan2(g.y[front], g.x[front]) + np.pi) * (1440 / TAU)).astype(int) % 1440
    steps = np.quantile(np.hypot(g.x, g.y)[front] / outline[turn], np.linspace(0, 1, 65))
    blot = np.sin(5.1 * g.x + 2.3 * g.y) * np.sin(4.3 * g.y - 3.1 * g.z + 1) * 0.5 + 0.5
    return {"hero": Hero("voice", 300, 950), "score": Score(), "at": g, "outline": outline, "steps": steps, "here": here, "blot": blot,
            "deep": (0.25 * (1 - g.z)).astype(np.float32), "face": np.where(g.z > 0.6, 1.0, 0.7),
            "clean": np.zeros(len(here), np.float32), "stain": 0.25, "clock": 0.0, "rings": [], "raps": [],
            "last_rap": 9.0, "thumb": 9.0, "act": 0, "bath": 9.0, "open": 0.0}


def render(f, out):
    rgb = np.zeros((len(f.state["here"]), 3), np.float32)
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear(), st["raps"].clear()
        st["clean"][:] = 0
        st.update(stain=0.25, bath=9.0, thumb=9.0, act=0)
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    st["clock"] += beats
    scene = s.scene % 4 if s.drops else 1
    if s.drop or s.scene != st["act"] and scene == 0:
        st["bath"] = 0.0
    st["act"] = s.scene
    st["bath"] += beats
    st["last_rap"] += beats
    st["thumb"] += beats / 2.5
    soon = float(np.clip(1 - s.togo / 8, 0, 1))

    # The locket swings, and everything is measured by its heart
    swing = 0.30 * np.sin(TAU * st["clock"] / 8)
    px, py = g.x, g.y - 1.0
    ca, sa = np.cos(swing), np.sin(swing)
    px, py = ca * px + sa * py, ca * py - sa * px + 1.0
    turn = ((np.arctan2(py, px) + np.pi) * (1440 / TAU)).astype(int) % 1440
    size = np.interp(np.hypot(px, py) / st["outline"][turn], st["steps"], np.linspace(0, 1, 65)).astype(np.float32)

    # --- the stain ---
    if h.note:
        st["stain"] += 0.055 * f.knob["stain"]
    st["stain"] += beats * (0.008 + 0.25 * soon)
    if st["stain"] > 1.25 and soon == 0 and st["thumb"] > 1.6:
        st["stain"] = 0.75
    if int(st["clock"] / 8) != int((st["clock"] - beats) / 8) and st["bath"] > 6:
        st["thumb"] = -0.2
    st["clean"] *= np.exp(-beats / 5)
    if st["thumb"] < 1.3:
        side = 1 if int(st["clock"] / 8) % 2 else -1
        path = (side * g.x + 1) / 2 * 0.75 + (1 - g.up) * 0.25
        st["clean"] = np.maximum(st["clean"], 1.3 * (np.abs(path - st["thumb"]) < 0.09))
    if st["bath"] < 2.2:  # the bath fills and lifts everything it touches
        st["clean"][g.up < st["bath"] / 1.6] = 1.4
        st["stain"] = min(st["stain"], 0.3)
    age = st["stain"] - 0.75 * (1 - size) - 0.35 * st["blot"] - st["clean"]
    kind = (age > 0).astype(int) + (age > 0.12) + (age > 0.40)  # clean, straw, bruise, soot
    metal = np.stack((c["silver"], c["straw"], c["bruise"], c["soot"]))

    # --- the metal, with a hard glint that slides as it swings ---
    glint = np.abs((0.7 * px + 0.5 * py - 0.25 * g.z + 0.16 * st["clock"]) % 1.7 - 0.85) < 0.17
    streak = st["clean"] > 1.15
    clean = 0.95 * (glint | streak) * (st["bath"] > 9)  # clean metal is dark until something shines in it
    body = np.where(kind == 0, clean, np.array([0.0, 0.85, 0.62 + 0.25 * ear.rumble, 0.0])[kind])
    if scene == 2:  # the lid opens: one half of the heart, then the other, and nothing between
        half = 1 if ear.beats % 2 else -1
        st["open"] += (half - st["open"]) * (1 - np.exp(-beats / 0.12))
        lid = (g.x * st["open"] > 0.35)
        body = np.where(kind == 0, 0.8, body) * lid + 0.7 * body * (g.x * st["open"] < -0.8) * (kind == 2)
    elif scene == 3:  # only bands of heart, sliding inwards
        body = np.where(kind == 0, 0.8, np.maximum(body, 0.3)) * ((size * 2 + st["clock"] / 4) % 1 < 0.36)
    if s.drops >= 2 and scene != 2:  # empty inside: the middle of every edge has gone
        body = body * (g.arm < 0.62)
    body = body * st["face"]
    rgb += metal[kind] * (body * alive * f.knob["shine"] * (1 - 0.75 * soon))[:, None]

    # --- the heartbeat ---
    if ear.beat and s.drive > 0.25:
        st["rings"] = st["rings"][-1:] + [0.0]
    grown = size + st["deep"]
    for i, r in enumerate(st["rings"]):
        st["rings"][i] = r = r + beats * 0.8
        if r < 1.5:
            ring = np.clip(2 - np.abs(grown - r) / 0.045, 0, 1) * np.clip((1.5 - r) * 3, 0, 1)
            rgb += c["bruise"] * (ring * 1.6 * s.drive * (1 - 0.8 * soon))[:, None]

    # --- the bath ---
    if st["bath"] < 20:
        heat = np.clip((20 - st["bath"]) / 8, 0, 1)
        line = st["bath"] / 1.6
        foam = np.clip(2 - np.abs(g.up - line) / 0.07, 0, 1) if line < 1.2 else 0.0
        rise = (g.up * 1.3 - st["clock"] * (0.45 + 0.4 * g.lane) + g.lane * 7) % 1
        bubble = (rise < 0.12) * (g.up < line) * st["face"]
        rgb += c["salt"] * ((1.3 * foam + bubble * (0.75 + 0.4 * ear.thump)) * heat)[:, None]
        full = np.clip((9 - st["bath"]) / 3, 0, 1)  # brim full, then draining
        rgb += c["salt"] * ((g.up < min(line, full * 1.1)) * (g.z > 0.1) * (0.55 + 0.35 * ear.thump))[:, None]
    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- two raps, always two, and the flakes they knock off ---
    if ear.snap and st["last_rap"] > 1.6:
        st["last_rap"] = 0.0
        st["raps"] = st["raps"][-2:] + [[0.0, LEFT], [-0.5, RIGHT]]
    for rap in st["raps"]:
        rap[0] += beats
        old, corner = rap
        if not 0 <= old < 3:
            continue
        near = g.gaps[:, corner]
        rgb += c["silver"] * ((near < 0.26) * 1.4 * np.exp(-old / 0.3) * s.hero_light)[:, None]
        post = (g.x * (1 if corner == RIGHT else -1) > 0.75) * (g.z > 0.6)
        fall = 0.95 - 0.35 * old - 0.22 * old * old
        flake = post * (np.abs(g.up - fall - 0.16 * (g.grain - 0.5)) < 0.09) * (g.grain > 0.35)
        rgb += c["straw"] * (flake * 1.2 * np.clip(3 - old, 0, 1) * s.hero_light)[:, None]

    # --- the voice polishes the heart's own outline ---
    edge = np.clip(2 - np.abs(size - 0.25 - 0.6 * h.pitch) / (0.025 + 0.045 * h.level), 0, 1) * (g.z > 0.6)
    tone = c["silver"] + (c["straw"] - c["silver"]) * min(1.0, st["stain"])
    rgb += tone * (edge * h.shine * (0.5 + 0.9 * h.level) * alive * s.hero_light)[:, None]
    out[st["here"]] += rgb
