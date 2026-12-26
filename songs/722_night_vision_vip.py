"""A thermal camera in a midnight market. Cold rails are nearly black with an indigo scan line going down them.
Warm bodies walk past the front as orange blobs, and every kick is a hand gripping a front post: palm and four
fingers, printed yellow, cooling through orange and violet. The snare slaps the rails. At the drop the
scale flips inside the camera's window: cold is ice white, heat is black, and hands land all over the roof.
The lead is a fingertip that draws a hot line round the front square, one touch a note.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Night Vision - VIP Mix", "artist": "Technimatic", "bpm": 175, "seconds": 306}
SWATCHES = {"cold": "#05010f", "indigo": "#1c12a0", "violet": "#9a0f9e", "orange": "#ff4708", "yellow": "#ffc91a",
            "white": "#fff3b8", "ice": "#d6ecff", "steel": "#4f8fd0", "ink": "#0a1638"}
# Pairs of neighbouring corners. Bits: 4 is right, 2 is up, 1 is the crowd's side.
LEFT, RIGHT, TOP, FLOOR = (1, 3), (5, 7), (3, 7), (1, 5)
BACK_LEFT, BACK_RIGHT, BACK_TOP = (0, 2), (4, 6), (2, 6)
ROOF_LEFT, ROOF_RIGHT, BASE_LEFT, BASE_RIGHT = (2, 3), (6, 7), (0, 1), (4, 5)
LOOP = (LEFT, TOP, RIGHT, FLOOR)


def ramp(stops, colours):
    at = np.linspace(0, 1, 256)
    return np.stack([np.interp(at, stops, [k[j] for k in colours]) for j in range(3)], 1).astype(np.float32)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    return {
        "hero": Hero("lead", 380, 950), "score": Score(), "at": Place(cube),
        "x": p[:, 0].copy(), "y": p[:, 1].copy(), "z": p[:, 2].copy(), "heat": np.zeros(cube.n, np.float32),
        "hot": None, "neg": None, "walk": np.array([0.05, 0.42, 0.74, 0.2, 0.6]), "goal": np.array([0.05, 0.42, 0.74, 0.2, 0.6]),
        "scan": 0.0, "flip": 0.0, "touch": 0.0, "to": 0.0, "side": 0, "slaps": 0, "window": 0.0,
        "noise": (cube.rng.random(cube.n).astype(np.float32) - 0.5) * 0.06,
    }


def smooth(now, to, dt, slow):
    return now + (to - now) * (1 - np.exp(-dt / max(slow, 1e-4)))


def grip(f, heat, edge, where, warm=1.0, size=1.0, up=1):
    """A hand round one edge: a palm, then four fingers beside it."""
    idx, along = f.cube.route(*edge)
    u = (along * 2.6 - 1.3 - where) * up / size
    palm = np.abs(u) < 0.16
    fingers = (u > 0.20) & (u < 0.62) & ((u - 0.20) % 0.11 < 0.068)
    heat[idx] = np.maximum(heat[idx], warm * (palm | fingers))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, rng = st["hero"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, span, heat = s.ear, s.span, st["heat"]
    if st["hot"] is None:
        st["hot"] = ramp([0, 0.10, 0.24, 0.42, 0.60, 0.84, 1],
                         [c["cold"] * 0.0, c["cold"], c["indigo"] * 0.75, c["violet"], c["orange"], c["yellow"], c["white"]])
        st["neg"] = ramp([0, 0.26, 0.40, 0.52, 0.62, 1],
                         [c["ice"], c["ice"] * 0.9, c["steel"] * 0.9, c["ink"], c["ink"] * 0, c["ink"] * 0])
    if f.discontinuity:
        heat[:] = 0
    alive = min(1.0, 3 * f.energy)
    busy = s.drive
    flipped = s.drops > 0 and s.drive > 0.45 and (s.storm > 0.6 or s.scene % 2 == 1)
    st["flip"] = smooth(st["flip"], float(flipped), dt, (0.05 if flipped else 0.4) * span)
    flip = st["flip"]

    # Things cool, quicker while hands keep landing
    heat *= np.exp(-dt / ((1.9 - 0.85 * busy) * span))

    # --- the hands -------------------------------------------------------------------
    if (ear.kick or ear.beat and ear.thump < 0.3) and busy > 0.4:
        st["side"] ^= 1
        n = st["side"]
        high = float(rng.choice([-0.75, -0.35, 0.05, 0.45]))
        way = 1 if high < 0.3 else -1
        big = 1.15 + 0.35 * flip
        grip(f, heat, (LEFT, RIGHT)[n], high, 1.0, big, way)
        grip(f, heat, (BACK_RIGHT, BACK_LEFT)[n], high, 0.85, big, way)
        if flip > 0.3:
            grip(f, heat, (ROOF_LEFT, ROOF_RIGHT)[n], float(rng.uniform(-0.7, 0.7)), 1.0, 1.3)
            grip(f, heat, BACK_TOP, float(rng.uniform(-0.8, 0.8)), 1.0, 1.2)
    if ear.snap and busy > 0.4:
        st["slaps"] += 1
        w = (0.35, 0.8, 0.55)[st["slaps"] % 3]
        rail = TOP if st["slaps"] % 2 else FLOOR
        grip(f, heat, rail, -w, 1.0, 1.25, 1)
        grip(f, heat, rail, w, 1.0, 1.25, -1)
        for e in () if flip < 0.3 else (BASE_LEFT, BASE_RIGHT) if rail == FLOOR else (ROOF_LEFT, ROOF_RIGHT):
            grip(f, heat, e, w - 0.3, 0.9, 1.25, -1)

    # --- warm bodies going past ---------------------------------------------------------
    if ear.beat:
        st["goal"] = st["goal"] + np.array([0.031, 0.043, 0.026, 0.035, 0.029]) * (0.6 + 0.9 * busy)
    else:
        st["goal"] = st["goal"] + dt / span * 0.010
    st["walk"] = smooth(st["walk"], st["goal"], dt, 0.28 * span)
    crowd = 1 if s.opened < 64 and not s.drops else 5
    warm = np.zeros_like(heat)
    for i in range(crowd):
        u = (st["walk"][i] * (1 if i % 2 else -1)) % 1.0 * 4.2 - 2.1
        tall = (0.35, 0.9, 1.6, 0.6, 1.5)[i]
        wide = (0.30, 0.33, 0.38, 0.32, 0.36)[i] * (1 + 0.22 * ear.rumble * busy)
        if i < 3:
            gap = np.hypot(st["x"] - u, (st["z"] - 1.25) * 0.7)
        else:
            gap = np.hypot(st["z"] - u, st["x"] - (1.25 if i == 3 else -1.25))
        # shoulders and a rounder head
        over = np.maximum(st["y"] - tall + 0.35, 0)
        body = np.clip((wide - np.hypot(gap, over)) / (0.55 * wide), 0, 1)
        warm = np.maximum(warm, (body > 0) * (0.40 + 0.30 * body))
    warm *= min(1.0, 0.5 + f.energy)
    warm *= 0.90 + 0.10 * ear.thump * busy
    np.maximum(heat, 0.32 * warm, out=heat)      # they leave a faint indigo wake

    # --- the lead: a fingertip drawing round the front square -----------------------------
    if h.note:
        st["to"] += 0.27
    st["touch"] = smooth(st["touch"], st["to"], dt, 0.12 * span)
    leg = int(st["touch"]) % 4
    way = st["touch"] % 1.0
    idx, along = f.cube.route(*LOOP[leg])
    way = way if leg < 2 else 1 - way
    gap = np.abs(along - way)
    tip = h.shine * s.hero_light
    if tip > 0.1:
        heat[idx] = np.maximum(heat[idx], 0.80 * tip * (gap < 0.075))

    # --- what the camera shows -------------------------------------------------------------
    st["scan"] = (st["scan"] + dt / span / (16 - 8 * busy)) % 1.0
    line = 1.45 - 2.9 * st["scan"]
    band = (np.abs(st["y"] - line) < 0.15) | (np.abs(st["y"] - line - 1.45) < 0.10) | (np.abs(st["y"] - line + 1.45) < 0.10)
    seen = np.maximum(np.maximum(heat, warm), 0.23 * band * (0.5 + 0.5 * alive))
    seen = np.clip(seen + st["noise"] * (seen > 0.1), 0, 1)
    pick = (seen * 255).astype(np.int32)
    rgb += st["hot"][pick] * (0.80 + 0.20 * ear.thump * busy)
    if flip > 0.02:
        # The window with the scale turned over. It moves on every eight bars.
        if ear.beat and ear.beats % 4 == 0:
            st["window"] = (0.0, 0.62, 0.0, -0.62)[ear.beats // 4 % 4]
        scene = s.scene % 3 if s.drops < 2 else (s.scene + 1) % 3
        if scene == 0:
            window = st["z"] > 0.72                             # the whole front
        elif scene == 1:                                        # a wide pane stepping from side to side
            window = (np.abs(st["x"] - st["window"]) < 0.98) & (st["z"] > -0.2)
        else:                                                   # the roof and the front posts
            window = (st["y"] > 0.72) | (st["z"] > 0.72) & (np.abs(st["x"]) > 0.9)
        negative = st["neg"][pick] * (0.74 + 0.16 * ear.rumble)
        rgb[window] += (negative[window] - rgb[window]) * flip
        if s.since < 2:   # the flip runs out from the middle of the front, hot edge first
            far = np.maximum(np.abs(st["x"]), np.abs(st["y"]))
            front = 0.6 + 1.6 * s.since
            rgb *= (0.12 + 0.88 * np.clip((front - far) * 8, 0, 1))[:, None]
            rgb += c["orange"] * (np.clip(1.4 - np.abs(front - far) / 0.12, 0, 1) * (st["z"] > 0.3))[:, None]
    rgb *= (0.25 + 0.75 * alive) * max(s.light, 0.0)
    if tip > 0.1:
        rgb[idx] = np.maximum(rgb[idx], c["white"] * (np.clip((0.06 - gap) * 60, 0, 1) * tip * alive)[:, None])
    np.clip(rgb, 0, 1, out=rgb)
