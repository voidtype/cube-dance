"""Yin: the shaded side of a mountain. One slanting, jagged edge of shadow creeps over silver-grey ridges, and
one pale spot always stays inside the dark, on the crowd's side. Kicks make the ridges lurch uphill, snares
send a slide of light off the edge into the shade, and each growl of the bass rings out from the pale spot.

Before a drop the shadow swallows the mountain until only the spot is left. The drop turns everything over,
spreading out from the spot: the ridges go black and the shadow itself shines silver, with one black spot kept
inside the light. The edge bends into the curve of the old yin and yang sign, rocks, turns and swaps sides.
The second drop opens a valley instead: a band of silver between two dark slopes, its rims copper with dawn.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Yin", "artist": "Culprate", "bpm": 170.0, "seconds": 504}
SWATCHES = {"silver": "#86a6e6", "ridge": "#50699c", "shade": "#141f4a", "spot": "#ffc868", "dawn": "#ff5a1c"}
LAP = 64  # places round the front frame where the spots can sit


def _tri(v):
    return np.abs((v % 1.0) - 0.5) * 4 - 1


def _edge(p, turn, off, jag, bend, valley):
    """How far each point is onto the slope (negative is the other side), and how far along the edge."""
    c, n = np.cos(turn), np.sin(turn)
    over = p[0] * c + p[1] * n + 0.3 * p[2] * n
    along = p[1] * c - p[0] * n + 0.3 * p[2] * c
    over = over + jag * _tri(along * 0.9 + 0.2) + bend * np.sin(np.pi * along)
    if valley > 0:
        over = over * (1 - valley) + (np.abs(over) - 0.55) * valley
    return over - off, along


def setup(cube):
    at = Place(cube)
    k = np.arange(LAP) / LAP * 4
    side, w = k.astype(int), (k % 1) * 2 - 1
    x = np.choose(side, [w, 1 + 0 * w, -w, -1 + 0 * w])
    y = np.choose(side, [-1 + 0 * w, w, 1 + 0 * w, -w])
    ring = np.stack((x, y, np.ones(LAP))).astype(np.float32)  # round the front face, as the crowd sees it
    return {"growl": Hero("bass"), "lead": Hero("lead", 300, 900), "score": Score(),
            "p": np.stack((at.x, at.y, at.z)).astype(np.float32), "ring": ring,
            "big": float(np.abs(cube.xyz).max()), "turn": 0.6, "tilt": 0.0, "step": 0.0, "phase": 0.0, "climb": 0.0,
            "off": 0.1, "jag": 0.3, "bend": 0.0, "valley": 0.0, "side": 1.0, "was": 1.0, "wave": 9.0,
            "flipped": False, "from": np.zeros(3, np.float32), "swap": 0.0, "sway": 1.0,
            "spot": 40.0, "hole": 8.0, "hop": 0.0, "rings": [], "slides": [], "beats": 0}


def _seat(m, key, score, rate):
    """Move a spot round the front frame towards the best place for it, the short way."""
    goal = float(score.argmin())
    gap = (goal - m[key] + LAP / 2) % LAP - LAP / 2
    m[key] = (m[key] + gap * rate) % LAP
    i = int(m[key])
    r = m[key] - i
    return m["ring"][:, i] * (1 - r) + m["ring"][:, (i + 1) % LAP] * r


def _turn_over(m, side, here):
    m["was"], m["side"], m["wave"], m["from"] = m["side"], side, 0.0, here.copy()


def render(f, rgb):
    m, c = f.state, f.colour
    h, lead, p = m["growl"], m["lead"], m["p"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    lead.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        m["rings"], m["slides"], m["wave"], m["flipped"], m["side"] = [], [], 9.0, False, 1.0

    def ease(key, goal, slow):  # slow in beats
        m[key] += (goal - m[key]) * (1 - np.exp(-beats / slow))

    # Where the song is
    here = (m["ring"][:, int(m["spot"])])
    if s.drop:
        m["flipped"], m["swap"], m["slides"] = True, 0.0, []
        m["valley"] = 1.0 if s.drops % 2 == 0 else 0.0
        _turn_over(m, -1.0 if m["valley"] else -m["side"], here)  # the valley floor is the silver part
        m["off"] = 0.0
    elif m["flipped"] and s.calm > 6:
        m["flipped"] = False
        _turn_over(m, -m["side"], here)
    busy, flip = s.drive, m["flipped"]
    act = s.scene % 4 if flip else -1
    if ear.beat:
        m["beats"] += 1
        m["sway"] = -m["sway"]
        if act == 1 and m["beats"] % 4 == 0 or act == 2 and m["beats"] % 8 == 0:
            m["step"] += np.pi / 2
    m["swap"] += beats
    if act == 3 and ear.snap and m["swap"] > 3.5:
        m["swap"] = 0.0
        _turn_over(m, -m["side"], here)
    m["wave"] += beats

    # The edge of the shadow. Before a drop it swallows the mountain.
    gone = np.clip(1 - (s.togo - 0.5) / 9, 0, 1) if s.togo < 10 and s.since > 20 else 0.0
    ease("off", (0.0 if flip else 0.12 * (1 - busy) * m["side"]) + (1.35 * gone if m["side"] > 0 else -1.35 * gone), 0.8)
    ease("jag", 0.1 if flip else 0.32, 1.5)
    ease("bend", 0.42 if flip and m["valley"] < 0.5 else 0.0, 1.0)
    if not flip:
        ease("valley", 0.0, 6.0)
    ease("tilt", m["sway"] * (0.28 if act in (0, 3) else 0.12) * busy, 0.3)
    m["turn"] += beats * 2 * np.pi / (320 - 220 * busy)
    if m["step"] > 0:
        go = m["step"] * (1 - np.exp(-beats / 0.45))
        m["step"] -= go
        m["turn"] += go
    shape = (m["turn"] + m["tilt"], m["off"], m["jag"], m["bend"], m["valley"])
    d, along = _edge(p, *shape)
    dr, _ = _edge(m["ring"], *shape)

    # Turning over spreads out from the pale spot
    if m["wave"] < 0.8:
        far = np.sqrt(np.square(p - m["from"][:, None]).sum(axis=0))
        d = d * np.where(far < m["wave"] / 0.35 * 3.5, m["side"], m["was"])
    else:
        d = d * m["side"]
    dr = dr * m["side"]
    lit, dark = inside(-d, 0.03), inside(d, 0.03)  # d is positive on the lit side

    # The two spots: pale in the dark, black in the light, both on the front
    if lead.note or not flip and ear.beat and m["beats"] % 16 == 0:
        m["hop"] += 2.4
    angle = np.arange(LAP) * 2 * np.pi / LAP
    rate = 1 - np.exp(-beats / (0.35 if busy > 0.5 else 1.5))
    spot = _seat(m, "spot", dr + 0.3 * np.cos(angle - m["hop"]), rate)
    hole = _seat(m, "hole", -dr + 0.2 * np.cos(angle + m["hop"]), rate)
    from_spot = np.sqrt(np.square(p - spot[:, None]).sum(axis=0)) * m["big"]

    # Ridges: they climb a step with every kick
    if ear.kick:
        m["climb"] += 0.5
    m["climb"] += beats * (0.03 + 0.1 * busy)
    go = m["climb"] * (1 - np.exp(-beats / 0.22))
    m["climb"] -= go
    m["phase"] = (m["phase"] + go) % 1.0
    band = (d * 1.5 + 0.22 * _tri(along * 1.3) - m["phase"]) % 1.0
    glow = 0.55 + 0.45 * min(1.0, f.energy * 1.6)
    if flip:
        # The shadow shines: silver, cut by black gullies that the growl opens
        cut = 0.42 * min(1.0, s.since / 8) * (0.55 + 0.45 * h.level)
        world = lit * (band > cut) * (0.82 + 0.18 * ear.thump)
        from_hole = np.sqrt(np.square(p - hole[:, None]).sum(axis=0)) * m["big"]
        world *= from_hole > 0.42
        rgb += (world * glow)[:, None] * c["silver"]
        rgb += (lit * skin(from_hole - 0.48, 0.07))[:, None] * c["dawn"]
    else:
        wide = 0.44 + 0.12 * busy * ear.thump
        world = lit * (band < wide) * (0.5 + 0.5 * band / wide) * (0.72 + 0.28 * busy * ear.thump)
        rgb += (world * glow)[:, None] * (c["ridge"] + (c["silver"] - c["ridge"]) * busy)
    rgb += (dark * (0.16 + 0.1 * ear.rumble) * np.clip(1.3 - 0.8 * from_spot, 0, 1))[:, None] * c["shade"]

    # Snares: a slide of light comes off the edge into the dark
    if ear.snap and busy > 0.4:
        m["slides"] = m["slides"][-2:] + [0.0]
    m["slides"] = [a + beats for a in m["slides"] if a + beats < 1.6]
    for a in m["slides"]:
        rgb += (dark * inside(np.abs(d + 0.1 + a * 1.1) - 0.17, 0.03) * (1 - a / 1.6))[:, None] * c["silver"]
    # The edge itself, copper where the sun comes over
    dawn = min(1.0, 0.45 + 0.3 * m["valley"] + 0.55 * ear.crack * busy)
    rgb += (skin(d, 0.09 + 0.09 * ear.crack * busy + 0.05 * m["valley"]) * dawn * glow)[:, None] * c["dawn"]
    rgb *= s.light

    # The hero: the pale spot and what rings out from it
    if h.note:
        m["rings"] = m["rings"][-2:] + [0.0]
    m["rings"] = [a + beats for a in m["rings"] if a + beats < 2]
    ripple = np.zeros(len(d), np.float32)
    for a in m["rings"]:
        np.maximum(ripple, skin(from_spot - 0.3 - 1.25 * a, 0.13) * (1 - a / 2), out=ripple)
    ball = inside(from_spot - 0.42 - 0.22 * h.level - 0.08 * lead.shine, 0.04)
    rgb *= inside(0.8 + 0.22 * h.level - from_spot, 0.04)[:, None]  # a moat of dark, so it stands alone
    rgb += (np.maximum(ball * (0.75 + 0.25 * h.level), ripple * dark * 0.8) * s.hero_light**0.4)[:, None] * c["spot"]
    np.clip(rgb, 0, 1, out=rgb)
