"""Sing It Back, as a wet finger on a wine glass. A thin champagne ring lies on the top rim with one bright
fingertip going round it, and the voice makes the stem, a single post, shiver: a standing wave whose nodes
crowd together as she sings higher. Each sung note is also thrown across to the opposite post, where the
glass sings it back a beat later in cold blue. Rose wine tips about inside, a tilted line on the posts. The
drop finds the pitch: the rim opens into four hollow petals that hang down the frame and tremble in
opposite pairs, the way real glass rings. Later they turn, and after the second drop a reflection blooms
from the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sing It Back - Boris Dlugosch Mix", "artist": "Moloko, Boris Dlugosch, Michael Lange",
        "bpm": 122.99, "seconds": 278}
SWATCHES = {"champagne": "#ffc67a", "rose": "#ff3f78", "wine": "#8c0a3c", "glass": "#8fd8ff", "gleam": "#fff3dc"}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-6)
    a, b = x / m, z / m
    # once round the square, in edges: whole numbers are the corners
    q = np.where(b >= 0.9999, (a + 1) / 2, np.where(a >= 0.9999, 1 + (1 - b) / 2,
                 np.where(b <= -0.9999, 2 + (1 - a) / 2, 3 + (b + 1) / 2)))
    post = at.post | at.corner
    q = np.where(at.post, np.round(q), q) % 4
    outer = (np.abs(cube.xyz) > 1.24).sum(axis=1) >= 2
    p = cube.xyz
    f32 = np.float32
    for name in ("x", "y", "z"):
        setattr(at, name, getattr(at, name).astype(f32))
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "q": q.astype(np.float32),
            "rim": outer & (p[:, 1] > 1.24), "foot": outer & (p[:, 1] < -1.0), "column": post,
            "deep": np.clip((1.0 - at.y) / 2, 0, 1).astype(f32), "which": (np.round(q) % 4).astype(int),
            "near": np.minimum(np.abs(q - np.round(q)), 1) < 0.13,
            "columns": [np.flatnonzero(at.post & (np.round(q) % 4 == k)) for k in range(4)],
            "lip": np.flatnonzero(at.y > 0.75), "finger": 0.0, "ring": 0.0, "wave": 0.0, "echo": [], "nodes": 2.0, "open": 0.0,
            "slosh": np.zeros(4, f32), "turn": 0.0, "bow": 0.0, "stem": 0, "beats": 0.0}


def petals(q, deep, turn, size, tremble, thick=0.085):  # plain floats keep it all in float32
    """Four petals round the rim: hard outlines with a faint inside. Neighbours swell in turn."""
    k = np.round(q - turn)
    away = np.abs(q - turn - k) + deep
    reach = size + tremble * (1 - 2 * (k % 2))
    edge = np.clip(1.5 - 1.5 * np.abs(away - reach) / thick, 0, 1)
    return edge, np.clip((reach - away) * 30, 0, 1) * np.clip((away - reach + 0.24) * 12, 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["echo"].clear()
    alive, light, thump, sung = (float(v) for v in (min(1.0, 3 * f.energy), s.hero_light, ear.thump, h.level))
    calm = s.drive < 0.5
    st["beats"] += beats
    st["bow"] *= np.exp(-beats / 0.6)
    st["ring"] += (h.level * h.shine - st["ring"]) * (1 - np.exp(-beats / (0.3 if h.on else 2.0)))
    ringing = float(st["ring"])
    lay = {k: np.zeros(f.cube.n, np.float32) for k in c}

    if s.drop:
        st["open"], st["bow"] = 0.0, 1.0
        st["stem"] = (st["stem"] + 1) % 4
    blooming = s.storm > 0.65 and s.since < 400
    st["open"] += ((1.0 if blooming else 0.0) - st["open"]) * (1 - np.exp(-beats / (0.45 if blooming else 1.5)))
    bloom = st["open"]

    # --- the finger on the rim ---------------------------------------------------
    st["finger"] = (st["finger"] + beats * (0.25 if calm else 0.5)) % 4
    behind = (st["finger"] - st["q"]) % 4
    trail = np.clip(1 - behind / (1.0 + 2.8 * ringing), 0, 1) ** 1.3
    tip = np.clip(1.5 - np.minimum(behind, 4 - behind) * 14, 0, 1)
    quiet = float(1 - 0.85 * bloom)
    lay["champagne"] += st["rim"] * trail * alive * quiet * (0.35 + 0.75 * ringing)
    lay["gleam"] += (g.y > 0.75) * tip * alive * float(1 - 0.5 * bloom)

    # --- the wine: a tilting surface that the kick knocks about -------------------------
    if ear.beat:
        st["slosh"][2:] += np.array([1.0, 0.35] if ear.beats % 2 else [-0.45, -1.0]) * 1.5 * s.drive
    tilt, push = st["slosh"][:2], st["slosh"][2:]
    push += beats * (-6.0 * tilt - 0.9 * push)
    tilt += beats * push
    level = -0.72 + 0.5 * min(1.0, s.opened / 96) if not s.drops else -0.35
    if calm:
        level = -0.75
    a, b = (0.33 * float(np.clip(v, -1, 1)) for v in tilt)
    top = level + a * g.x + b * g.z
    wet = np.clip((top - g.y) * 20, 0, 1) * (g.y > top - 0.45)
    line = np.clip(1.5 - np.abs(top - g.y) * 24, 0, 1)
    pour = float(alive * (1 - bloom) * (0.5 if calm else 1.0))
    lay["wine"] += wet * g.post * 0.30 * pour
    lay["rose"] += line * st["column"] * (0.7 + 0.4 * thump) * pour

    # --- the foot of the glass, on the kick, under the stem only ---------------------------
    stem = st["which"] == st["stem"]
    foot = st["foot"] * np.clip(1 - np.minimum(np.abs(st["q"] - st["stem"]), 4 - np.abs(st["q"] - st["stem"]))
                                / (0.12 + 0.45 * thump), 0, 1)
    lay["champagne"] += np.clip(foot * 6, 0, 1) * float(thump * s.drive * alive * 0.9)

    # --- the drop: the rim opens ---------------------------------------------------------
    if bloom > 0.02:
        scene = s.scene % 3
        st["turn"] += beats * (0.0 if scene == 0 else 0.125 if scene == 1 else -0.25)
        if scene == 0:  # settle with the petals on the posts
            st["turn"] += (np.round(st["turn"]) - st["turn"]) * (1 - np.exp(-beats / 1.0))
        shake = np.sin(np.pi * st["beats"])  # each pair swells in turn, a beat apart
        swell = 0.13 * shake + 0.035 * h.level * np.sin(2 * np.pi * 4 * st["beats"])
        size = (0.44 + 0.07 * thump) * bloom + 0.5 * st["bow"] * bloom
        edge, fill = petals(st["q"], st["deep"], float(st["turn"]), float(size), float(swell * bloom))
        glow = float(alive * min(1.0, 2 * bloom))
        lay["champagne"] += edge * glow * 1.3
        lay["wine"] += fill * (glow * (0.35 + 0.4 * thump))
        if s.drops >= 2:  # and the table top shows it back, half a petal round
            edge, fill = petals(st["q"], 1 - st["deep"], float(0.5 - st["turn"]), float(0.34 * bloom), float(-swell * bloom))
            lay["glass"] += edge * glow * 0.75
    for v in lay.values():
        v *= float(s.light * (1 - 0.30 * h.shine))

    # --- she sings and the stem shivers ------------------------------------------------------
    st["nodes"] += (2 + round(5 * h.pitch) - st["nodes"]) * (1 - np.exp(-beats / 0.15))
    st["wave"] += beats * 2.0
    up = (g.y + 1) / 2
    swing = np.abs(np.sin(up * float(np.pi * st["nodes"]) + float(0.35 * np.sin(np.pi * st["wave"]))))
    belly = np.clip((swing - 0.92 + 0.42 * sung) * 7, 0, 1)
    voice = h.shine * alive * light
    body = stem * st["column"] * st["near"] * belly * float(voice)
    lay["rose"] += body * 1.1
    lay["gleam"] += body * np.clip(swing * 5 - 4.3, 0, 1) * float(0.8 * h.level)
    # the bare stem, just there, so the shiver has something to shake
    lay["champagne"] += stem * g.post * float(0.07 * alive * light * (bloom < 0.3))

    # --- and the glass sings it back, a beat late --------------------------------------------
    if h.note:
        st["echo"] = st["echo"][-5:] + [[0.0, 0.12 + 0.76 * h.pitch]]
    for one in st["echo"]:
        one[0] += beats
    st["echo"] = [e for e in st["echo"] if e[0] < 3.2]
    back = st["columns"][(st["stem"] + 2) % 4]
    for age, high in st["echo"]:
        if age < 1.0:  # on its way over the rim, the short way round
            gap = np.abs(st["q"][st["lip"]] - (st["stem"] + 2 * age) % 4)
            dot = np.clip(1.5 - np.minimum(gap, 4 - gap) * 13, 0, 1)
            lay["glass"][st["lip"]] += dot * (alive * light)
        else:
            t = age - 1
            gap = np.abs(up[back] - high)
            halo = np.clip(1.5 - np.abs(gap - 0.30 * t) * 28, 0, 1) + (gap < 0.05) * float(np.exp(-t / 0.4))
            lay["glass"][back] += np.minimum(halo, 1) * float(np.exp(-t / 0.9) * alive * light * 1.2)
    rgb += np.stack([lay[k] for k in c], axis=1) @ np.stack([c[k] for k in c])
