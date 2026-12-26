"""One star leaning towards another, on the face the crowd sees. On the left a swollen garnet sun, on the right a tiny
blue-white spark that never stops spinning and rakes a thin straight beam across the frame.

Every yearning note pulls a clot of fire out of the big star; it crosses along the front rail, curls down the far post
and is swallowed. The kick swells the sun and draws it out of round towards the spark, the snare makes the spark spit a ring.
Before the drop the sun shrinks, and the spark has had too much: it flashes, and one hard shell runs out through every
edge of the cube, blue-white with violet behind. Then the giving begins again: over the top, then along both ways round,
then the two waltz round the front face, always opposite each other, then the spark bursts every two bars.
The second drop goes straight to the waltz.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yearning VIP", "artist": "Apex", "bpm": 172.0, "seconds": 471}
SWATCHES = {"garnet": "#b0061c", "ember": "#ff4508", "gold": "#ffb04a", "spark": "#8fc0ff", "white": "#f0f6ff", "violet": "#4a22ff"}
SIDE = 1.25


def on_ring(w):
    """The point w sides along the front face's outline: 0 right post, 1 top, 2 left post, 3 bottom."""
    k = int(np.floor(w + 0.5)) % 4
    v = 2 * SIDE * (w - np.floor(w + 0.5))
    x, y = ((SIDE, v), (-v, SIDE), (-SIDE, -v), (v, -SIDE))[k]
    return np.array([x, y, SIDE], np.float32)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    ax, ay = np.maximum(np.abs(x), 1e-3), np.maximum(np.abs(y), 1e-3)
    ring = np.where(ax >= ay, np.where(x > 0, 0.5 * y / ax, 2 - 0.5 * y / ax), np.where(y > 0, 1 - 0.5 * x / ay, 3 + 0.5 * x / ay))
    boil = np.sin(5.1 * x + 3.3 * y) + np.sin(4.7 * z - 6.1 * y + 1.3) + np.sin(3.9 * x - 4.4 * z + 2.1)
    face = np.flatnonzero(z > 0.95)
    return {"face": face, "face_ring": (ring[face] % 4).astype(np.float32), "grown": 0.0,
            "hero": Hero("lead", 350, 1600), "low": Hero("bass"), "score": Score(), "p": p, "boil": boil.astype(np.float32), "seat": 2.0, "spin": 0.0, "flow": 0.0, "clots": [], "shells": [],
            "note": 0.0, "pull": 0.0, "hot": 0.0, "way": 1}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, p = s.ear, st["p"]
    low = st["low"].hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["clots"], st["shells"] = [], []
        st.update(seat=2.0, hot=0.0, grown=0.0, pull=0.0)

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    storm = s.storm > 0.6
    scene = (int(s.scene) + 2 * (s.drops > 1)) % 4 if storm else -1
    fed = float(np.clip((16 - s.togo) / 16, 0, 1)) if not storm else 0.0     # the last bars before it has had too much
    ease("hot", 1.0 if storm else 0.55 * s.drive, 0.1, 4)
    ease("note", 0.0, 0.6)
    ease("pull", 0.0, 0.45)
    ease("grown", 1.0 if storm else 0.35 + 0.5 * s.drive * min(1.0, s.opened / 64), 6)     # small and far off at first
    hot = st["hot"]
    if ear.kick:
        st["pull"] = 1.0
    if (h.note or storm and low.note) and alive > 0.1:
        st["note"] = 1.0
        if not st["clots"] or st["clots"][-1][0] > 0.09:
            st["way"] = -st["way"]
            st["clots"] = st["clots"][-6:] + [[0.0, st["way"]]]
    pace = 0.42 if storm else 0.22 + 0.12 * s.drive                     # clots reach the spark in 2.5 to 4 beats
    st["clots"] = [[q + beats * pace, w] for q, w in st["clots"] if q < 1.0]
    st["flow"] = float((st["flow"] + beats * pace) % 1000)
    st["spin"] = float((st["spin"] + beats * np.pi * (0.5 if storm else 0.125 + 0.125 * s.drive)) % (2 * np.pi))

    # where the two are: still, or waltzing round the front face
    if scene == 2:
        st["seat"] = float((st["seat"] + beats / 8) % 4)
    else:
        gap = (2.0 - st["seat"] + 2) % 4 - 2
        st["seat"] = float((st["seat"] + gap * (1 - np.exp(-beats / 1.5))) % 4)
    sun, spark = on_ring(st["seat"]), on_ring(st["seat"] + 2)

    # --- the sun: a fat drop with its point towards the spark ---
    lean = (spark - sun) / max(float(np.linalg.norm(spark - sun)), 1e-3)
    q = p - sun
    far = np.sqrt(np.einsum("ij,ij->i", q, q))
    along = q @ lean
    size = (1.24 + 0.20 * st["pull"] * (0.4 + 0.6 * s.drive) + 0.10 * hot) * (1 - 0.45 * fed) * (0.55 + 0.45 * st["grown"])
    skin = size + 0.42 * (1 + st["pull"]) * np.clip(along, 0, 1.2) ** 1.5       # drawn out on the near side
    depth = skin - far
    body = np.clip(depth / 0.04, 0, 1)
    grain = 0.62 + 0.38 * np.clip(st["boil"] + 1.2 * np.sin(st["flow"] * 2 + st["boil"] * 2), -1, 1)
    rim = np.clip(1 - depth / 0.22, 0, 1) * body
    glow = (0.34 + 0.34 * hot + 0.32 * st["pull"] * s.drive) * (1 - 0.5 * fed) * alive * s.light
    rgb += c["garnet"] * (body * grain * glow)[:, None]
    rgb += c["ember"] * (rim * (0.45 + 0.55 * st["pull"] * s.drive) * (0.5 + 0.5 * hot) * (1 - 0.5 * fed) * alive * s.light)[:, None]

    # --- the stream along the outline of the front: over the top, or both ways round ---
    face = st["face"]
    off = (st["face_ring"] - st["seat"] + 2) % 4 - 2                          # minus is over the top while the sun is on the left
    path = np.abs(off) / 2
    top = off < 0
    both = scene > 0
    thread = (top | both) & (((path * 5 - st["flow"] * 5) % 1.0) < 0.34 + 0.16 * s.drive) & (depth[face] < 0)
    dull = thread * (0.26 + 0.40 * hot) * (1 - 0.5 * fed) * alive * s.light
    bright = np.zeros(len(face), np.float32)
    for at, way in st["clots"]:
        mine = top if way > 0 or not both else ~top
        gap = at - path
        bright += mine * np.clip(1.6 - np.abs(gap - 0.03) / 0.045, 0, 1)
        dull = dull + mine * np.clip(1 - gap / 0.24, 0, 1) * (gap > 0) * (0.74 * alive * s.hero_light)
    rgb[face] += (np.outer(bright, c["gold"]) * (1.05 * alive * s.hero_light) + np.outer(dull, c["ember"])).astype(np.float32)

    # --- the spark: small, hard, and always turning ---
    r = p - spark
    near = np.sqrt(np.einsum("ij,ij->i", r, r))
    given = max([0.0] + [1 - 5 * abs(at - 0.95) for at, _ in st["clots"]])
    core = np.clip((0.24 + 0.10 * given + 0.45 * fed ** 2 - near) / 0.03, 0, 1)
    rgb += c["white"] * (core * (0.8 + 0.4 * given) * alive * s.hero_light)[:, None]
    wide = 0.075 + 0.05 * hot
    beam = np.clip(1.5 - np.abs(r[:, 0] * np.sin(st["spin"]) - r[:, 1] * np.cos(st["spin"])) / wide, 0, 1) * (near > 0.3)
    rgb += c["spark"] * (beam * (0.35 + 0.55 * hot) * (1 - 0.35 * np.clip(near / 3.6, 0, 1)) * alive * s.light)[:, None]
    if ear.crack > 0.03 and s.drive > 0.3:                                 # the snare: it spits a ring
        spit = np.clip(1.5 - np.abs(near - 0.3 - 1.3 * (1 - ear.crack)) / 0.13, 0, 1)
        rgb += c["spark"] * (spit * ear.crack ** 0.5 * s.drive * (0.5 + 0.5 * hot) * alive * s.light)[:, None]

    # --- too much: a hard shell out through every edge ---
    if s.drop:
        st["shells"] = [[0.0, 1.0, spark]]
    elif storm and ear.beat and s.since > 6 and int(ear.beats) % (8 if scene == 3 else 32) == 0:
        st["shells"] = st["shells"][-1:] + [[0.0, 0.7, spark]]
    st["shells"] = [[a + beats, b, o] for a, b, o in st["shells"] if a < 5]
    for age, much, origin in st["shells"]:
        d = p - origin
        d = np.sqrt(np.einsum("ij,ij->i", d, d))
        behind = 0.35 + 4.6 * (1 - np.exp(-age / 1.8)) - d
        shell = np.clip(behind / 0.03, 0, 1) * np.clip(1 - (behind - 0.30) / 0.05, 0, 1)
        wake = np.clip(behind / 0.03, 0, 1) * np.clip(1 - behind / 1.5, 0, 1)
        gone = much * np.clip((5 - age) / 2, 0, 1) * alive
        rgb += c["white"] * (shell * gone)[:, None] + c["violet"] * (wake * 0.9 * gone)[:, None]
