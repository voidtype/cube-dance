"""Throwing in the towel. A small white square hangs over the top of one front corner post, tugged by the old man's
hand on every vocal, while somebody plum and battered gets up off the floor to one knee and goes down again between
quivering gold ropes. When the drums are on the fight is on: the kick is a left hand driven up one front post, the snare
a right hand up the other. The drop lets the towel fly: it opens as it turns, crosses the whole ring as big as a sheet,
and the gold ropes fall slack to the floor one after another. Later scenes throw two towels across each other, lay the
sheet down over the ring, and spin it flat to the crowd."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Surrender", "artist": "Apex", "bpm": 172, "seconds": 337}
SWATCHES = {"towel": "#fff4e2", "rope": "#e09a1c", "plum": "#7c1048", "bruise": "#3c0f78", "blood": "#ff2a3c"}
ROPES = np.array([0.60, 0.08, -0.44])


def setup(cube):
    g = Place(cube)
    front = np.clip(0.32 + 0.68 * (g.z + 1) / 2, 0, 1).astype(np.float32)  # the crowd's side is the bright one
    return {"hero": Hero("voice", 380, 1300), "score": Score(), "at": g, "front": front,
            "near": np.clip(0.09 + 0.91 * g.z, 0.09, 1).astype(np.float32),  # the towel belongs to the front
            "left": g.post & (g.x * g.z < 0), "right": g.post & (g.x * g.z > 0),  # front left goes with back right
            "fists": [], "flip": 0.0, "tug": 0.0, "spin": 0.0, "beats": 0.0, "loud": 0.0, "slack": np.zeros(3), "side": 0,
            "shake": 0.0}


def cloth(g, front, cx, cy, half, turn, squash, ripple):
    """A square of towel facing the crowd, wherever its outline covers the frame. Hard sides, soft folds."""
    x, y = g.x - cx - 0.10 * (1 - g.z), g.y - cy
    a, b = np.cos(turn), np.sin(turn)
    u, v = a * x + b * y, (a * y - b * x) / max(0.35, squash)
    edge = half - np.maximum(np.abs(u), np.abs(v))
    folds = 0.14 + 0.86 * np.square(np.cos(5.0 * u + 2.2 * v + ripple))
    hem = np.clip(1.5 - np.abs(edge - 0.05) * 22, 0, 1)
    return np.clip(edge * 30, 0, 1) * np.maximum(folds, hem) * front


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, front, near = st["hero"], st["at"], st["front"], st["near"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["fists"].clear()
        st["slack"][:] = 0
    alive = min(1.0, 4 * f.energy)
    st["loud"] += (max(s.drive, s.storm if s.since < 20 else 0) - st["loud"]) * (1 - np.exp(-step / 0.8))
    loud = st["loud"] * (0.4 if s.drops == 0 and s.togo < 90 else 1.0)  # nobody throws anything before the bell
    st["beats"] += step
    now = st["beats"]
    flying = s.since < 16
    scene = (s.scene + (s.drops > 1)) % 4
    # the last beats of a build: everything shrinks into the corner
    hold = float(np.clip((s.togo - 0.5) / 7, 0.12, 1)) if s.togo < 8 and s.since > 19 else 1.0

    # --- the ropes: gold bands round the ring. They hum with the bass, and the drop lets them go
    if s.drop:
        st["slack"][:] = 0
    for i in range(3):
        due = 3 + 3 * i
        to = 1.0 if due < s.since < 26 else 0.0
        st["slack"][i] += (to - st["slack"][i]) * (1 - np.exp(-step / 1.1))
    st["shake"] += step * 2 * np.pi * 1.5
    rope = np.zeros(f.cube.n, np.float32)
    for i, home in enumerate(ROPES):
        level = home + (-0.97 - home) * st["slack"][i] + 0.10 * ear.rumble * np.sin(st["shake"] + 2.1 * i + 2.5 * g.x)
        thick = 0.045 + 0.05 * loud + 0.05 * ear.thump * loud
        rope += np.clip((thick - np.abs(g.y - level)) * 40, 0, 1)
    rope = np.minimum(rope, 1) * front
    rgb += c["rope"] * (rope * alive * (0.45 + 0.35 * loud + 0.2 * ear.rumble))[:, None]

    # --- the one on the floor: off the canvas, up to one knee, down again
    rise = max(0.0, np.sin(now * 2 * np.pi / 16)) ** 2 * 0.62 * (1 - 0.7 * loud)
    where = 0.55 * np.sin(now * 2 * np.pi / 44)
    width = 0.55 + 0.35 * loud * ear.rumble + 0.35 * rise
    body = np.clip((width - np.abs(g.x - where)) * 12, 0, 1) * np.clip((-0.80 - g.y) * 20, 0, 1)
    knee = g.post * np.clip((-1 + 2 * rise * 0.62 - g.y) * 14, 0, 1)
    smear = 0.55 + 0.45 * np.sin(9 * g.x - 1.3 * now + 4 * g.z)
    rgb += (c["plum"] * 0.95 + c["bruise"] * 0.3) * ((body * (0.55 + 0.45 * smear) + 0.8 * knee) * front * alive * (0.75 + 0.5 * loud * ear.rumble))[:, None]

    # --- the fight: a left on the kick and a right on the snare, up the front posts and through the top
    if loud > 0.4:
        if ear.kick:
            st["fists"].append([0.0, st["side"], 1])
        if ear.snap and ear.crack > 0.9 and not ear.kick:
            st["fists"].append([0.0, 1 - st["side"], 0])
        st["fists"] = st["fists"][-5:]
    if ear.beat and ear.beats % 16 == 0:
        st["side"] ^= 1
    arms = np.zeros((3, f.cube.n), np.float32)
    for blow in st["fists"]:
        blow[0] += step
        age, side, low = blow
        post = st["right"] if side else st["left"]
        head = -1.0 + 2.2 * min(1.0, age / 0.42) ** 0.7
        fade = np.exp(-max(0.0, age - 0.30) / 0.36)
        arm = post * np.clip((head - g.y) * 18, 0, 1) * np.clip((g.y - head + 1.15) * 2.2, 0, 1)
        glove = post * np.clip((0.24 - np.abs(g.y - min(head, 0.86))) * 18, 0, 1)
        arms[0 if low else 1] += arm * fade
        arms[2] += glove * fade
    if st["fists"]:
        tones = np.stack((c["plum"] * 1.15, c["bruise"] * 1.6, c["blood"]))
        rgb += (arms * front * loud).T @ tones
    st["fists"] = [b for b in st["fists"] if b[0] < 1.6]
    rgb *= (1 - 0.35 * h.shine) * hold * s.light

    # --- the towel. Every sung note tugs it, or in the air turns it over
    if h.note:
        st["tug"] = 1.0
        st["flip"] += 0.5
    st["tug"] *= np.exp(-step / 0.7)
    st["spin"] += step * (0.10 + 0.10 * st["tug"])
    ripple = 1.1 * now + 2.2 * st["tug"]
    squash = 0.72 + 0.28 * np.cos(2 * np.pi * 0.11 * now + st["flip"])
    kick = 1 + 0.14 * ear.thump * loud
    white = np.zeros(f.cube.n, np.float32)
    if flying:  # let go: from the top corner over the whole ring, opening as it turns
        k = min(1.0, s.since / 9)
        ease = k * k * (3 - 2 * k)
        size = 0.66 + 0.26 * min(1.0, s.since / 4)
        white = cloth(g, near, 0.80 - 1.45 * ease, 0.62 - 0.80 * ease, size * kick, 0.4 + 0.42 * s.since, 1.0, ripple)
    elif loud < 0.45 and (s.drops == 0 or s.togo < 24):  # hung over the top of the post, in his hand
        size = 0.30 + 0.07 * st["tug"]
        white = cloth(g, near, 0.96, 0.74 - 0.10 * st["tug"], size, 0.10 * np.sin(0.4 * now), 1.0, ripple)
        white = np.maximum(white, 0.75 * near * (g.z > 0.8) * np.clip((0.42 * h.shine - np.abs(g.x - 0.6)) * 14, 0, 1) * (g.y > 0.85))
    elif loud < 0.45:  # after the first fight the sheet lies over the ring and breathes
        level = -0.35 + 0.55 * np.sin(now * 2 * np.pi / 32)
        drape = np.clip((0.34 + 0.12 * st["tug"] - np.abs(g.y - level - 0.13 * np.sin(4 * g.x + ripple))) * 14, 0, 1)
        white = drape * near * (0.45 + 0.35 * np.square(np.cos(6 * g.x + ripple)))
    elif scene == 0:  # thrown from corner to corner over the top rope, back under it
        way = now / 8 % 2
        go = way if way < 1 else 2 - way
        go = go * go * (3 - 2 * go)
        white = cloth(g, near, 1.0 - 2.0 * go, 0.75 if way < 1 else -0.55, 0.66 * kick, 1.5 * go * np.pi, squash, ripple)
    elif scene == 1:  # two of them, crossing
        go = np.sin(now * 2 * np.pi / 16)
        white = np.maximum(cloth(g, near, 0.95 * go, 0.80, 0.52 * kick, 0.6 * now, squash, ripple),
                           cloth(g, near, -0.95 * go, -0.60, 0.52 * kick, -0.6 * now, squash, -ripple))
    elif scene == 2:  # the sheet comes down over the whole ring, bar by bar
        level = 1.05 - 2.1 * (now / 16 % 1.0)
        hang = g.y - level - 0.16 * np.sin(5 * g.x + ripple)
        white = np.clip(hang * 20, 0, 1) * np.clip((0.62 * kick - hang) * 5, 0, 1) * near
        white *= 0.45 + 0.55 * np.square(np.cos(6 * g.x + 2 * g.z + ripple))
    else:  # flat to the crowd and spinning, its corners cutting the posts and the ropes
        white = cloth(g, near, 0.0, 0.0, 0.92 * kick, st["spin"] * np.pi, 1.0, ripple)
    dip = 0.55 if s.togo < 8 and s.since > 19 else 1.0
    glow = (0.62 + 0.38 * max(st["tug"], h.level * h.shine)) * dip * alive * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(white, 1))[:, None]  # it covers what's behind it
    rgb += c["towel"] * (white * glow)[:, None]
