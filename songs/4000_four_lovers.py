"""Four lovers in the four corners facing the crowd: rose, saffron, jade and ink-blue. Each walks straight at
the next one, who is walking at somebody else, so they turn round the front together, a step on every beat,
closer and quicker, and their colours stretch until there's no gap left between them. Then they meet: a cream
spark opens out of the middle, touching the edges first and the corners last, and flings them back to start
again, each now after the one who was after them. The singer is the thread of light each holds out
to the next. In the last chorus they've found each other, and every one carries another's colour too.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Do You Really (Want My Love?)", "artist": "Toby Neal", "bpm": 125.82, "seconds": 267}
SWATCHES = {"rose": "#ff1c68", "saffron": "#ffa000", "jade": "#00d070", "ink": "#1c34ff", "cream": "#fff0cc"}
KNOBS = {"reach": Knob(1.0, 0.5, 1.4), "spark": Knob(1.0, 0.0, 1.2)}
PADS = {"meet": Pad("fire", "cream")}
NAMES = ("rose", "saffron", "jade", "ink")


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # Once round the picture frame, clockwise from the bottom left: a whole number at every corner
    lap = np.select([x < -0.7, y > 0.7, x > 0.7], [(y + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - y) / 2], 3 + (1 - x) / 2)
    front, back = z > 0.7, z < -0.7
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": at, "lap": (lap % 4).astype(np.float32),
            "front": np.flatnonzero(front), "back": np.flatnonzero(back), "deep": np.flatnonzero(~(front | back)),
            "gone": ((1 - z) / 2).astype(np.float32), "out": np.hypot(x, y).astype(np.float32),
            "walk": 0.0, "way": 1, "spark": 9.0, "size": 0.0, "big": 0.0}


def lovers(lap, head, way, arc, reach, pair):
    """Whose light this is (0-3), how bright, and which parts are a head or the thread to the next one."""
    gap = ((head - lap) * way) % 1.0  # behind the nearest head, all four walk alike
    who = np.round(head - gap * way - lap).astype(int)  # quarters between this light and the first one
    who = (-who) % 4
    body = gap < arc
    level = body * (1 - 0.62 * gap / max(arc, 0.01))
    if pair:
        who = np.where(gap > arc * 0.5, (who + way) % 4, who)
    return who, level, gap < 0.10, (1 - gap < reach) & ~body


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(walk=0.0, spark=9.0)
    st["spark"] += beats
    full = s.storm if s.drops else 0.0
    st["big"] += (full * (s.drive > 0.4) - st["big"]) * (1 - np.exp(-beats / 0.7))
    big, moving = st["big"], s.drive > 0.4

    # One chase: sixteen beats, eight in the chorus. A step on each beat, half speed when there's none
    long = 8 if full > 0.6 else 16
    st["walk"] += beats * (1.0 if moving else 0.5)
    if ear.beat:
        st["walk"] += 0.5 * (round(st["walk"]) - st["walk"])
    met = st["walk"] >= long
    if s.drop or met or f.pad["meet"].pressed:
        st["walk"], st["way"] = 0.0, -st["way"]
        st["spark"], st["size"] = 0.0, 1.0 if s.drop else 0.35 + 0.35 * big
    step = np.floor(st["walk"]) + min(1.0, st["walk"] % 1 * 1.9) ** 0.6 if moving else st["walk"]
    near = min(1.0, step / long)  # 0 in their corners, 1 all together
    turn = -np.log(1 - 0.86 * near)  # the closer they are the faster it winds

    arc = (0.16 + (0.40 + 0.18 * big) * near ** 0.8 + 0.12 * big + 0.10 * ear.thump * s.drive) * f.knob["reach"]
    arc = min(arc, 0.94)
    reach = 0.42 * h.level * h.shine * (1 - near * 0.6)
    pair = s.drops > 1
    paint = np.stack([c[n] for n in NAMES])
    way, lap = st["way"], st["lap"]
    glow = 0.62 + 0.30 * ear.thump * s.drive + 0.12 * big

    def ring(part, dim, way, arc, reach):
        who, level, head, thread = lovers(lap[part], turn * way, way, arc, reach, pair)
        light = paint[who] * (level * glow * dim)[:, None]
        light += paint[who] * (thread * 0.30 * dim)[:, None]
        light[head] = light[head] * 0.35 + c["cream"] * dim * (0.55 + 0.45 * max(ear.crack, h.level * h.shine))
        rgb[part] += light

    ring(st["front"], 1.0, way, arc, reach)
    if big > 0.05:
        ring(st["back"], 0.8 * big, -way, 0.5 * arc, 0.0)  # their reflections, going the other way
        # and between the two a ribbon of whoever is passing, running to the back on every kick
        part = st["deep"][st["gone"][st["deep"]] < 0.15 + 0.6 * ear.thump]
        who, level, _, _ = lovers(lap[part], turn * way, way, arc, 0.0, pair)
        rgb[part] += paint[who] * ((level > 0) * 0.7 * big)[:, None]
    rgb *= s.light

    # They meet. It opens from the middle of the front, so it touches the edges first and the corners last
    since = st["spark"]
    if since < 1.6 and st["size"] > 0:
        wide = 0.8 + 0.62 * since / 0.8
        part = st["front"]
        burst = (np.abs(st["out"][part] - wide) < 0.13) * max(0.0, 1 - since / 1.6) * st["size"] * f.knob["spark"]
        rgb[part] += burst[:, None] * c["cream"]
