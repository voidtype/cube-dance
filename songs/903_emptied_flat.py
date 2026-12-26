"""An emptied flat at six in the morning. What's left of the furniture glows like a lamp left on: a wardrobe that is one
front post, and a few separate blocks, a shelf, a picture, a carpet. Every three bars another
piece is carried off, and only a dashed lilac chalk outline shows where it stood, while a cold window of dawn slides
over the floor. At the end there is nothing but chalk.
When the sub comes in, only the missing pieces are lit, and they are the wrong colour: a blinding lilac white. The kick
slams whole posts back, the snare whole rails, and each is eaten away again from its ends. No lamp any more. Every eight
bars the room is laid out differently, and the last room is the sunrise itself: a wide peach window swinging through the
cube with the shadow of its bar in the middle.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gone (6AM Mix)", "artist": "Kove", "bpm": 174.0, "seconds": 286}
SWATCHES = {"lamp": "#ff9a40", "lilac": "#8438f0", "chalk": "#e2ccff", "dawn": "#6f93b8", "peach": "#ff8a5c"}
KNOBS = {"outline": Knob(1.0, 0, 1.6), "dawn": Knob(1.0, 0, 1.6)}
# Edges as Place numbers them
RIGHT, LEFT, TOP, FLOOR = 0, 2, 10, 1  # the front four
TOP_R, TOP_L, FLOOR_R, FLOOR_L = 3, 11, 9, 7  # going away from you
BACK_R, BACK_L, BACK_T, BACK_F = 4, 6, 5, 8
# The furniture, in the order it goes: an edge, and from where to where along it
PIECES = [(BACK_R, 0.0, 1.0), (TOP, 0.62, 0.84), (FLOOR_R, 0.2, 0.7), (RIGHT, 0.58, 0.84), (BACK_F, 0.2, 0.8),
          (LEFT, -0.1, 1.1), (TOP, 0.18, 0.36), (FLOOR, 0.42, 0.80)]
STROKES = [TOP, RIGHT, FLOOR, LEFT]  # where the voice draws


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    # Corners belong to a post, so an upright piece has a head and a foot
    along = ((p[np.arange(cube.n), axis] + 1) / 2).astype(np.float32)
    middle = np.abs(along - 0.5) * 2
    front = np.isin(g.edge, [RIGHT, LEFT, TOP, FLOOR])
    part = np.full(cube.n, len(PIECES))  # which piece each light is, the last number for none
    far = np.ones(cube.n)  # how far from its middle, 1 at the ends
    for i, (one, low, high) in enumerate(PIECES):
        on = (g.edge == one) & (along > low) & (along < high)
        part[on] = i
        far[on] = np.abs(along[on] - (low + high) / 2) / ((high - low) / 2)
    draw = np.where(np.isin(g.edge, [RIGHT, FLOOR]), 1 - along, along).astype(np.float32)
    return {
        "voice": Hero("voice", 260, 1200), "score": Score(fade=False), "edge": g.edge, "along": along,
        "middle": middle.astype(np.float32), "face": np.where(front, 1.0, 0.62).astype(np.float32), "draw": draw,
        "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
        "rim": np.sort(np.abs(p), axis=1)[:, 1] > 0.93, "part": part, "far": far.astype(np.float32), "there": np.ones(len(PIECES) + 1), "gone": 0, "knock": 0.0, "side": 0, "beats": 0.0, "piece": np.zeros(12), "age": np.full(12, 9.0), "up": np.zeros(12),
        "stroke": np.zeros(12), "drawn": np.zeros(12), "pen": -1, "sun": 0.0, "armed": 0.0, "sweep": 0.0, "slide": 0.0, "chalk": 0.0, "hits": 0,
        "full": 0.0, "low": 0.0, "loud": 0.0, "light_for": 99.0, "drops": 0, "since": 999.0,
    }


def paint(rgb, how, colour):
    on = np.flatnonzero(how > 0.004)  # most lights are off, so skip them
    rgb[on] += how[on, None].astype(np.float32) * (colour if colour.ndim == 1 else colour[on])


def render(f, rgb):
    m, c, k, dt = f.state, f.colour, f.knob, f.dt
    v = m["voice"]
    s = m["score"].follow(f, v)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        m["piece"][:] = 0
        m["stroke"][:] = 0
        m["age"][:] = 9
        m["beats"] = m["armed"] = 0.0
    alive = min(1.0, 3 * f.energy)
    # This song's quiet half has kicks but no sub, so listen for how much of the sound is sub
    wave = f.audio.wave
    if wave is not None and len(wave) >= 96 and dt > 0:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        total = np.cumsum(mono, dtype=np.float64)
        sub = float(np.sqrt(np.square((total[48:] - total[:-48]) / 48).mean()))
        ease = 1 - np.exp(-step / (0.5 if sub > m["low"] else 1.5))
        m["low"] += (sub - m["low"]) * ease
        m["loud"] += (float(np.sqrt(np.square(mono).mean())) - m["loud"]) * ease
        drive = float(np.clip((m["low"] / (m["loud"] + 0.01) - 0.18) / 0.14, 0, 1))
    else:
        drive = s.drive
    m["since"] += step
    if drive > 0.35 and m["light_for"] > 16 and m["armed"] <= 0:
        m["armed"] = 0.01  # the sub is back: wait for the next hit to land on
    if m["armed"] > 0:
        m["armed"] += step
        if drive < 0.15:
            m["armed"] = 0.0
    drop = m["armed"] > 0 and (ear.kick or ear.beat or m["armed"] > 1.1)
    if drop:
        m["drops"] += 1
        m["since"], m["light_for"], m["full"], m["armed"] = 0.0, 0.0, 1.0, 0.0
    m["light_for"] = m["light_for"] + step if drive < 0.3 else 0.0 if drive > 0.6 and m["armed"] <= 0 else m["light_for"]
    drive = max(drive, float(m["since"] < 8))
    alive = 1.0 if m["since"] < 3 else alive
    e, along, mid, face = m["edge"], m["along"], m["middle"], m["face"]
    if m["armed"] > 0:
        drive = 0.0
    m["full"] += (drive - m["full"]) * (1 - np.exp(-step / 1.5))
    busy = m["full"]

    # --- the furniture goes, one piece every twelve beats, and is all back for the next empty stretch ---
    m["beats"] += step
    if busy > 0.5:
        m["gone"], m["beats"] = 0, 0.0
    elif m["beats"] > 12 and m["gone"] < len(PIECES):
        m["beats"] = 0.0
        m["gone"] = min(len(PIECES), m["gone"] + 1)
    left = np.ones(len(PIECES) + 1)
    left[: m["gone"]] = 0
    left[-1] = 0
    m["there"] += (left - m["there"]) * (1 - np.exp(-step / 0.5))
    m["knock"] += (float(ear.thump > 0.3) - m["knock"]) * (1 - np.exp(-step / (1.0 if ear.thump > 0.3 else 6.0)))
    empty = m["gone"] >= len(PIECES)
    dark = 1.0 if busy < 0.05 else 0.0  # no lamp at all once the sub is in
    real = m["there"][m["part"]].astype(np.float32)
    home = np.clip((real - m["far"]) * 12, 0, 1)  # carried off from both ends
    paint(rgb, home * face * alive * dark * (0.30 + 0.16 * m["knock"] + 0.22 * ear.thump), c["lamp"])

    # --- chalk round what's missing: thin dashes that creep with the bass, and jump on the snare ---
    room = (int(m["since"]) // 32 + m["drops"] - 1) % 4 if busy > 0.05 else 0
    sunrise = busy > 0.3 and room == 3
    m["chalk"] += step * (0.10 + 0.9 * ear.rumble * busy)
    dash = (along * 9 + m["chalk"]) % 1 < 0.42
    missing = np.where(m["part"] < len(PIECES), 1 - real, 0.75)
    missing = np.maximum(missing, busy)
    wait = float(np.clip((m["beats"] - 12) / 14, 0, 1)) * empty * (1 - busy)  # an empty room gets louder
    tap = 0.35 * ear.crack * m["knock"] * (1 - busy)
    paint(rgb, dash * m["rim"] * missing * face * alive * k["outline"] * (0.26 + tap + 0.30 * wait + 0.12 * busy) * (not sunrise), c["lilac"])

    # --- dawn: a hard window of light with a bar down the middle, crossing the floor and climbing out ---
    if ear.kick and sunrise:
        m["sun"] += 1 / 8
    m["slide"] = (m["slide"] + step / 32) % 1
    if sunrise:
        m["sweep"] += (m["sun"] - m["sweep"]) * (1 - np.exp(-step / 0.18))
        m["sun"] += step / 32
        off = m["x"] + 0.35 * m["z"] + 0.30 * m["y"] - (-2.2 + 4.4 * (m["sweep"] % 1))
        pane = (np.abs(off) < 0.95) & (np.abs(off) > 0.07)
        paint(rgb, pane * alive * face * busy * k["dawn"] * (0.72 + 0.28 * ear.thump), c["peach"])
        light = c["peach"]
    else:
        light = c["dawn"]
        if busy < 0.3 and not empty:
            off = m["x"] + 0.45 * m["z"] + 0.35 * (m["y"] + 1) - (-2.0 + 4.2 * m["slide"])
            pane = (np.abs(off) < 0.40) & (np.abs(off) > 0.05) & (m["y"] < 0.05 - 0.5 * np.abs(off))
            paint(rgb, pane * alive * k["dawn"] * 0.40, light)

    # --- full weight: the missing pieces, stood up by the kick and laid down by the snare ---
    m["age"] += step
    if drive > 0.4 and (ear.kick or ear.snap or drop):
        posts, rails = [LEFT, RIGHT, BACK_L, BACK_R], [TOP, FLOOR, TOP_L, TOP_R, FLOOR_L, FLOOR_R]
        stands = ear.kick or drop or not ear.snap
        if room == 1:  # one wall at a time: left, then right, the ceiling, then the floor
            m["side"] = 1 - m["side"]
            posts = [LEFT, BACK_R] if m["side"] else [RIGHT, BACK_L]
            rails = [TOP, TOP_L, TOP_R] if m["side"] else [FLOOR, FLOOR_L, FLOOR_R]
        elif room == 2:  # tables: two legs and a top, then upside down
            m["side"] = 1 - m["side"]
            posts, rails = [LEFT, RIGHT, TOP if m["side"] else FLOOR], [TOP_L, TOP_R, BACK_T, BACK_F, FLOOR if m["side"] else TOP]
        elif room == 3:
            posts, rails = [], [TOP]
        which = posts + rails if drop else posts if stands else rails
        m["age"][which] = 0.0
        m["piece"][which] = 1.0
        m["up"][which] = 1.0 if stands and not drop else 0.0
        m["hits"] += 1
    if busy > 0.02:
        age = m["age"]
        grown = np.clip(age / 0.10, 0, 1) if m["since"] > 1 else np.ones(12)
        bite = np.clip((age - 0.55) / 0.75, 0, 1) ** 1.3  # then gone, from the ends
        rise = m["up"][e] > 0.5
        edge = np.where(rise, along, mid)  # the kick from the floor, the snare from its middle
        solid = np.clip((grown[e] * 1.05 - edge) * 20, 0, 1) * np.clip((1 - bite[e] * 1.05 - mid) * 20, 0, 1)
        solid = (solid * m["piece"][e] * face * alive * busy).astype(np.float32)
        hot = np.exp(-age / 0.22)[e].astype(np.float32)
        tone = c["lilac"] + (c["chalk"] - c["lilac"]) * (0.62 + 0.38 * hot)[:, None]
        rgb *= (1 - 0.9 * solid)[:, None]
        paint(rgb, solid * (0.80 + 0.20 * hot), tone)
        # the raw ends, where it's being eaten
        torn = (np.abs(1 - bite[e] - mid) < 0.05) & (bite[e] > 0.02) & (bite[e] < 0.95)
        paint(rgb, torn * face * alive * busy * 0.8, c["dawn"])
    rgb *= s.light

    # --- the voice: one long stroke at a time across the front ---
    m["stroke"] *= np.exp(-step / (1.8 if v.on else 0.7))
    if empty or sunrise:
        m["stroke"][:] = 0
    elif v.note and (m["pen"] < 0 or m["drawn"][STROKES[m["pen"]]] > 0.5):
        m["pen"] = (m["pen"] + 1) % 4
        at = STROKES[m["pen"]]
        m["stroke"][at], m["drawn"][at] = 1.0, 0.0
    m["drawn"] = np.minimum(1.2, m["drawn"] + step * 1.1)
    if m["stroke"].max() > 0.03:
        head = m["drawn"][e].astype(np.float32) - m["draw"]
        line = np.clip(head * 25, 0, 1) * m["stroke"][e].astype(np.float32)
        nib = np.clip(1 - np.abs(head) * 14, 0, 1) * (m["stroke"][e] > 0.03)
        band = m["rim"] * np.minimum(1, line * (0.45 + 0.5 * v.level) + nib) * alive * s.hero_light * (0.6 + 0.2 * busy)
        rgb *= (1 - 0.85 * np.clip(band, 0, 1))[:, None]
        paint(rgb, band, c["chalk"] * 0.6 + light * 0.4)
