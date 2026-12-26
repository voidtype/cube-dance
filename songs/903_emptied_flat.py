"""An emptied flat at six in the morning. A few edges are the last furniture, lit like a lamp left on. Each
phrase another one is carried off, and only a dashed lilac chalk outline shows where it stood, while a cold window
of dawn slides over the floor. At the drop the real ones are gone and just the missing pieces are lit: the kick
stands them up, the snare lays them down, and each is eaten away again from its ends. The voice draws one long
stroke at a time across the front. Later the sun gets in and the dawn turns to peach.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gone (6AM Mix)", "artist": "Kove", "bpm": 174.0, "seconds": 286}
SWATCHES = {"lamp": "#ff9a40", "lilac": "#8438f0", "chalk": "#c69aff", "dawn": "#6f93b8", "peach": "#ff8a5c"}
KNOBS = {"outline": Knob(1.0, 0, 1.6), "dawn": Knob(1.0, 0, 1.6)}
# Edges as Place numbers them
RIGHT, LEFT, TOP, FLOOR = 0, 2, 10, 1  # the front four
TOP_R, TOP_L, FLOOR_R, FLOOR_L = 3, 11, 9, 7  # going away from you
BACK_R, BACK_L, BACK_T, BACK_F = 4, 6, 5, 8
LEAVING = [BACK_T, TOP_R, BACK_L, BACK_R, FLOOR_L, BACK_F, TOP_L, TOP, FLOOR_R, LEFT, FLOOR, RIGHT]
# What the kick stands up and what the snare lays down, a new arrangement every eight bars
ROOMS = [
    ([LEFT, RIGHT], [TOP, FLOOR]),
    ([LEFT, TOP, TOP_L], [RIGHT, FLOOR, FLOOR_R]),
    ([FLOOR, FLOOR_L, FLOOR_R], [TOP, TOP_L, TOP_R]),
    ([RIGHT, TOP_L, FLOOR_L], [LEFT, TOP_R, FLOOR_R]),
]
STROKES = [TOP, RIGHT, FLOOR, LEFT]  # where the voice draws


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)
    # Corners belong to a post, so an upright piece has a head and a foot
    along = ((p[np.arange(cube.n), axis] + 1) / 2).astype(np.float32)
    middle = np.abs(along - 0.5) * 2
    front = np.isin(g.edge, [RIGHT, LEFT, TOP, FLOOR])
    draw = np.where(np.isin(g.edge, [RIGHT, FLOOR]), 1 - along, along).astype(np.float32)
    return {
        "voice": Hero("voice", 260, 1200), "score": Score(fade=False), "edge": g.edge, "along": along,
        "middle": middle.astype(np.float32), "face": np.where(front, 1.0, 0.62).astype(np.float32), "draw": draw,
        "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "z": g.z.astype(np.float32),
        "rim": np.sort(np.abs(p), axis=1)[:, 1] > 0.93, "there": np.ones(12), "gone": 7, "beats": 0.0, "piece": np.zeros(12), "age": np.full(12, 9.0), "up": np.zeros(12),
        "stroke": np.zeros(12), "drawn": np.zeros(12), "pen": -1, "sun": 0.0, "slide": 0.0, "chalk": 0.0, "hits": 0,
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
        m["beats"] = 0.0
    alive = min(1.0, 3 * f.energy)
    # This song's quiet half has kicks but no sub, so listen for how much of the sound is sub
    wave = f.audio.wave
    if wave is not None and len(wave) >= 96 and dt > 0:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        total = np.cumsum(mono, dtype=np.float64)
        sub = float(np.sqrt(np.square((total[48:] - total[:-48]) / 48).mean()))
        ease = 1 - np.exp(-step / 1.2)
        m["low"] += (sub - m["low"]) * ease
        m["loud"] += (float(np.sqrt(np.square(mono).mean())) - m["loud"]) * ease
        drive = float(np.clip((m["low"] / (m["loud"] + 0.01) - 0.18) / 0.14, 0, 1))
    else:
        drive = s.drive
    m["since"] += step
    drop = drive > 0.35 and m["light_for"] > 16 and (ear.kick or ear.beat)
    if drop:
        m["drops"] += 1
        m["since"], m["light_for"], m["full"] = 0.0, 0.0, 1.0
    m["light_for"] = m["light_for"] + step if drive < 0.3 else 0.0 if drive > 0.6 else m["light_for"]
    drive = max(drive, float(m["since"] < 8))
    e, along, mid, face = m["edge"], m["along"], m["middle"], m["face"]
    m["full"] += (drive - m["full"]) * (1 - np.exp(-step / 1.5))
    busy = m["full"]

    # --- the furniture goes, one piece every sixteen beats, and is all back for the next empty stretch ---
    m["beats"] += step
    if m["beats"] > 16:
        m["beats"] = 0.0
        m["gone"] = m["gone"] + 1 if m["gone"] < 11 else 7
    left = np.ones(12)
    left[LEAVING[: m["gone"]]] = 0
    m["there"] += (left - m["there"]) * (1 - np.exp(-step / 0.8))
    real = m["there"][e].astype(np.float32)
    home = np.clip((real - mid) * 12, 0, 1)  # carried off from both ends
    warm = home * face * alive * (1 - busy) * (0.42 + 0.25 * ear.thump)
    paint(rgb, warm, c["lamp"])

    # --- chalk round what's missing: dashes that creep with the bass ---
    m["chalk"] += step * (0.10 + 0.9 * ear.rumble * busy)
    dash = (along * 9 + m["chalk"]) % 1 < 0.30
    missing = np.clip(1 - real + busy, 0, 1)
    paint(rgb, dash * m["rim"] * missing * face * alive * k["outline"] * (0.45 + 0.25 * ear.rumble * busy), c["lilac"])

    # --- dawn: a hard window of light with a bar down the middle, crossing the floor and climbing out ---
    m["slide"] = (m["slide"] + step / 32) % 1
    m["sun"] += ((m["drops"] > 1) * 1.0 - m["sun"]) * (1 - np.exp(-step / 16))
    off = m["x"] + 0.45 * m["z"] + 0.35 * (m["y"] + 1) - (-2.0 + 4.2 * m["slide"])
    pane = (np.abs(off) < 0.46) & (np.abs(off) > 0.05) & (m["y"] < 0.25 - 0.5 * np.abs(off))
    light = c["dawn"] + (c["peach"] - c["dawn"]) * m["sun"]
    paint(rgb, pane * alive * k["dawn"] * (0.60 - 0.25 * busy), light)

    # --- full weight: the missing pieces, stood up by the kick and laid down by the snare ---
    m["age"] += step
    if drive > 0.4 and (ear.kick or ear.snap or drop):
        room = ROOMS[(int(m["since"]) // 32 + m["drops"] - 1) % 4]
        which = room[1] if ear.snap and not ear.kick else room[0]
        if drop:
            which = [LEFT, RIGHT, TOP, FLOOR]
        m["age"][which] = 0.0
        m["piece"][which] = 1.0
        m["up"][which] = 1.0 if ear.kick else 0.0
        m["hits"] += 1
    if busy > 0.02:
        age = m["age"]
        grown = np.clip(age / 0.16, 0, 1)
        bite = np.clip((age - 0.45) / 0.65, 0, 1) ** 1.3  # then gone, from the ends
        rise = m["up"][e] > 0.5
        edge = np.where(rise, along, mid)  # the kick from the floor, the snare from its middle
        solid = np.clip((grown[e] * 1.05 - edge) * 20, 0, 1) * np.clip((1 - bite[e] * 1.05 - mid) * 20, 0, 1)
        solid = (solid * m["piece"][e] * face * alive * busy).astype(np.float32)
        hot = np.exp(-age / 0.22)[e].astype(np.float32)
        tone = c["lilac"] + (c["chalk"] - c["lilac"]) * (0.15 + 0.85 * hot)[:, None]
        rgb *= (1 - 0.9 * solid)[:, None]
        paint(rgb, solid * (0.70 + 0.30 * hot), tone)
        # the raw ends, where it's being eaten
        torn = (np.abs(1 - bite[e] - mid) < 0.05) & (bite[e] > 0.02) & (bite[e] < 0.95)
        paint(rgb, torn * face * alive * busy * 0.8, light)
    rgb *= s.light

    # --- the voice: one long stroke at a time across the front ---
    m["stroke"] *= np.exp(-step / (1.8 if v.on else 0.7))
    if v.note and (m["pen"] < 0 or m["drawn"][STROKES[m["pen"]]] > 0.5):
        m["pen"] = (m["pen"] + 1) % 4
        at = STROKES[m["pen"]]
        m["stroke"][at], m["drawn"][at] = 1.0, 0.0
    m["drawn"] = np.minimum(1.2, m["drawn"] + step * 1.1)
    if m["stroke"].max() > 0.03:
        head = m["drawn"][e].astype(np.float32) - m["draw"]
        line = np.clip(head * 25, 0, 1) * m["stroke"][e].astype(np.float32)
        nib = np.clip(1 - np.abs(head) * 14, 0, 1) * (m["stroke"][e] > 0.03)
        band = np.minimum(1, line * (0.45 + 0.5 * v.level) + nib) * alive * s.hero_light
        rgb *= (1 - 0.85 * np.clip(band, 0, 1))[:, None]
        paint(rgb, band, c["chalk"] * 0.6 + light * 0.4)
