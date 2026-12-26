"""Star sapphires. Two dark blue domes sit side by side on the front of the cube, a gap of night between them,
and a six-armed white star slides over each as if looking about. Every bright note is a glance, and the right eye
always follows a moment late. Low notes swell the domes until their blue rims bite the frame.

Before a drop the lids come down to a slit. Then both stars lock on the crowd, their arms widen until they touch,
and they blink once. After that the eyes roll in step, go cross, melt into one great star or wink at each other
on the snare. After the second drop each star splits into a violet and a cyan one, like a flawed stone.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Star Eyes", "artist": "Flume", "bpm": 180.0, "seconds": 146}
SWATCHES = {"sapphire": "#1233e6", "rim": "#2f7dff", "star": "#f2f6ff", "violet": "#b23cff", "cyan": "#22e6ff"}


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    return {"hero": Hero("lead", 300, 900), "score": Score(), "x": x, "y": y, "z": z, "side": (x > 0).astype(int),
            "front": z > 0.66, "depth": np.where(z > 0.66, 1.0, np.where(z < -0.66, 0.45, 0.6)).astype(np.float32),
            "twist": np.where(z > 0.66, 0, np.where(z < -0.66, 1.5, 0.9 * (0.66 - z))).astype(np.float32) * np.where(x > 0, 1, -1).astype(np.float32),
            "at": np.array([[-0.36, 0.0], [0.36, 0.0]]), "goal": np.zeros(2), "glance": 0, "last": 9.0,
            "rot": 0.0, "turn": 0.0, "lid": np.ones(2), "wink": 0, "winks": np.array([9.0, 9.0]), "rested": 99.0,
            "wide": 0.0, "roll": 0.0, "split": 0.0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["winks"][:] = 9.0
        q.update(turn=q["rot"], split=0.0)
    alive = min(1.0, 4 * f.energy)
    drive, since = s.drive, s.since
    scene = s.scene % 4 if s.drops else 0
    locked = since < 7
    ease = lambda beats: 1 - np.exp(-b / beats)

    # --- where they look ---------------------------------------------------------------
    q["last"] += b
    if h.note and q["last"] > 1.5 and not locked:
        q["last"], q["glance"] = 0.0, q["glance"] + 1
        q["goal"] = np.array([(0.30, -0.26, 0.05, 0.28, -0.30)[q["glance"] % 5], 0.95 * (h.pitch - 0.5)])
    q["roll"] += b / 8 * TAU
    rest = np.array([[-0.36, 0.0], [0.36, 0.0]])
    if locked:
        goal, pace = rest, (0.25, 0.25)
    elif drive > 0.5 and scene == 1:  # cross, then wall-eyed: they roll against each other
        off = np.array([[np.cos(q["roll"]), np.sin(q["roll"])], [-np.cos(q["roll"]), np.sin(q["roll"])]])
        goal, pace = rest + 0.3 * off, (0.3, 0.3)
    elif drive > 0.5 and scene == 2:  # one great star
        goal, pace = rest * 0.0 + 0.3 * q["goal"], (1.0, 1.0)
    else:
        goal, pace = rest + q["goal"], (0.35, 1.3)
    for i in (0, 1):
        q["at"][i] += (goal[i] - q["at"][i]) * ease(pace[i])
    if ear.beat and drive > 0.4:
        q["turn"] += TAU / 24
    q["rot"] += (q["turn"] - q["rot"]) * ease(0.18) + 0.05 * b * (1 - 0.8 * drive)
    if drive <= 0.4:
        q["turn"] = q["rot"]

    # --- lids: a blink after the lock, a wink on the snare, a slit before the drop -----
    q["winks"] += b
    if ear.snap and drive > 0.5 and scene == 3 and not locked and q["winks"].min() > 1.4:
        q["wink"] ^= 1
        q["winks"][q["wink"]] = 0.0
    lid = np.clip(np.abs(q["winks"] - 0.7) / 0.5 - 0.15, 0.0, 1)
    if 4 < since < 6:
        lid = np.full(2, np.clip(abs(since - 5) / 0.6 - 0.2, 0, 1))
    closing = np.clip(1 - s.togo / 14, 0, 1) if s.togo < 90 else 0.0
    lid = lid * (1 - 0.82 * closing)
    q["lid"] += (lid - q["lid"]) * ease(0.12)

    # --- the two stones ----------------------------------------------------------------
    side, y = q["side"], q["y"]
    at = q["at"].astype(np.float32)
    dx, dy = q["x"] - at[side, 0], y - at[side, 1]
    seen = np.clip((1.15 * q["lid"].astype(np.float32)[side] - np.abs(y)) / 0.06, 0, 1)
    widen = float(np.clip(since / 2.5, 0, 1) * np.clip((9 - since) / 3, 0, 1)) if s.drops else 0.0
    width = 0.21 + 0.08 * drive + 0.12 * ear.thump * drive + 0.05 * h.shine
    wide = np.where(q["front"], width + (1.15 - width) * widen, width).astype(np.float32)
    angle = np.arctan2(dy, dx) * np.where(side == 1, 1, -1) + q["twist"]
    bright = alive * (0.62 + 0.38 * drive) * (0.7 + 0.35 * max(ear.crack * drive, h.shine))

    # The dome: nothing inside but the star, and a hard rim that swells with the bass
    far = np.sqrt((q["x"] - 0.36 * np.where(side == 1, 1, -1)) ** 2 + y * y)
    size = 0.66 + 0.30 * ear.rumble * (0.4 + 0.6 * drive)
    dome = np.clip(1.4 - np.abs(far - size) / 0.045, 0, 1) * (0.55 + 0.45 * ear.thump)
    rgb += c["rim"] * (dome * q["front"] * alive * seen * (0.45 + 0.55 * drive))[:, None]

    def star(shift, slim=1.0):
        arm = np.abs((angle + q["rot"] + shift) * (6 / TAU) % 1.0 - 0.5) * 2
        body = np.clip((wide * slim - arm) / 0.04, 0, 1) * seen * q["depth"]
        return body, np.clip((0.62 * wide * slim - arm) / 0.05, 0, 1) * body

    q["split"] += (float((s.drops >= 2 or s.scene >= 4) and s.drops > 0 and drive > 0.5) - q["split"]) * ease(1.0)
    if q["split"] > 0.03:  # a flawed stone: two coloured stars that part on the beat and meet again
        gap = q["split"] * (0.12 + 0.12 * ear.thump) * (1 - widen)
        one, hot = star(gap, 0.8)
        two, hot2 = star(-gap, 0.8)
        both = np.minimum(one, two)
        rgb += c["violet"] * (one * bright)[:, None]
        rgb += c["cyan"] * (two * bright)[:, None]
        rgb += c["star"] * (both * bright * 0.6)[:, None]
    else:
        body, hot = star(0.0)
        rgb += c["sapphire"] * (body * (1 - hot) * bright)[:, None]
        rgb += c["star"] * (hot * bright)[:, None]
    # The lids themselves show as a thin blue line while they move
    lash = np.clip(1.5 - np.abs(np.abs(y) - 1.15 * q["lid"].astype(np.float32)[side]) / 0.04, 0, 1)
    rgb += c["rim"] * (lash * q["front"] * alive * np.clip(3 * (1 - q["lid"][side]), 0, 1) * 0.9)[:, None]
    rgb *= max(s.light, 0.6 * s.hero_light)
