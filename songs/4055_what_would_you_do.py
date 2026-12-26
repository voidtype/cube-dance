"""Two people on the kerb of an eight lane road. A big lilac dot and a small lemon one stand close in the front floor
corner while white headlamps tear one way along the floor and brake lights the other, never leaving a gap. They lean
out and pull back, the little one gutters, and the big one goes round to the windy side. At the chorus she steps off
anyway: the traffic swerves up the posts and over the roof, and the two walk slowly across the front underneath it.

The voice is the hero: it swells the two dots. Kicks shove the traffic on, snares are everybody's brakes at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What Would You Do?", "artist": "City High", "bpm": 192.12, "seconds": 175}
SWATCHES = {"lilac": "#b45cff", "lemon": "#ffe02e", "lamp": "#f2f6ff", "brake": "#ff1408", "road": "#1c1a66"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    low, front = y < 0, z > 0
    # Once round a square, left to right along the front: 0-1 front, 1-2 right, 2-3 back, 3-4 left
    u, w = (x + 1) / 2, (z + 1) / 2
    loop = np.where(axis == 0, np.where(front, u, 3 - u), np.where(x > 0, 2 - w, 3 + w))
    # Up the left post, over the roof and down the right one
    h = (y + 1) / 2
    arch = np.where(axis == 1, np.where(x < 0, h, 3 - h), 1 + u)
    outer = np.where(axis == 0, np.abs(z), np.where(axis == 2, np.abs(x), np.maximum(np.abs(x), np.abs(z)))) > 0.93
    return {"hero": Hero("voice", 280, 1100), "score": Score(fade=False), "at": g, "h": h.astype(np.float32),
            "loop": loop.astype(np.float32), "arch": arch.astype(np.float32), "outer": outer,
            "floor": (axis != 1) & low, "roof": (axis != 1) & ~low, "post": axis == 1, "front": front,
            "over": (axis == 1) | ((axis == 0) & ~low), "xyz": cube.xyz.astype(np.float32),
            "go": 0.0, "walk": 0.0, "lean": 0.0, "side": 1.0, "swell": 0.0, "chorus": 0.0, "brakes": 0.0}


def cars(q, gone, each, long):
    """Hard-nosed streaks. ``q`` runs the way they drive, ``each`` is how many to an edge."""
    behind = (gone - q * each) % 1.0
    tail = np.maximum(1 - behind / long, 0)
    return (0.22 + 0.78 * tail * tail) * (behind < long)


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v.update(walk=0.0, lean=0.0, chorus=0.0, swell=0.0, brakes=0.0)

    def ease(name, to, time):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / time))

    ease("chorus", 1.0 if s.storm > 0.6 else 0.0, 0.5 if s.storm > 0.6 else 6.0)
    ease("swell", h.level if h.on else 0.25 * h.level, 0.4)
    ease("brakes", ear.crack, 0.15 if ear.crack > v["brakes"] else 0.8)
    m = v["chorus"]
    if s.drop:
        v["walk"] = 0.0
    v["go"] += beats * (0.30 + 0.28 * s.drive + 0.55 * ear.thump * s.drive + 0.18 * m)
    go = v["go"]
    # The road closes in during the last bars before she goes
    held = np.clip((s.togo - 1) / 14, 0, 1) if s.togo < 15 else 1.0

    # Where the two of them are, in metres
    turn = ear.beats // 32 % 2
    ease("side", 1.0 if turn == 0 else -1.0, 4.0)
    ease("lean", (ear.beats % 16 >= 8) * (1.0 - 0.8 * (ear.beats % 16 >= 13)), 1.6)
    if m > 0.5:
        v["walk"] += beats / 56
    way = 0.5 - 0.5 * np.cos(np.pi * min(v["walk"], 1.0) if v["walk"] < 1 else np.pi * v["walk"])
    kerb = -0.80 + 0.42 * v["lean"]
    mid = kerb * (1 - m) + (-0.80 + 1.6 * way) * m
    step = 0.07 * ear.thump * s.drive
    big = np.array([mid - 0.36 * v["side"], -1.17 + step, 1.17], np.float32)
    small = np.array([mid + 0.42 * v["side"], -1.17 + 0.5 * step, 1.17], np.float32)
    far_big = np.sqrt(np.square(v["xyz"] - big).sum(axis=1))
    far_small = np.sqrt(np.square(v["xyz"] - small).sum(axis=1))
    near = np.minimum(far_big - 0.62, far_small - 0.46)
    clear = np.clip(near * 12, 0, 1)

    # --- the road ---
    white, red = np.zeros_like(g.x), np.zeros_like(g.x)
    long = 0.36 + 0.12 * s.drive
    a, b = cars(v["loop"], go, 2.0, long), cars(-v["loop"], 0.83 * go + 0.4, 2.0, long + 0.1)
    kept = v["floor"] * (1 - m * v["front"] * (np.abs(g.z) > 0.7) * (np.abs(g.x) < 0.98))
    lane = v["outer"]
    white += a * kept * lane
    red += b * kept * ~lane
    act = 0.0 if s.opened < 8 and not s.drops else 1.0
    # A flyover, once the street is awake, and lamps raking up the posts on each kick
    busy = max(s.drive, 0.55 * act * alive)
    fly = v["roof"] * (act * busy * (1 - m))
    if m < 0.99:
        red += cars(-v["loop"], 0.7 * go, 1.0, 0.34) * fly * 1.1
        reach = 0.22 + 0.62 * ear.thump * (0.4 + 0.6 * act) + 0.2 * ear.rumble
        white += v["post"] * (v["h"] < reach) * ((0.25 + 0.5 * ear.thump) * busy * (1 - m))
    # The chorus: everything goes over them
    if m > 0.01:
        flip = s.scene % 2
        over = v["arch"] if not flip else 3 - v["arch"]
        high = cars(over, 1.25 * go, 1.0, 0.48)
        back = cars(3 - over, 1.0 * go + 0.5, 1.0, 0.36)
        white += high * v["over"] * lane * m * 1.1
        red += back * v["over"] * ~lane * m * 1.1
        red += cars(v["loop"], go, 1.0, 0.4) * (v["roof"] & ~v["over"]) * m
    red *= 1 + 0.7 * v["brakes"] * s.drive
    # Everybody brakes at once: the inside lanes go solid red
    red += v["brakes"] * s.drive * 0.38 * ~lane * (kept + v["over"] * m)
    stop = 0.85 * v["brakes"] * s.drive * m  # over the roof the headlamps turn to brake lights too
    red += white * stop
    white *= 1 - stop
    open_ = (0.35 + 0.65 * held) * alive
    rgb += c["lamp"] * (white * clear * open_ * 0.9)[:, None]
    rgb += c["brake"] * (red * clear * open_)[:, None]
    # Bass is the road surface itself
    tar = v["floor"] * (0.08 + 0.34 * ear.rumble) + v["over"] * (m * 0.18 * ear.rumble)
    rgb += c["road"] * (tar * clear * open_)[:, None]
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the two of them, last ---
    swell = v["swell"]
    gutter = 0.62 + 0.38 * np.sin(5.1 * go) * np.sin(3.3 * go + 1) if m < 0.5 else 1.0
    r_big, r_small = 0.44 + 0.14 * swell + 0.06 * m, 0.27 + 0.13 * swell + 0.05 * m
    one = np.clip((r_big - far_big) * 14, 0, 1) * (0.55 + 0.45 * swell)
    two = np.clip((r_small - far_small) * 14, 0, 1) * (0.55 + 0.45 * swell) * max(gutter, 0.3)
    shown = (0.35 + 0.65 * alive) * s.hero_light * f.size
    rgb *= (1 - np.clip(one + two, 0, 1))[:, None]
    rgb += c["lilac"] * (one * shown * 1.3)[:, None]
    rgb += c["lemon"] * (two * (one < 0.05) * shown * 1.3)[:, None]
