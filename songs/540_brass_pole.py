"""A carousel after closing time. One caramel pony on a twisted brass pole, under a striped canopy that turns.

In the verses it slides down one front post, takes its time along the floor in a slow, low dip and climbs
the other, plum light pooling under it. The rude talking bass is the pony: it swells, brightens and stretches with every
word. At the drop the pole breaks into pieces that rain down, and it bucks on one front post and leaps over the top to the
other with its mane streaming behind. Then the whole ride wakes up, a pony on every pole, half up and half down,
swapping on the beat, and later two of them grind past each other along the floor.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pony", "artist": "Ginuwine", "bpm": 142.03, "seconds": 250}
SWATCHES = {"caramel": "#ff8a1e", "plum": "#b0108a", "brass": "#ffc648", "cream": "#fff0d6"}
REACH = 1.2


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    turn = np.arctan2(x, z) / (2 * np.pi)            # 0 in the middle of the front
    return {
        "hero": Hero("bass", 60, 420), "score": Score(), "at": at, "x": x, "y": y, "z": z,
        "front": np.where(z > 1.0, 1.0, np.where(z < -1.0, 0.35, 0.7)).astype(np.float32),
        "turn": turn.astype(np.float32), "roof": y > 1.02, "floor": (y < -1.02) & (z > 0.9),
        "post": at.post | at.corner, "lane": at.lane.astype(np.float32),
        "twist": (y * 1.55 + np.arctan2(z - 1.2 * np.sign(z), x - 1.2 * np.sign(x)) / (2 * np.pi)).astype(np.float32),
        "pair": np.sign(x * z).astype(np.float32),
        "near": np.flatnonzero(z > 0.35),       # the only lights a front pony can reach
        "clock": 0.0, "spin": 0.0, "spun": 0.0, "stomp": 0.0, "bulb": 0.0, "say": 0.0, "side": 1.0,
    }


def dip(clock):
    """Down one post, slowly along the floor, up the other, in sixteen beats."""
    c = np.cos(2 * np.pi * clock / 16)
    far = np.sign(c) * np.abs(c) ** 1.6 * 3.2
    if abs(far) < REACH:
        return far, -REACH
    return np.sign(far) * REACH, abs(far) - 2 * REACH


def buck(clock):
    """Two kicks on one post, then over the top rail and down on the other. Four beats."""
    n, t = divmod(clock, 4)
    here = 1.0 if int(n) % 2 == 0 else -1.0
    if t < 2:
        return here * REACH, -0.75 + 0.75 * np.sin(np.pi * (t % 1.0))
    t = (t - 2) / 2
    t = t * t * (3 - 2 * t)
    far = (1 - 2 * t) * 3.15                              # up 1.95, across, down 1.95
    if abs(far) < REACH:
        return here * far, REACH
    return here * np.sign(far) * REACH, 2 * REACH - abs(far)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    drive, storm = s.drive, s.storm
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]

    st["clock"] += beats
    if s.drop:
        st["clock"] = 0.0
    elif ear.beat:
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
    clock = st["clock"]
    if ear.kick:
        st["stomp"] = 1.0
    st["stomp"] *= np.exp(-beats / 0.5)
    if ear.snap:
        st["bulb"], st["side"] = 1.0, -st["side"]
        st["spin"] += 0.5 * (drive > 0.4)
    st["bulb"] *= np.exp(-beats / 0.45)
    if ear.beat and drive > 0.4:
        st["spin"] += 0.5 if storm > 0.7 else 0.25
    st["spin"] += beats * 0.06
    st["spun"] += (st["spin"] - st["spun"]) * (1 - np.exp(-beats / 0.14))
    st["say"] += (h.level - st["say"]) * (1 - np.exp(-beats / (0.06 if h.level > st["say"] else 0.3)))
    say = st["say"]
    fade = alive * (1 - 0.72 * hold)

    act = -1 if storm < 0.7 else 0 if s.since < 32 else (s.scene + s.drops - 1) % 3

    # --- the ride: a striped canopy that steps round, with a bulb at every seam
    roof = st["roof"]
    stripe = (st["turn"] * 12 + st["spun"]) % 1.0
    wide = 0.30 - 0.20 * hold + 0.05 * ear.rumble
    cloth = np.clip((wide - np.abs(stripe - 0.5)) * 30, 0, 1) * roof
    bulbs = np.clip(1.5 - np.abs(np.abs(stripe - 0.5) - 0.5) / 0.05, 0, 1) * roof
    pale = 0.24 + 0.28 * drive + storm * (0.18 + 0.30 * st["stomp"])
    even = (np.floor(st["turn"] * 12 + st["spun"]) % 2 == 0)
    canopy = np.where(even[:, None], c["plum"], c["caramel"] * 0.8)
    rgb += canopy * (cloth * front * pale * fade)[:, None]
    rgb += c["cream"] * (bulbs * front * (0.12 + 0.8 * st["bulb"]) * fade)[:, None]

    # The boards jump under each kick, from the middle out
    out = np.abs(x) / 1.3
    board = np.clip((1.25 * (1 - st["stomp"]) + 0.35 - np.abs(out - (1 - st["stomp"]))) * 6, 0, 1) * st["floor"]
    rgb += c["plum"] * (board * st["stomp"] * (0.40 + 0.55 * storm) * drive * fade)[:, None]

    # --- the pole: brass with a twist in it. The drop breaks it
    twist = np.clip((0.20 - np.abs((st["twist"] - 0.5 * st["spun"]) % 1.0 - 0.5)) * 14, 0, 1)
    if act < 0:
        rgb += c["brass"] * (twist * st["post"] * (z > 0.9) * ~roof * (0.26 + 0.12 * drive) * fade)[:, None]
    elif s.since < 5:
        piece = np.floor((y + 1.3) / 0.52 + 0.3 * (st["lane"] - 0.5) + 0.2 * s.since * s.since * (0.6 + st["lane"]))
        keep = (piece < 5) & ((piece + (st["lane"] * 3).astype(int)) % 2 == 0)
        rgb += c["brass"] * (keep * st["post"] * (z > 0.9) * np.exp(-s.since / 1.8) * 0.8 * fade)[:, None]

    # --- the ponies
    size = (0.50 + 0.32 * say) * (1 - 0.35 * hold)
    body = np.zeros(len(x), np.float32)
    saddle = np.zeros(len(x), np.float32)
    mane = np.zeros(len(x), np.float32)
    strand = 0.35 + 0.65 * (st["lane"] > 0.45)

    near = st["near"]
    nx, ny, nz, hair = x[near], y[near], np.square(z[near] - 1.2), strand[near]

    def pony(way, when):
        for j in (3, 2, 1):
            px, py = way(when - 0.32 * j)
            d = np.sqrt(np.square(nx - px) + np.square(ny - py) + nz)
            mane[near] = np.maximum(mane[near], np.clip((0.56 - 0.04 * j - d) * 10, 0, 1) * (1 - 0.23 * j) * hair)
        px, py = way(when)
        d = np.sqrt(np.square(nx - px) + np.square(ny - py) + nz)
        body[near] = np.maximum(body[near], np.clip((size - d) * 18, 0, 1))
        saddle[near] = np.maximum(saddle[near], np.clip(1.5 - np.abs(d - 0.26) / 0.07, 0, 1))
        return px, py

    if act == 0:
        px, py = pony(buck, clock)
        land = np.exp(-((clock % 4) / 0.35)) * (z > 0.9) * (np.abs(x - px) < 0.35)      # hooves back on the post
        rgb += c["cream"] * (land * 0.35 * fade)[:, None]
        other = np.clip((size * 0.8 - np.abs(y + 0.9)) * 18, 0, 1) * (np.abs(x + px) < 0.35) * (z > 0.9) * (abs(px) > 1.1)
        rgb += c["plum"] * (other * (0.25 + 0.5 * say) * fade)[:, None]                 # its shadow waits on the other one
    elif act == 1:
        swap = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (clock % 2) / 0.8))
        swap = (swap if int(clock // 2) % 2 == 0 else 1 - swap) * 2 - 1
        high = st["pair"] * swap * 0.72 + 0.12 * st["stomp"]
        gap = np.abs(y - high)
        on = st["post"] * front
        body = np.clip((size * 0.95 - gap) * 18, 0, 1) * on
        saddle = np.clip(1.5 - np.abs(gap - 0.20) / 0.07, 0, 1) * on
        behind = -np.sign(swap + 1e-6) * st["pair"] * (y - high)
        mane = np.where(behind > 0, np.exp(-np.abs(behind) / 0.55), 0) * on * strand * 0.8
    elif act == 2:
        pony(dip, 2 * clock)
        pony(dip, 2 * clock + 8)
    else:
        px, py = pony(dip, clock * (1.0 if drive > 0.4 else 0.5))
        low = np.clip((-0.2 - py) / 1.0, 0, 1)                                          # the pool under the dip
        pool = np.exp(-np.square((x - px) / (0.35 + 0.75 * low))) * st["floor"]
        rgb += c["plum"] * (pool * low * (0.45 + 0.5 * say) * fade)[:, None]

    mane = np.minimum(mane, 1) * (1 - np.minimum(body, 1))
    rgb += c["plum"] * (mane * fade * (0.65 + 0.30 * storm))[:, None]
    rgb *= s.light
    solid = np.minimum(np.maximum(body, saddle * body), 1)
    rgb *= (1 - solid)[:, None]
    glow = (0.52 + 0.40 * say + 0.12 * st["stomp"]) * alive * (1 - 0.5 * hold) * s.hero_light
    seat = np.minimum(saddle, 1) * solid
    rgb += c["caramel"] * (solid * (1 - seat) * glow)[:, None]
    rgb += c["cream"] * (seat * glow)[:, None]
