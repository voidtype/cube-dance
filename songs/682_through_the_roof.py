"""An orange pogo stick on a turquoise trampoline floor.

A fat steel coil winds round a post. It lands on the kick, squashes flat, springs off and comes down on the
next front post, and each landing punches a dark dent in the floor and sends a ripple out from it. Every hop
is higher than the last, until its head knocks a ring of light along the roof. Before a drop it squats, lower
and lower in the gloom, then shoots out through the roof and is gone. A beat of nothing. Then it lands on all
four posts at once. In the drops it also bounces against itself on two posts, and sideways between the walls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Pogo - Shinichi Osawa Extended Remix", "artist": "Digitalism", "bpm": 135.98, "seconds": 367}
SWATCHES = {"coil": "#ff5a00", "hot": "#ffb03a", "tip": "#fff4e0", "floor": "#00b8a0", "deep": "#00505c"}
KNOBS = {"bounce": Knob(1.0, 0.4, 1.3), "floor": Knob(1.0, 0.0, 1.5)}
PADS = {"land": Pad("fire", "coil")}
FEET = np.array([[-1.2, 1.2], [1.2, 1.2], [1.2, -1.2], [-1.2, -1.2]], np.float32)  # front left, front right, back
BASE, TOP, REST = -1.35, 1.35, 1.25


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    post = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    flat = ~post & (np.abs(x) <= 0.95)                      # beams that run left to right
    # Which bar each light is on: 0-3 posts, 4-7 beams across (front floor, front roof, back floor, back roof)
    bar = np.where(post, np.where(z > 0, (x > 0) * 1, 3 - (x > 0) * 1), np.where(flat, 4 + 2 * (z < 0) + (y > 0), 8))
    ang = np.where(post, np.arctan2(z - np.sign(z) * 1.18, x - np.sign(x) * 1.18),
                   np.arctan2(y - np.sign(y) * 1.18, z - np.sign(z) * 1.18)) / (2 * np.pi)
    lane = np.zeros(cube.n, np.float32)
    for i, part in enumerate(cube.runs):
        lane[part] = cube.rng.random()
    gaps = np.stack([np.hypot(x - a, z - b) for a, b in FEET]).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "y": y, "bar": bar, "ang": ang.astype(np.float32), "lane": lane,
            "along": np.where(post, y, x * 1.35).astype(np.float32), "low": np.flatnonzero(y < 0.95), "high": np.flatnonzero(y > 0.95),
            "low_gaps": gaps[:, y < 0.95], "high_gaps": gaps[:, y > 0.95],
            "near": np.where(z > 0.95, 1.0, 0.6).astype(np.float32),
            "ph": 0.0, "n": 0, "spin": 0.0, "spun": 0.0, "long": 1.0, "dents": [], "knocks": [], "hit": 0.0, "slam": 0.0}


def render(f, rgb):
    s_, k, c, h = f.state, f.knob, f.colour, f.state["hero"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    y, bar, near = s_["y"], s_["bar"], s_["near"]
    if f.discontinuity:
        s_["dents"].clear(), s_["knocks"].clear()
        s_.update(ph=0.0, n=0, slam=0.0)
    raging = s.storm > 0.6 and s.drive > 0.5 and s.drops > 0
    # 0 hops post to post, 1 all four, 2 against itself, 3 sideways
    if raging:
        mode = 1 + int(s.since // 16) % 3
    else:
        mode = 2 if s.scene % 4 == 3 and s.drive > 0.6 else 0

    # --- the hop: up and down once a beat, or slow and floating with no drums
    s_["ph"] += beats / s_["long"] * (alive > 0.05)
    hop = ear.beat and s_["ph"] > 0.72 or s_["ph"] > 1.12
    if s.drop or f.pad["land"].pressed:
        hop, s_["slam"], s_["n"] = True, 1.0, 15
        mode = 1
    landed = []
    if hop:
        s_["n"] += 1
        s_["ph"], s_["hit"] = 0.0, 1.0
        s_["long"] = 1.0 if s.drive > 0.5 else 4.0
        n = s_["n"]
        landed = {0: [n % 2, 2 + n % 2], 1: [0, 1, 2, 3], 2: [n % 2, 2 + n % 2], 3: []}[mode]
    ph, n = min(s_["ph"], 1.0), s_["n"]
    s_["hit"] *= np.exp(-beats / 0.5)
    s_["slam"] *= np.exp(-beats / 3.0)
    slam = s_["slam"]
    if h.note:
        s_["spin"] += 0.5
    s_["spun"] += (s_["spin"] - s_["spun"]) * (1 - np.exp(-beats / 0.2))
    climb = (n % 16) / 15 if mode < 2 else 0.75
    high = (0.45 + 1.0 * climb) * min(k["bounce"], 1.3)

    def spring(p, up):
        """Where its foot is and how long the coil is, at p from 0 (landing) to 1 (landing again)."""
        return up * 4 * p * (1 - p), REST * (1 - 0.62 * np.exp(-p / 0.13)) * (1 - 0.15 * np.exp(-(1 - p) / 0.08))

    foot, size, glow = np.full(9, 9.0), np.full(9, 1.0), np.zeros(9)
    shot = 1.0
    if s.togo < 8:
        # Squatting lower for seven beats, then out through the roof
        squat = 1 - np.clip((8 - s.togo) / 6, 0, 1)
        foot[:2] = -0.02
        size[:2] = 0.32 + 0.75 * squat + 0.03 * np.sin(np.pi * s.togo * 8) * (1 - squat)
        glow[:2] = 1.0
        if s.togo < 2.0:
            fly = 2.0 - s.togo
            foot[:2], size[:2] = 3.4 * fly ** 1.6, 0.35 + 1.6 * min(1.0, fly * 2)
        shot = 0.16 + 0.34 * squat
    elif mode == 0:
        up, long = spring(ph, high)
        # It goes up one post and comes down the next
        to = n % 2 if ph < 0.5 else 1 - n % 2
        foot[[to, 2 + to]], size[[to, 2 + to]], glow[[to, 2 + to]] = up, long, (1.0, 0.7)
    elif mode == 1:
        up, long = spring(ph, high)
        foot[:4], size[:4], glow[:4] = up, long, (1, 1, 0.7, 0.7)
    elif mode == 2:
        # Two at once, half a hop apart: one squashes as the other tops out
        for i, p in ((0, (ph + n % 2) / 2), (1, (ph + 1 - n % 2) / 2)):
            up, long = spring(p, 1.5)
            foot[[i, 2 + i]], size[[i, 2 + i]], glow[[i, 2 + i]] = up, long, (1.0, 0.7)
    else:
        # Sideways, wall to wall, the roof against the floor, with short stubs jumping on the posts
        up, long = spring(ph, 0.25)
        way = ph if n % 2 else 1 - ph
        squash = 1 - 0.6 * (np.exp(-ph / 0.13))
        size[4:8] = 1.25 * squash
        for i, w in ((4, way), (5, 1 - way), (6, 1 - way), (7, way)):
            foot[i] = w * (2.7 - size[i])
        glow[4:8] = (1, 1, 0.6, 0.6)
        foot[:4], size[:4], glow[:4] = 0.0, 0.75 * squash, 0.7

    # --- the floor: a skin of turquoise that dents and ripples. Its surface climbs the posts
    if landed:
        s_["dents"] = s_["dents"][-5:] + [[0.0, i, 1.0 + 1.6 * slam] for i in landed]
        if climb > 0.55 or slam > 0.5:
            s_["knocks"] = s_["knocks"][-5:] + [[-0.3 + 0.3 * (slam > 0.5), i, 1.0] for i in landed]
    low, top = s_["low"], s_["high"]
    level = np.full(len(low), -1.0 + 0.10 * ear.rumble, np.float32)
    crest = np.zeros(len(low), np.float32)
    for d in s_["dents"]:
        d[0] += beats
        gap = s_["low_gaps"][d[1]]
        wave = np.clip(1 - np.abs(gap - 2.3 * d[0]) / 0.38, 0, 1) * float(np.exp(-d[0] / 1.1) * d[2])
        level += 0.62 * wave - np.clip(1.4 - gap / 0.55, 0, 1) * float(0.75 * np.exp(-d[0] / 0.45))
        crest = np.maximum(crest, wave)
    s_["dents"] = [d for d in s_["dents"] if d[0] < 3.0]
    water = np.clip((level - y[low]) * 18, 0, 1) * (s_["lane"][low] < 0.64 + crest)
    body = c["deep"] + (c["floor"] - c["deep"]) * np.clip(0.30 + crest, 0, 1)[:, None]
    rgb[low] += body * (water * (0.68 + 0.6 * crest) * near[low] * k["floor"] * alive)[:, None]
    # --- the roof rings where a head knocks it
    ring = np.zeros(len(top), np.float32)
    for d in s_["knocks"]:
        d[0] += beats
        if d[0] > 0:
            wave = np.clip(1.4 - np.abs(s_["high_gaps"][d[1]] - 1.7 * d[0]) / 0.24, 0, 1)
            ring = np.maximum(ring, wave * float(np.exp(-d[0] / 1.3)))
    s_["knocks"] = [d for d in s_["knocks"] if d[0] < 3]
    lath = (s_["lane"][top] < 0.35) * (0.30 + 0.6 * ear.crack) * s.drive   # and a few laths rattle on the snare
    rgb[top] += (c["hot"] * (ring * (0.8 + 0.4 * slam))[:, None] + c["floor"] * lath[:, None]) * (near[top] * alive)[:, None]
    rgb *= s.light * shot

    # --- the coil. Five turns however long it is, so it packs tight as it lands
    on = np.flatnonzero(glow[bar] > 0)
    b = bar[on]
    here, long = s_["along"][on] - BASE - foot[b], size[b]
    v = here / long
    g = glow[b] * (alive * s.hero_light)
    turn = (v * 5 + s_["ang"][on] - s_["spun"]) % 1.0
    inside = (v > 0) & (v < 1)
    wound = inside & (turn < 0.60 + 0.25 * slam)
    note = 0.45 * h.level * np.exp(-h.since / (0.5 * s.span))
    tone = c["coil"] + (c["hot"] - c["coil"]) * np.clip(1.0 - long / REST + note, 0, 1)[:, None]
    tip = (np.abs(here) < 0.07) | (v >= 1) & (here < long + 0.17)
    trail = (v < 0) & (s_["lane"][on] < 0.45) & (b < 4)
    tone = np.where(tip[:, None], c["tip"], tone)
    amount = np.where(tip, 1.0, np.where(wound, 0.95 + 0.3 * s_["hit"], np.where(trail, 0.28, 0.0))) * g
    rgb[on] = rgb[on] * (1 - 0.9 * (inside | tip))[:, None] + tone * amount[:, None]   # black between the turns
    f.light("land", c["coil"], 0.3 + 0.7 * s_["hit"])
