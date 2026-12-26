"""One flat slate-pink pebble skimming across a still lilac floor. It touches down in the middle of each
floor edge and is at the top of its hop as it goes by a post, so you see it land, climb, land, climb, each
hop a little lower than the last, and every touch leaves a hard thin ring that keeps on widening over the
water. The singer sets how brightly the pebble burns. In a breakdown it has all but stopped: it lies
in one place, sinking, with a slow ring for every note.
Just as it should go under, the drop lifts the water beneath it. The lilac surface climbs up the posts and
the pebble skips on up with it, along the roof and down the other side, and every touch opens a ring on
whatever it hit. In the second drop a second pebble goes the other way round, and where the two sets of
rings cross, the water flashes white."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Carry Me On", "artist": "Brookes Brothers/Chrom3", "bpm": 175.0, "seconds": 249}
SWATCHES = {"pebble": "#ff6f80", "lilac": "#9a62ff", "still": "#3a1f8c", "white": "#fbeaff"}
KNOBS = {"rings": Knob(1.0, 0.3, 1.4), "stone": Knob(1.0, 0.3, 1.4)}
PADS = {"skip": Pad("fire", "pebble"), "lift": Pad("hold", "lilac")}
E = 1.2
FLOOR = np.array([[E, -E, 0], [E, -E, E], [0, -E, E], [-E, -E, E], [-E, -E, 0], [-E, -E, -E], [0, -E, -E], [E, -E, -E]])
# Up a post, over the roof, down the far one and home along the floor
OVER = np.array([[E, -E, E], [E, 0, E], [E, E, E], [0, E, E], [-E, E, E], [-E, E, 0], [-E, E, -E], [-E, 0, -E],
                 [-E, -E, -E], [0, -E, -E], [E, -E, -E], [E, -E, 0]])
MAX = 6  # rings alive at once


def setup(cube):
    p = cube.xyz.astype(np.float32)
    return {"hero": Hero("voice", 350, 1200), "score": Score(), "at": Place(cube), "p": p, "pp": np.square(p).sum(axis=1), "floor": p[:, 1] < -0.95,
            "go": 0.0, "hop": 0, "high": 1.0, "rings": [], "splash": 0.0, "level": -1.3, "act": 0, "gone": 999.0,
            "leap": 0.0, "trail": [], "sunk": 0.0, "wait": 0.0, "up": 0.0}


def _ring(st, where, wide=1.0):
    st["rings"] = st["rings"][-(MAX - 1):] + [[np.asarray(where, np.float32), 0.0, wide]]


def _place(stops, step, part, high):
    """The stone part of the way from one stop to the next. Off the floor it follows the frame."""
    a, b = stops[step % len(stops)], stops[(step + 1) % len(stops)]
    return a + (b - a) * part


def render(f, rgb):
    st, c, p = f.state, f.colour, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    ease = lambda n: 1 - np.exp(-beats / n)
    if f.discontinuity:
        st["rings"], st["trail"], st["act"], st["gone"] = [], [], 0, 999.0
    st["gone"] += beats
    if s.drop and (st["gone"] > 100 or not st["act"]):  # a fill inside a chorus isn't a second drop
        st["act"], st["gone"] = st["act"] + 1, 0.0
    storm = max(s.storm if s.since < 900 else 0.0, float(f.pad["lift"].held))
    lifted = storm > 0.5
    if s.drop:
        st["hop"], st["go"], st["rings"], st["trail"], st["level"], st["sunk"] = 0, 0.0, [], [], -1.35, 0.0
        for k in range(2):  # the whole floor opens under it
            _ring(st, OVER[0], 1.5 + k)
            st["rings"][-1][1] = -0.5 * k
    st["up"] += (lifted - st["up"]) * (1.0 if s.drop else ease(2.0))

    # --- where the stone is. A hop takes two beats, or one and a half feet higher up ------------------
    rest = s.calm > 14 and not lifted and f.energy > 0.03
    st["sunk"] += (float(rest) - st["sunk"]) * ease(10.0 if rest else 1.0)
    stops = OVER if lifted else FLOOR
    if not rest and f.energy > 0.02 or f.pad["skip"].pressed:
        st["go"] += beats / (1.0 if lifted else 2.0)
    touched = False
    while st["go"] >= 1:
        st["go"] -= 1
        st["hop"] += 1
        touched = lifted or st["hop"] % 2 == 0
        if touched and not lifted:
            st["high"] = 1.0 if st["high"] < 0.32 else st["high"] * 0.83
    n = len(stops)
    step, part = st["hop"], st["go"]
    if lifted:  # it bites into each touch and flies between them
        ease_in = part * part * (3 - 2 * part)
        stone = _place(stops, step, ease_in, 1.0)
    else:
        # Even stops are touches, odd ones are posts, where it's at the top of its hop
        stone = _place(stops, step, part, 1.0).copy()
        air = np.sin(np.pi / 2 * (part if step % 2 == 0 else 1 - part))
        stone[1] = -E + 1.9 * st["high"] * air * (1 - st["sunk"]) - 0.1 * st["sunk"]
    if touched:
        st["splash"] = 1.0
        _ring(st, stops[step % n], 1.0)
    st["wait"] -= beats
    if rest and h.note and st["wait"] < 0:
        st["wait"] = 2.0
        _ring(st, stone, 0.8)
    st["splash"] *= np.exp(-beats / 0.5)

    # --- the water: a thin still line, which the drop lifts ------------------------------------------
    top = 1.15 if s.scene % 2 else 0.1
    st["level"] += ((top if lifted else -1.3) - st["level"]) * ease(1.6 if lifted else 3.0)
    level = st["level"] + 0.10 * ear.thump * st["up"]
    skin = np.clip(1.5 - np.abs(p[:, 1] - level) / 0.07, 0, 1)
    rgb += c["lilac"] * (skin * st["up"] * (0.80 + 0.40 * ear.rumble))[:, None]
    calm = st["floor"] & (np.abs(p[:, 1] + 1.3) < 0.05)
    rgb += c["still"] * (calm * (0.34 + 0.25 * ear.rumble) * (1 - 0.6 * st["up"]))[:, None]

    # --- the rings, each a hard line that goes on widening -----------------------------------------
    water = np.zeros(len(p), np.float32)
    if st["rings"]:  # from every light to the middle of every ring, in one go
        mid = np.stack([r[0] for r in st["rings"]]).astype(np.float32)
        gaps = np.sqrt(np.maximum(st["pp"] - 2 * (mid @ p.T) + np.square(mid).sum(axis=1)[:, None], 0))
    for j, ring in enumerate(st["rings"]):
        ring[1] += beats / (2.4 if lifted else 4.0)
        if ring[1] <= 0:
            continue
        far = gaps[j]
        size, fade = 0.15 + ring[1] * 1.25, np.clip(1.25 - ring[1] / (2.1 * ring[2]), 0, 1)
        thin = 0.055 + 0.03 * ring[1]
        line = np.clip(1.6 - np.abs(far - size) / thin, 0, 1)
        if ring[1] > 0.45:  # and a fainter one inside it
            line = np.maximum(line, 0.45 * np.clip(1.6 - np.abs(far - size * 0.62) / thin, 0, 1))
        water += line * fade
    st["rings"] = [r for r in st["rings"] if r[1] < 2.4 * r[2]]
    if not lifted:
        water *= np.where(st["floor"], 1.0, 0.12)
    k = f.knob["rings"] * (0.85 + 0.25 * ear.air + 0.30 * st["up"])
    rgb += c["lilac"] * (np.minimum(water, 1.0) * k)[:, None]
    if st["act"] >= 2:
        rgb += c["white"] * (np.clip(water - 1.05, 0, 0.9) * st["up"])[:, None]
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the pebble ------------------------------------------------------------------------------
    st["trail"] = (st["trail"] + [stone])[-9:]
    stones = [(st["trail"][0], 0.35)] * (not rest) + [(stone, 1.0)]
    if st["act"] >= 2 and lifted:  # the other one goes round the other way
        other = _place(stops, -step - 1 + n * 1000, 1 - (part * part * (3 - 2 * part)), 1.0)
        stones.append((other, 0.9))
        if touched:
            _ring(st, stops[(-step) % n], 1.0)
    burn = (0.72 + 0.35 * h.level) * f.knob["stone"] * s.hero_light * (1 - 0.45 * st["sunk"])
    for where, k in stones:
        d = (p - np.asarray(where, np.float32)) * np.float32([1.0, 1.35, 1.0])  # flat, like a pebble
        far = np.sqrt(np.einsum("ij,ij->i", d, d))
        idx = np.flatnonzero(far < 0.7)
        disc = np.clip((0.41 + 0.07 * st["splash"] + 0.09 * st["up"] - far[idx]) * 14, 0, 1)
        rgb[idx] *= (1 - disc * k)[:, None]
        hot = np.clip((0.20 - far[idx]) * 8, 0, 1) * st["splash"]
        rgb[idx] += c["pebble"] * (disc * k * burn)[:, None] + c["white"] * (hot * k * burn * 0.6)[:, None]
    f.light("skip", c["pebble"], 0.3 + 0.7 * st["splash"])
