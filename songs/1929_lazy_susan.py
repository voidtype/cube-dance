"""A lazy Susan at a family banquet: a level disc of red lacquer with a gold rim, its edge running round the
frame, and one jade dish that is always sent away and always comes back to the front corner, where it pauses
and is served down the front post. The voice opens the jade dish and sends rings out along the rim.

The other dishes arrive one at a time. The drop spins the table far too hard: they slide off at the corners,
fall down the posts and smash along the floor, and only the jade one is still riding when the table slows.
Later spins go the other way, or turn the whole table over so the dishes fly up, or set two tables turning
against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Coming Back (Original Mix)", "artist": "MANT", "bpm": 125, "seconds": 340}
SWATCHES = {"lacquer": "#c4060c", "gold": "#ffb02e", "jade": "#12e88a", "pale": "#c9ffe2",
            "plum": "#a01cff", "china": "#5aa0ff", "orange": "#ff6a00", "lychee": "#ff5f9c", "rice": "#fff1d6"}
KNOBS = {"table": Knob(1.0, 0.2, 1.4), "dishes": Knob(1.0, 0, 1.4)}
PADS = {"serve": Pad("fire", "jade")}

FRONT = 0.125                                  # the front corner, in turns round the cube
PLATES = ("china", "orange", "plum", "rice", "lychee")
LEAVE = 1.6 + 1.3 * np.arange(5)               # beats into the spin when each dish goes over the rim
RETURN = 19.0 + 2.0 * np.arange(5)             # and when a new one is put down in its place
BINS = 1024                                    # the rim is drawn as a strip this long, then wrapped round
RIM = ((np.arange(BINS) + 0.5) / BINS).astype(np.float32)
FALL = 1.6                                     # beats from the table to the floor


def setup(cube):
    p = Place(cube)
    y = cube.xyz[:, 1]
    corner = (p.around - FRONT + 0.125) % 1.0 * 4
    rings = []
    for level in (y > 0.90, y < -0.90):
        idx = np.flatnonzero(level)
        high = np.abs(y[idx])
        band = np.where(high > 1.15, 0, np.where(high < 1.0, 1, 2))     # lacquer, gold rim, between
        rings.append((idx, band * BINS + (p.around[idx] * BINS).astype(int) % BINS, p.grain[idx] > 0.80))
    return {"hero": Hero("voice", 250, 1400), "score": Score(), "at": p, "y": y.copy(),
            "ring": rings, "strip": np.zeros((2, 3, BINS, 3), np.float32), "bits": np.zeros((2, BINS, 3), np.float32),
            "posts": [np.flatnonzero((corner.astype(int) == i) & (np.abs(p.x) > 0.66) & (np.abs(p.z) > 0.66)) for i in range(4)],
            "beat": 0.0, "turn": 0.0, "base": 0.0, "storm": 0.0, "rings": [], "serve": 9.0, "many": 0.0, "first": 0}


def gap(a, b):
    """Turns between two places on the rim, -0.5 to 0.5."""
    return (a - b + 0.5) % 1.0 - 0.5


def spun(b):
    """Turns since the shove: three extra ones, nearly all of them at the start."""
    return b / 8 + 3 * (1 - np.exp(-b / 5.0))


def linger(turn):
    """The table is slowest when the jade dish is at the front."""
    return turn - 0.085 * np.sin(2 * np.pi * turn)


def block(d, half, soft=0.006):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, k, c, a, dt = f.state, f.knob, f.colour, f.audio, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, span, p, y = s.ear, s.span, st["at"], st["y"]
    alive = min(1.0, 3 * f.energy)
    beats = dt / span
    if f.discontinuity:
        st["rings"], st["storm"], st["serve"], st["many"] = [], 0.0, 9.0, 0.0
    st["beat"] += beats
    st["beat"] += 0.15 * ((a.beat - st["beat"] + 0.5) % 1.0 - 0.5)
    # With no deck to say so, a song that opens on a full beat isn't a drop: let the table turn gently first
    busy = s.storm > 0.5 and (s.drops > 0 or s.opened > 96)
    was = st["storm"] > 0.5
    st["storm"] = 1.0 if s.drop else st["storm"] + (busy - st["storm"]) * (1 - np.exp(-beats / 1.5))
    fast = st["storm"] > 0.5
    if s.drop or fast and not was:
        st["beat"], st["first"] = 0.0, max(0, s.drops - 1)
        st["base"] = float(np.round(st["turn"]))
    beat = max(0.0, st["beat"])
    b, lap = beat % 32, int(beat // 32)
    kind = (lap + st["first"]) % 4 if fast else 0       # top, upside down, top the other way, two tables
    way = -1 if kind == 2 else 1

    # --- how far round the table is ---------------------------------------------------
    if fast:
        turn = way * linger(spun(b))
        rush = float(np.exp(-b / 5.0))
        st["turn"] = st["base"] + turn
    else:
        st["turn"] += beats / (8 if s.drive > 0.5 else 16)
        turn, rush = linger(st["turn"]), 0.0
    st["many"] += (min(5.0, s.opened / 16 if not s.drops else 5.0) * (s.drive > 0.5) - st["many"]) * (1 - np.exp(-beats / 1.5))
    st["serve"] = 0.0 if f.pad["serve"].pressed else st["serve"] + beats

    if h.note:
        st["rings"] = st["rings"][-3:] + [[0.0, FRONT + turn]]
    for r in st["rings"]:
        r[0] += beats
    st["rings"] = [r for r in st["rings"] if r[0] < 1.6]

    tables = ((0, 1),) if kind in (0, 2) else ((1, 1),) if kind == 1 else ((0, 1), (1, -1))
    calm = 1 - s.drive
    strip, bits = st["strip"], st["bits"]               # each ring: its bands by place, and broken pieces
    strip[:], bits[:] = 0.0, 0.0
    at, smashed = RIM, False
    for level, sense in tables:
        ring = strip[level]
        spin = sense * turn
        # --- the lacquer: four inlays that turn with it, and a thin gold rim ---------------
        inlay = ((at - spin) * 4 % 1.0) < 0.72
        shine = (0.42 + 0.16 * ear.thump) * (1 - 0.55 * calm) + 0.60 * rush + 0.12 * fast
        ring[0] += c["lacquer"] * ((inlay * (1 - 0.6 * rush) + 0.6 * rush) * shine * k["table"] * alive)[:, None]
        rim = block(gap(at * 2, spin * 2 + 0.3), 0.10 + 0.40 * rush, 0.02)
        ring[1] += c["gold"] * (rim * (0.22 + 0.85 * rush + 0.35 * ear.thump * s.drive) * k["table"] * alive)[:, None]

        ring[2] += c["lacquer"] * (0.9 * rush * k["table"] * alive)
        if fast and b < 2.5:                            # the shove throws the gold rim off, down all four posts
            for post in st["posts"]:
                yy = y[post] if level == 0 else -y[post]
                head = 1.3 - 2.6 * b / 2.0
                hoop = np.clip((yy - head) / 0.03, 0, 1) * np.clip(1 - (yy - head) / 0.75, 0, 1)
                rgb[post] += c["gold"] * (hoop * 1.2 * k["table"] * alive)[:, None]

        # --- the other dishes --------------------------------------------------------------
        for i, name in enumerate(PLATES):
            place = FRONT + spin + sense * (i + 1) / 6
            here = float(np.clip(st["many"] - i, 0, 1))
            if fast:
                here = float(b < LEAVE[i]) if b < RETURN[i] else 1.0
                fresh = np.exp(-max(0.0, b - RETURN[i]) / 0.6) if b >= RETURN[i] else 0.0
            else:
                fresh = 0.0
            if here > 0.02:
                spot = block(gap(at, place), 0.020 + 0.012 * rush)
                ring *= (1 - spot * here)[:, None]
                ring += c[name] * (spot * here * (0.62 + 0.38 * fresh + 0.2 * ear.thump) * k["dishes"] * alive)[:, None]
            gone = b - LEAVE[i]
            if not fast or gone < 0 or gone > FALL + 3.0:
                continue
            # Over the rim at the nearest corner, down the post, and in pieces along the floor
            off = sense * way * linger(spun(LEAVE[i])) + sense * (i + 1) / 6
            q = int(np.round(off * 4)) % 4
            up = 1 if level == 0 else -1
            if gone < FALL:
                post = st["posts"][q]
                yy = up * y[post]
                head = 1.3 - 2.6 * (gone / FALL) ** 2
                tail = 0.20 + 0.75 * gone / FALL
                body = np.clip((yy - head + 0.16) / 0.03, 0, 1) * np.clip((head + tail - yy) / tail, 0, 1) ** 1.5
                rgb[post] += c[name] * (body * 1.25 * k["dishes"] * alive)[:, None]
            else:
                t = gone - FALL
                far = np.abs(gap(RIM, FRONT + q / 4))
                edge = 0.17 * (1 - np.exp(-t / 0.6))
                fade = np.exp(-t / 1.1) * 1.6 * k["dishes"] * alive
                strip[1 - level] += c[name] * (np.clip(1.3 - np.abs(far - edge) / 0.022, 0, 1) * fade)[:, None]
                bits[1 - level] += c[name] * ((far < edge) * fade)[:, None]
                smashed = True

    rgb *= s.light
    strip *= s.light
    bits *= s.light

    # --- the jade dish ------------------------------------------------------------------
    voice = h.level * h.shine
    for level, sense in tables:
        ring = strip[level]
        place = FRONT + sense * turn
        for age, _ in st["rings"]:                  # the voice runs out along the rim, both ways
            far = np.abs(gap(at, place))
            wave = block(far - 0.05 - 0.26 * age, 0.010) * np.exp(-age / 0.7)
            ring += c["jade"] * (wave * 0.75 * alive * s.hero_light)[:, None]
        d = gap(at, place)
        trail = np.clip(1 - np.maximum(0, -d * way * sense) / (0.02 + 0.30 * rush), 0, 1) ** 2 * (d * way * sense < 0) * rush
        wide = 0.034 + 0.030 * voice
        dish = block(d, wide)
        lid = block(d, 0.45 * wide)
        ring *= (1 - dish)[:, None]
        ring += (c["jade"] * (1 - lid)[:, None] + c["pale"] * lid[:, None]) * (dish * (0.80 + 0.45 * voice) * alive * s.hero_light)[:, None]
        ring += c["jade"] * (trail * 0.8 * alive * s.hero_light)[:, None]

        # Back at the front: it's served, down the front post
        near = float(np.clip(1.5 - abs(gap(sense * turn, 0.0)) / 0.050, 0, 1)) * (1 - rush)
        near = max(near, float(np.exp(-st["serve"] / 1.5)))
        if near > 0.01:
            post = st["posts"][0]
            yy = y[post] if level == 0 else -y[post]
            reach = 1.3 - 2.55 * near
            pour = np.clip((yy - reach) / 0.03, 0, 1) * (np.abs(p.x[post] - p.z[post]) < 0.33)
            tip = np.clip(1.4 - np.abs(yy - reach) / 0.10, 0, 1)
            rgb[post] += c["jade"] * (pour * (0.55 + 0.45 * voice) * alive * s.hero_light)[:, None]
            rgb[post] += c["pale"] * (tip * near * 0.8 * alive * s.hero_light)[:, None]
    for (idx, where, broken), ring, some in zip(st["ring"], strip, bits):
        rgb[idx] += ring.reshape(-1, 3)[where]
        if smashed:
            rgb[idx[broken]] += some[where[broken] % BINS]
    f.light("serve", c["jade"], 0.3 + 0.7 * voice)
