"""A bowerbird showing off. Two walls of golden straw lean up the posts and arch in over the top,
rustling on every clap. A glossy indigo bird bounces along the floor to the beat, and round the front
of the bower lie the blue things he has found: a peg, a cap, a feather, a tile, a ring. Each chord
makes two of them swap places. He dances, he fetches, he fusses, and then she steps in, green, along
the top, copying his dance back to front while every blue thing swells and glows.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Jungle Love (Original Mix)", "artist": "", "bpm": 124.04, "seconds": 420}
SWATCHES = {"straw": "#ffb52e", "dry": "#b85a10", "bird": "#7a10ff", "sheen": "#ff8cf0",
            "blue": "#0a4dff", "ice": "#6fd0ff", "she": "#58e020"}
#        peg   cap   feather tile  ring  peg
WIDE = (0.07, 0.15, 0.26, 0.13, 0.17, 0.07)


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    # Once round a face: 0-1 the floor, 1-2 up the right, 2-3 back along the top, 3-4 down the left
    q = np.where(np.abs(y) >= np.abs(x), np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)) % 4
    front, back = z > 0.7, z < -0.7
    side = ~front & ~back
    # How far up the wall and in over the top each light is: floor 0, top corner 1, middle 1.5
    climb = np.where((np.abs(y) > 0.7) & (y > 0), 1 + (1 - np.abs(x)) / 2, (y + 1) / 2)
    climb = np.where((y < -0.7) & (np.abs(x) < 0.7), -1.0, climb)
    slant = climb * 6.5 + 1.6 * np.where(np.abs(x) > 0.9, 1, 0) + 1.1 * z + 0.6 * p.lane
    return {"score": Score(), "hero": Hero("stab", 330, 1500), "q": q.astype(np.float32),
            "front": np.flatnonzero(front), "back": np.flatnonzero(back),
            "lane": np.flatnonzero(side & (y < -0.7)), "z": z,
            "climb": climb[front].astype(np.float32), "slant": slant[front].astype(np.float32),
            "slot": np.array([1.0, 3.0, 2.5, 1.5, 3.5, 2.0]), "at": np.array([1.0, 3.0, 2.5, 1.5, 3.5, 2.0]),
            "pop": np.zeros(6), "rng": cube.rng, "bird": 0.5, "goal": 0.5, "hop": 9.0, "face": 1.0,
            "rustle": 9.0, "sway": 0.0, "she": 0.0, "turn": 0, "wall": 0.4, "march": 0.0, "glow": 0.0}


def _gap(q, at):
    return (q - at + 2) % 4 - 2


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["pop"][:] = 0
        st["at"][:] = st["slot"]
        st.update(hop=9.0, rustle=9.0, she=0.0, glow=0.0)
    ease = lambda n: float(1 - np.exp(-beats / n))
    alive = min(1.0, 3 * f.energy)
    level = float(h.level)
    busy = max(s.drive, s.storm)
    # dance, fetch, fuss, she steps in. The drop goes straight to her.
    scene = (3, 0, 1, 2)[s.scene % 4] if s.drops else 0
    st["she"] += ((scene == 3 and busy > 0.4) - st["she"]) * ease(0.6)
    she = st["she"]

    # --- the straw ----------------------------------------------------------------
    st["wall"] += ((0.75 + 0.8 * busy) - st["wall"]) * ease(3.0)
    st["rustle"] += beats
    if ear.snap and st["rustle"] > 0.7:
        st["rustle"] = 0.0
    st["sway"] += beats * (0.10 + 0.5 * ear.rumble * busy) * st["face"]
    climb = st["climb"]
    stalk = (st["slant"] + st["sway"]) % 1.0
    straw = (stalk < 0.38) * (climb > 0.02) * (climb < st["wall"])
    wave = np.clip(1 - np.abs(climb - 1.7 * st["rustle"]) / 0.24, 0, 1) * (stalk < 0.62) * busy
    dim = (0.62 + 0.25 * ear.rumble) * (1 - 0.35 * she) * (0.35 + 0.65 * alive)
    bower = c["dry"] * (straw * dim * np.clip(1.4 - climb, 0.3, 1))[:, None]
    bower += c["straw"] * (straw * dim * np.clip(climb, 0, 1) * 0.85 + 0.95 * wave)[:, None]

    # --- a path of pegs comes to the front along the floor, a step a beat -------------
    if ear.beat and busy > 0.4:
        st["march"] += 1
    lane = st["lane"]
    row = (st["z"][lane] * 2.0 - 0.5 * (st["march"] + min(1.0, st["hop"] * 3) - 1)) % 1.0
    rgb[lane] += c["blue"] * ((row < 0.36) * busy * (0.55 + 0.45 * ear.thump))[:, None]

    # --- the bird -------------------------------------------------------------------
    st["hop"] += beats
    if ear.beat and busy > 0.3:
        st["turn"] += 1
        st["hop"], n = 0.0, st["turn"]
        if scene == 1:    # fetches: right round the bower, a leap a beat
            st["goal"] = st["bird"] + 0.5 * st["face"]
            if n % 16 == 0:
                st["face"] *= -1
        elif scene == 2:  # fusses: short nervous steps, then a dash
            st["goal"] = (0.25, 0.4, 0.25, 0.95, 0.75, 0.6, 0.75, 0.05)[n % 8]
        else:             # dances: side to side, wide and wider
            wide = 0.36 if n % 8 < 4 else 0.62
            st["goal"] = 0.5 + wide * (1 if n % 2 else -1)
            st["face"] = 1.0 if n % 2 else -1.0
    st["bird"] = (st["bird"] + _gap(st["goal"], st["bird"]) * ease(0.16)) % 4
    front, back = st["front"], st["back"]
    q = st["q"][front]
    out = np.zeros((len(front), 3), np.float32)
    fan = float(0.24 + 0.20 * np.exp(-st["hop"] / 0.45) * busy)  # his wings go out as he lands
    for hue, tip, at, on in ((c["bird"], c["sheen"], st["bird"], 1.0),
                             (c["she"], c["straw"], (3.0 - st["bird"]) % 4, she)):
        if on < 0.02:
            continue
        g = _gap(q, at)
        d = np.abs(g)
        body = d < fan
        feather = (d * 26 % 1.0 < 0.72) | (d < 0.10)
        shine = np.clip(1 - np.abs(d - fan * 0.8) / 0.07, 0, 1)
        out *= (1 - 0.95 * body * on)[:, None]
        out_add = hue * (body * feather * 0.95)[:, None] + tip * (0.7 * shine * body + (d < 0.055))[:, None]
        # it hides the straw behind it
        bower *= (1 - body * on)[:, None]
        out += out_add * (on * (0.35 + 0.65 * alive))

    # --- the blue things ----------------------------------------------------------------
    pop, slot, at = st["pop"], st["slot"], st["at"]
    if h.note and busy > 0.2 or ear.beat and ear.beats % 4 == 0 and busy > 0.4:
        i, j = st["rng"].choice(6 if scene > 1 else 3, 2, replace=False)
        slot[i], slot[j] = slot[j], slot[i]
        pop[[i, j]] = 1.0
    if ear.kick and busy > 0.4:
        pop[ear.beats % 2::2] = np.maximum(pop[ear.beats % 2::2], 0.7)
    pop *= np.exp(-beats / 0.6)
    at += _gap(slot, at) * ease(0.22)
    at %= 4
    st["glow"] += (she - st["glow"]) * ease(1.0)
    blue = np.zeros(len(front), np.float32)
    ice = np.zeros(len(front), np.float32)
    count = (3, 4, 6, 6)[scene] if s.drops else 3
    for i in range(count):
        swell = float(pop[i])
        w = WIDE[i] * (1 + 0.5 * swell + 0.4 * st["glow"])
        g = _gap(q, float(at[i]))
        d = np.abs(g)
        there = d < w
        if i == 2:      # a feather, tapering, with barbs
            shape = there * (0.25 + 0.75 * (g / w + 1) / 2) * ((g * 22) % 1.0 < 0.7)
        elif i == 3:    # a tile, two bars
            shape = there * (d > 0.3 * w)
        elif i == 4:    # a ring, hollow
            shape = there * (d > 0.62 * w)
        else:           # a peg or a cap
            shape = there * 1.0
        blue = np.maximum(blue, shape * (0.8 + 0.4 * swell))
        ice = np.maximum(ice, shape * (0.55 * max(0.0, swell - 0.35) + 0.30 * st["glow"]))
    seen = blue > 0.01
    bower *= (1 - 0.95 * seen)[:, None]
    out *= (1 - 0.7 * seen)[:, None]
    out += (c["blue"] * blue[:, None] + c["ice"] * (ice * (0.5 + 0.5 * level))[:, None]) * (0.35 + 0.65 * alive)
    rgb *= s.light
    rgb[front] += bower * s.light + out * s.hero_light
    # and at the back of the bower, a faint copy of the biggest three
    if st["glow"] > 0.05:
        far = np.zeros(len(back), np.float32)
        for i in (1, 2, 4):
            far = np.maximum(far, np.abs(_gap(st["q"][back], at[i])) < WIDE[i])
        rgb[back] += c["blue"] * (far * 0.6 * st["glow"] * s.light)[:, None]
