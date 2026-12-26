"""An old iron bedstead that picks up a radio station nobody will admit to. The strips of the truss are its strings:
every length of light is a standing wave, swinging from the outer line to the inner one and back, with dark points in
between that never move. The two brass knobs on the front top corners hum tangerine, ring inside ring, when a voice
comes through. Every four beats somebody touches a knob: a needle jumps along the front floor rail and the wave breaks
into a different number of pieces.

First the bedposts sing, then the gutter along the top, then the pipes at the back. Before a drop a hand grips the iron
and it all shrinks to one quivering point. At the drop the whole house has found the same station: one great wave, floor
to roof, thrown from side to side by every kick.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Unknown FM", "artist": "Mat Zo", "bpm": 124.0, "seconds": 418}
SWATCHES = {"wire": "#12e0c8", "deep": "#0670a0", "brass": "#ff7a14", "spark": "#d8fff4"}
STATIONS = (3, 5, 2, 4, 6, 3, 1, 5)  # how many pieces the wave is in


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post, rail = np.minimum(np.abs(x), np.abs(z)) > 0.93, np.abs(y) > 0.93
    # each light sits on an outer or an inner line of its own piece of truss
    wide = np.where(np.abs(y) < 0.94, np.abs(x), np.abs(y))
    along = np.where(np.abs(y) < 0.94, y, np.where(np.abs(x) < 0.94, x, z))
    both = post & rail  # the corner pieces
    along = np.where(both, y, along)
    knobs = np.min([np.linalg.norm(cube.xyz - cube.corner_xyz[i], axis=1) for i in (3, 7)], axis=0)
    top, front = y > 0.93, z > 0.93
    # when each part of the house joins in: bedposts, the front rails, the gutter, the pipes
    joins = np.where(front & post, 0, np.where(front, 1, np.where(top, 2, 3)))
    return {
        "hero": Hero("voice", 350, 1000), "score": Score(), "at": Place(cube),
        "side": np.where(wide > 1.17, 1.0, -1.0).astype(np.float32),
        "along": (along / 2.7 + 0.5).astype(np.float32), "y01": (y / 2.7 + 0.5).astype(np.float32),
        "x": x, "knobs": knobs.astype(np.float32), "joins": joins, "front": np.where(front, 1.0, 0.62).astype(np.float32),
        "dial": front & (y < -0.93), "hand": np.sign(x).astype(np.float32),
        "swing": 1.0, "side_now": 1.0, "pluck": 0.0, "hum": 0.0, "touch": 9.0, "beat": 0, "at_dial": 0.0, "station": 0,
        "many": np.zeros(4), "tall": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(pluck=0.0, touch=9.0, tall=0.0, many=np.zeros(4))
    alive = min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    st["hum"] = (st["hum"] + 1.0 * beats * way) % 1.0
    st["touch"] += beats
    st["pluck"] *= np.exp(-beats / 0.55)
    if ear.beat:
        st["beat"] += 1
        st["side_now"] = -st["side_now"]
        st["pluck"] = 1.0
        if st["beat"] % 4 == 0 or s.drop:
            st["station"] = (st["station"] + 1) % len(STATIONS)
            st["touch"] = 0.0
    # every kick throws the strings across to the other line, and there they shiver until the next
    st["swing"] += (st["side_now"] - st["swing"]) * (1 - np.exp(-beats / 0.06))
    grip = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0
    big = float(np.clip((s.storm - 0.6) / 0.2, 0, 1)) * (1 - grip)
    st["tall"] += (big - st["tall"]) * (1 - np.exp(-beats / (0.05 if big > st["tall"] else 1.0)))
    tall, loud = st["tall"], s.drive * (1 - grip)

    # --- who has joined in
    act = 3 if s.drops else min(3, s.opened // 32)
    want = np.array([1.0, 0.35 + 0.65 * (act >= 1), float(act >= 1), float(act >= 2)])
    want = np.maximum(want * (0.25 + 0.75 * loud), tall)
    if loud < 0.4 and tall < 0.3:
        want = np.array([1.0, 0.8, 0.3, 0.45]) * (0.6 if s.drops or s.opened > 8 else 0.4)
    st["many"] += (want - st["many"]) * (1 - np.exp(-beats / (0.08 if s.since < 2 else 0.8)))
    here = st["many"][st["joins"]] * st["front"]

    # --- the wave: which line is lit says which way the string is bent just now
    pieces = STATIONS[st["station"]]
    was = STATIONS[(st["station"] - 1) % len(STATIONS)]
    small = np.sin(np.pi * (pieces if st["touch"] > 0.12 else was) * st["along"])
    if tall > 0.02:  # one station for the whole house, floor to roof
        parts = (2, 3, 1, 4)[s.scene % 4]
        shape = np.sin(np.pi * parts * (st["along"] * 0.96 + 0.02))
        shape = np.sign(shape) * np.sqrt(np.abs(shape))
        if s.drops >= 2:  # left and right pull against each other
            shape = shape * st["hand"]
        if s.drops >= 3 and s.scene % 2:
            shape = np.sin(np.pi * parts * st["y01"] + 1.5 * st["x"] + 0.4 * np.pi * s.since)
        small = small + (shape - small) * tall
    bend = small * st["swing"] * (1 + 0.12 * np.sin(4 * np.pi * st["hum"]))
    size = (0.55 + 0.45 * max(st["pluck"] * loud, 0.6 * ear.rumble)) * (1 - 0.65 * grip)
    pull = bend * st["side"] * size
    lit = np.clip((pull - 0.16) * 9, 0, 1) * here * alive
    # a string at rest still shows where it is, faintly
    rest = (st["side"] > 0) * here * alive * (0.05 + 0.13 * tall * ear.rumble)
    rgb += c["deep"] * rest[:, None]
    warm = np.clip(np.abs(small) * 1.6 - 0.9, 0, 1) * tall * (s.drops >= 2) * 0.85
    tone = c["wire"] + (c["brass"] - c["wire"]) * warm[:, None]
    rgb += tone * (lit * (0.44 + 0.30 * st["pluck"] * loud + 0.30 * tall))[:, None]
    crest = np.clip((np.abs(small) - 0.86) * 9, 0, 1) * (lit > 0.3)
    rgb += c["spark"] * (crest * here * alive * (0.12 + 0.7 * st["pluck"] * loud))[:, None]
    if grip > 0:  # the hand closes: only what's near the knobs is left
        rgb *= np.clip((2.8 - 2.6 * grip - st["knobs"]) * 6, 0, 1)[:, None]

    # --- the dial: a needle on the front floor rail, with static either side of it on the backbeat
    goal = (-0.85, 0.35, -0.3, 0.8, 0.05, -0.6, 0.6, -0.1)[st["station"]]
    st["at_dial"] += (goal - st["at_dial"]) * (1 - np.exp(-beats / 0.12))
    off = np.abs(st["x"] - st["at_dial"])
    glow = st["dial"] * alive * (1 - grip)
    needle = np.clip((0.10 - off) * 30, 0, 1) * glow
    noise = np.clip((0.12 + 0.75 * ear.crack - off) * 14, 0, 1) * (np.sin(38 * st["x"]) > 0) * glow * ear.crack * loud
    rgb *= (1 - 0.9 * np.clip((0.28 - off) * 12, 0, 1) * st["dial"])[:, None]
    rgb += c["spark"] * (noise * 0.7)[:, None]
    rgb += c["brass"] * (needle * (0.7 + 0.4 * np.exp(-st["touch"] / 0.5)))[:, None]
    rgb *= s.light

    # --- the brass knobs, humming with the voice, ring inside ring
    voice = h.level * h.shine
    reach = 0.30 + 0.80 * voice + 0.12 * np.exp(-st["touch"] / 0.4)
    ball = np.clip((reach - st["knobs"]) * 16, 0, 1)
    rings = np.where(st["knobs"] < 0.26, 1.0, (np.cos(2 * np.pi * (st["knobs"] / 0.30 - st["hum"])) > -0.15) * 0.9)
    rgb *= (1 - 0.92 * ball)[:, None]
    rgb += c["brass"] * (ball * rings * alive * s.hero_light * (0.38 + 0.75 * voice))[:, None]
