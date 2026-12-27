"""A note goes round the class: do you like me, tick yes or no. Little squares of lined paper hop hand to hand
round the bottom of the cube, ducking a stern grey glare, while the front face is the page itself, an aqua box on
the left and a coral one on the right. A fat yellow pencil leans across the front, scribbles as she sings and can't
decide. The drop ticks YES: one huge lime stroke down the left post, along the floor, up the right post and out
through the back. Then the page is ticked again every bar, the kick filling the aqua box and the snare the coral.
From the second drop the ticks come from both sides, and the pages tear loose and hop along the top as well."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Say You Do (Kove Remix)", "artist": "Sigala, Imani, DJ Fresh", "bpm": 174, "seconds": 259}
SWATCHES = {"aqua": "#00d9d0", "coral": "#ff4a3d", "paper": "#fff2cf", "ruled": "#3d6bff", "pencil": "#ffc400",
            "rubber": "#ff7fb0", "tick": "#9dff00", "glare": "#7d8794"}
SIDE = 2.0          # one edge, in the units below (the cube is -1 to 1)
TICK = 2.5 * SIDE   # half a post down, a rail across, a post up
THROUGH = 4.5 * SIDE


def stroke(x, y, z):
    """How far along the tick each light is, 99 if it isn't on it: front face first, then out through the back."""
    u = np.full(len(x), 99.0, np.float32)
    front, wide = z > 0.74, 0.26
    for on, along in (
        ((x > 1 - wide) & (z < -1 + wide), 3.5 * SIDE + 1 - y),   # down the far post
        ((x > 1 - wide) & (y > 1 - wide), 2.5 * SIDE + 1 - z),    # back along the top
        (front & (x > 1 - wide), 1.5 * SIDE + 1 + y),             # the long stroke up
        (front & (y < -1 + wide), 0.5 * SIDE + 1 + x),            # along the floor
        (front & (x < -1 + wide) & (y < 0.02), -y),               # the short stroke down
    ):
        u[on] = np.maximum(along[on], 0)
    return u


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    face = np.where(z > 0.7, 1.0, 0.0)
    return {"hero": Hero("voice", 300, 1500), "score": Score(), "p": (x, y, z),
            "yes": ((x < -0.05) * face).astype(np.float32),
            "no": ((x > 0.05) * face).astype(np.float32),
            "rest": np.flatnonzero(z < 0.7),
            "face": face.astype(np.float32),
            "u": tuple(np.minimum(stroke(w * x, y, z), stroke(-w * x, y, -z)) for w in (1, -1)),
            "ink": np.zeros(cube.n, np.float32),
            "edge": np.abs(np.abs(x) - 1 + 0.10).astype(np.float32), "age": 99.0, "head": 0.0, "far": TICK, "way": 0,
            "hop": 0, "slide": 1.0, "lean": -0.5, "aim": -0.5, "scrib": 0.0, "roll": 0.0, "look": 0.0,
            "kick": 0.0, "snap": 0.0, "notes": 0}


def seat(k):
    """Eight places round the bottom: corners and the middles between them, from the front left."""
    ring = ((-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0))
    return np.array(ring[int(k) % 8], np.float32) * 0.88


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear = st["hero"], s.ear
    x, y, z = st["p"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["ink"][:] = 0
        st["age"] = 99.0
    busy = max(s.storm, 0.85 * s.drive)
    ticking = s.storm > 0.45
    near = float(np.clip(s.togo / 16, 0.0, 1.0))       # 1 until the last four bars of a build
    heard = min(1.0, f.energy * 4)

    st["kick"] = max(st["kick"] * np.exp(-beats / 0.45), 1.0 if ear.kick else 0.0)
    st["snap"] = max(st["snap"] * np.exp(-beats / 0.45), 1.0 if ear.snap else 0.0)
    if ear.beat:
        st["hop"] += 1
        st["slide"] = 0.0
    st["slide"] = min(1.0, st["slide"] + beats * 2.2)

    # The page: ruled lines that the bass scrolls, stronger once the page has been ticked
    st["roll"] += beats * (0.03 + 0.10 * ear.rumble)
    rest = st["rest"]
    line = np.abs((y[rest] * 2.5 + st["roll"]) % 1.0 - 0.5) < 0.05 + 0.08 * ear.rumble
    rgb[rest] += (line * 0.55 * busy * heard * (0.2 + 0.8 * near))[:, None] * c["ruled"]

    # Two empty boxes. The kick fills yes from the floor up, the snare fills no from the top down.
    hover = 0.5 + 0.5 * np.tanh(st["lean"] * 5)
    alone = float(np.clip((s.since - 3) / 1.5, 0, 1))    # the big tick has the front to itself
    calm = 0.42 * (1 - busy) * heard * near
    power = 0.75 * alone * (0.3 + 0.7 * near)
    for box, here, env, colour in (("yes", 1 - hover, st["kick"], "aqua"), ("no", hover, st["snap"], "coral")):
        reach = -1.1 + 2.3 * np.clip(env * 1.25 - 0.25, 0, 1)
        full = inside((y if box == "yes" else -y) - reach, 0.05)
        rgb += (st[box] * np.maximum(calm * (here > 0.5) * (st["edge"] < 0.16), power * full))[:, None] * c[colour]

    # The glare: one grey wedge that turns slowly and never quite catches the note
    st["look"] = (st["look"] + beats / 32) % 1.0
    a = st["look"] * 2 * np.pi
    watch = (x * np.cos(a) + z * np.sin(a) > 0.90 * np.hypot(x, z)) & (y > 0.0)
    rgb += (watch * 0.30 * (1 - busy) * heard)[:, None] * c["glare"]

    # Notes: one passes the front while the other is round the back. They tear loose after the second drop.
    ease = 1 - (1 - st["slide"]) ** 3
    loose = s.drops >= 2 and busy > 0.5
    for k in range(4 if loose else 2):
        turn = -1 if k >= 2 else 1
        at = seat(turn * (st["hop"] - 1) + 4 * k) * (1 - ease) + seat(turn * st["hop"] + 4 * k) * ease
        high = (0.80 if k >= 2 else -0.80) + 0.35 * np.sin(np.pi * ease)
        half = 0.32
        page = np.flatnonzero((np.abs(x - at[0]) < half) & (np.abs(z - at[1]) < half) & (np.abs(y - high) < half))
        seen = np.cos(np.arctan2(at[1], at[0]) - a)
        glow = (0.95 if seen < 0.8 else 0.45) * heard * (0.45 + 0.55 * near) * (1 - 0.5 * s.storm) * alone
        words = np.abs(((y[page] - high) * 6) % 1.0 - 0.5) < 0.14
        rgb[page] = np.where(words[:, None], c["ruled"], c["paper"]) * glow

    # YES. A tick on every bar, and a far bigger one on the drop.
    ink = st["ink"]
    ink *= np.exp(-beats / (12.0 if s.since < 8 else 2.2))   # the big one stays wet
    if s.drop or ticking and ear.beat and st["age"] > 3.5 and s.since > 7.5:
        st["age"], st["head"] = 0.0, -0.3
        st["notes"] += 1
        st["way"] = 0 if s.drop or s.drops < 2 else st["notes"] % 2
        st["far"] = THROUGH if s.drop or s.scene % 2 else TICK
    st["age"] += beats
    if st["age"] < 4:
        was = st["head"]
        now = float(np.interp(st["age"], (0, 0.4, 0.6, 1.5, 2.2) if s.since < 4 else (0, 0.7, 1.0, 2.2, 3.0), (0, 1.0, 1.1, TICK, st["far"])))
        now = max(now, was)
        u = st["u"][st["way"]]
        ink[(u >= was - 0.12) & (u <= now + 0.12) & (u <= st["far"] + 0.1)] = 1.0
        st["head"] = now
    shown = np.clip(ink * 1.35 - 0.35, 0, 1) * max(s.storm, 0.2)
    rgb *= (1 - np.clip(shown * 4, 0, 1))[:, None]
    rgb += shown[:, None] * c["tick"]
    rgb += (0.35 * np.clip(shown - 0.85, 0, 0.15) / 0.15)[:, None] * c["paper"]
    rgb *= s.light

    # The pencil leans right across the front. She sings, it scribbles. It swaps boxes quicker as the drop nears.
    swap = 8 if s.togo > 32 else 4 if s.togo > 16 else 2
    st["aim"] = -0.5 if (st["hop"] // swap) % 2 == 0 else 0.5
    st["lean"] += (st["aim"] - st["lean"]) * (1 - np.exp(-beats / 0.5))
    if h.note:
        st["scrib"] = 1.0
    st["scrib"] *= np.exp(-beats / 0.6)
    mid = st["lean"] + 0.16 * (h.pitch - 0.5) + 0.14 * st["scrib"] * np.sin(st["age"] * 9 if ticking else f.t * 14)
    off = np.abs(x - mid - 0.32 * y) / (0.17 + 0.09 * h.level)
    rod = (off < 1) * st["face"]
    shine = (0.30 + 0.70 * max(h.level, 0.6 * h.shine)) * heard * s.hero_light * (1 - 0.75 * s.storm) * (s.since > 4)
    rgb *= (1 - 0.9 * rod * min(1.0, 1.5 * shine))[:, None]
    rgb += (rod * (y <= 0.84) * shine)[:, None] * c["pencil"] + (rod * (y > 0.84) * shine)[:, None] * c["rubber"]
