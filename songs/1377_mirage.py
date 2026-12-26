"""A ship above the sea. A thin steel-white waterline runs round the bottom of the frame and over it, with nothing in
between, hangs a dark blue hull the wrong way up, stretching and rippling in the hot air. It splits into two, then three,
stacked in blue, apricot and sea green, and each snare slides them past each other.

When the full weight lands the real hull comes down through the waterline, bow first: every kick drives a V of blue
through the frame from the top of the front to its bottom corners, and every snare snaps a false apricot ship down the
posts onto the line, where it splashes. Every eight bars the sea changes: the hull heels over on the bass, the image
breaks into the towers of a Fata Morgana that flip upside down, or two ships steam through each other's reflection.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Mirage", "artist": "Mefjus", "bpm": 172, "seconds": 255}
SWATCHES = {"hull": "#2c46ff", "line": "#d6f2ff", "false": "#ff9440", "sea": "#12c4a4"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    mid = np.minimum(np.abs(x), np.abs(z))
    return {
        "hero": Hero("bass"), "score": Score(), "x": x, "y": y, "z": z, "mid": mid,
        "prow": mid - 0.5 * (y + 1),  # -1 top middle of a side, 0 where the V meets the posts' tops, 1 bottom corners
        "crowd": (0.12 + 0.88 * np.clip(z * 1.5 + 0.6, 0, 1)).astype(np.float32),
        "front": np.clip((z + 0.1) * 4, 0, 1).astype(np.float32),
        "line": ((y < -0.9) & (at.post == 0)).astype(np.float32), "round": at.around.astype(np.float32),
        "loud": 0.0, "most": 0.0, "full": False, "big": 0.0, "sea": 0.0, "cuts": 0,
        "bows": [], "falls": [], "splash": 0.0, "slide": 0.0, "slide_to": 0.0, "jolt": 0.0, "heel": 0.4, "heel_to": 0.4,
        "steps": 0.0, "steps_to": 0.0, "flip": 1.0, "sail": 0.0, "sail_to": 0.0, "ships": 1.0,
    }


def weigh(f, st):
    """Is this the full weight of the song? It has loud stretches that no chorus mark points at."""
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) > 32 else 0.4 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-f.dt / (0.14 if now > st["loud"] else 0.7)))
    st["most"] = max(0.3, st["loud"] if st["loud"] > st["most"] else st["most"] * np.exp(-f.dt / 400))
    part = st["loud"] / st["most"]
    return part > (0.55 if st["full"] else 0.85)


def mirage(f, rgb, s, much):
    """The hull hanging in the air over an empty line, and its copies."""
    st, c, x, y = f.state, f.colour, f.state["x"], f.state["y"]
    ear, level = s.ear, st["hero"].level
    want = 1 + min(2, int(max(s.opened, 2 * s.calm if s.calm else 0) // 32))
    st["ships"] += (want - st["ships"]) * (1 - np.exp(-f.dt / (1.5 * s.span)))
    air = f.t * 1.1
    bend = 0.10 * np.sin(y * 7 + air * 2.1) + (0.05 + 0.16 * st["jolt"]) * np.sin(y * 19 - air * 5)
    tones = (c["hull"], c["false"], c["sea"])
    for i in range(3):
        there = np.clip(st["ships"] - i, 0, 1)
        if there < 0.02:
            continue
        height = 0.88 - 0.62 * i * there
        keel = 1 if i % 2 == 0 else -1  # upside down, the right way up, upside down
        along = x + bend + 0.42 * np.sin(st["slide"] * np.pi / 2 + 2.1 * i)
        rise = (y - height) * keel  # towards the keel
        half = 0.98 - 0.5 * np.clip(rise + 0.15, 0, 1)  # the hull tapers to its keel
        shape = np.maximum(np.abs(along) - half, np.abs(y - height + 0.03 * np.sin(9 * x + 3 * air)) - 0.24)
        glow = inside(shape, 0.03) * (0.42 + 0.45 * level) + 0.5 * skin(shape, 0.07)
        rgb += tones[i] * (glow * st["crowd"] * there * much)[:, None]
    # Kicks run a glint along the waterline from the middle of the front
    glint = np.clip(1.6 - np.abs(st["mid"] - 1.3 * (1 - ear.thump)) * 6, 0, 1) * ear.thump * s.drive
    rgb += c["line"] * (st["line"] * (0.32 + 0.8 * glint) * st["crowd"] * much)[:, None]


def cut(f, rgb, s, scene, much):
    """The real ship, at full weight."""
    st, c, x, y, z = f.state, f.colour, f.state["x"], f.state["y"], f.state["z"]
    ear, level, crowd, sea = s.ear, st["hero"].level, st["crowd"], st["sea"]
    blue, white, warm, green = (np.zeros(len(x), np.float32) for _ in range(4))
    if scene == 0:  # bow first: a blue V stands in the frame, as thick as the bass, and each kick drives another through it
        stand = 0.12 + 0.26 * level - np.abs(st["prow"] - 0.1 - 0.35 * ear.thump)
        blue = np.clip(stand * 14, 0, 1)
        white = np.clip(1.3 - np.abs(stand) * 20, 0, 1) * 0.8
        for age in st["bows"]:
            edge = -1.05 + 1.5 * age
            behind = edge - st["prow"]
            body = np.clip(behind * 14, 0, 1) * np.clip((0.75 - behind) * 5, 0, 1)
            blue = np.maximum(blue, body)
            white = np.maximum(white, np.clip(1.5 - np.abs(behind) * 16, 0, 1))
    elif scene == 1:  # heeling over
        lean = st["heel"]
        depth = y * np.cos(lean) - x * np.sin(lean)
        blue = np.clip((0.16 + 0.34 * level - np.abs(depth + 0.1)) * 14, 0, 1)
        white = np.clip(1.6 - np.abs(depth - 0.12 - 0.34 * level) * 18, 0, 1)
        green = (np.abs(depth + 0.85) < 0.13) * 0.7
    elif scene == 2:  # Fata Morgana
        flip = st["flip"]
        high = y * flip > 0
        cells = np.where(np.abs(y) > 0.8, (x + z) * 2.5, y * 2.5) + np.where(high, st["steps"], -st["steps"])
        tower = (cells % 1 < 0.42 + 0.12 * level).astype(np.float32) * st["front"]
        blue, warm = tower * high, tower * ~high
        green = (np.abs(y) < 0.1 + 0.25 * ear.crack) * st["front"] * 0.8
    else:  # two ships, one the other's reflection
        place = (st["sail"] / 4 % 1) * 3.4 - 1.7
        real, ghost = np.abs(x - place) - 0.45, np.abs(x + place) - 0.45
        blue = inside(real, 0.03) * (y < 0.05)
        warm = inside(ghost, 0.03) * (y > -0.05) * 0.9
        white = np.maximum(skin(real, 0.07) * (y < 0.05), skin(ghost, 0.07) * (y > -0.05))
    if scene != 2:  # the false ones snap down onto the line
        for age in st["falls"]:
            level_ = 1.0 - 2.0 * min(1.0, age / 0.5) ** 2
            warm = np.maximum(warm, (np.abs(y - level_) < 0.17) * np.clip(1.6 - 1.6 * age, 0, 1))
    line = st["line"] * (0.25 + 0.75 * st["splash"])
    if scene == 0:  # the bow parts it in the middle, and it closes again
        line = line * (st["mid"] > 0.75 * ear.thump)
    if sea < 1.6:  # the hull opens out over everything from the top of the front
        blue = np.maximum(blue, np.clip((-1.1 + 2.6 * sea - st["prow"]) * 9, 0, 1) * np.clip(1.6 - sea, 0, 1))
    white = np.maximum(white, line)
    keep = (1 - 0.85 * np.maximum(white, warm)) * crowd * much
    rgb += c["hull"] * (blue * keep * (0.75 + 0.25 * ear.thump))[:, None]
    rgb += c["sea"] * (green * keep)[:, None]
    rgb += c["false"] * (warm * crowd * much)[:, None]
    rgb += c["line"] * (white * crowd * much * 0.95)[:, None]


def render(f, rgb):
    st = f.state
    s = st["score"].follow(f, st["hero"])
    ear, dt, beats = s.ear, f.dt, 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st.update(bows=[], falls=[], full=False, big=0.0, loud=0.0, ships=1.0)
    was, st["full"] = st["full"], weigh(f, st) and s.drive > 0.3
    if s.drop or st["full"] and not was:
        st["sea"], st["bows"], st["falls"] = 0.0, [], []
        st["cuts"] += 1
        st["big"] = 1.0
        st["full"] = True
    st["sea"] += beats
    st["big"] += (st["full"] - st["big"]) * (1 - np.exp(-dt / (0.1 if st["full"] else 1.2 * s.span)))
    # What the drums do to it all
    if ear.beat:
        st["steps_to"] += 0.5
        st["sail_to"] += 0.5
        st["jolt"] = 1.0
    if ear.kick and (not st["bows"] or st["bows"][-1] > 0.4):
        st["bows"] = st["bows"][-2:] + [0.0]
    if ear.snap and (not st["falls"] or st["falls"][-1] > 0.7):
        st["falls"] = st["falls"][-1:] + [0.0]
        st["heel_to"] = -np.sign(st["heel_to"]) * 0.62
        st["flip"] = -st["flip"]
        st["slide_to"] += 1.0
    if s.drive < 0.4:  # nothing but the swell to move it
        st["slide_to"] += beats / 8
    st["bows"] = [a + beats for a in st["bows"] if a < 2]
    before = st["falls"]
    st["falls"] = [a + beats for a in before if a < 1.1]
    if any(a >= 0.5 and a - beats < 0.5 for a in st["falls"]):
        st["splash"] = 1.0
    st["splash"] *= np.exp(-beats / 0.4)
    st["jolt"] *= np.exp(-beats / 0.5)
    for name, slow in (("slide", 0.5), ("steps", 0.1), ("sail", 0.3), ("heel", 0.3)):
        st[name] += (st[name + "_to"] - st[name]) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 4 * f.energy)
    if st["big"] > 0.02:
        scene = (int(st["sea"] // 32) + (0, 1, 2)[(st["cuts"] - 1) % 3] * (st["sea"] > 32)) % 4
        cut(f, rgb, s, scene, st["big"] * alive)
    if st["big"] < 0.98:
        mirage(f, rgb, s, (1 - st["big"]) * alive)
    if s.togo < 16:  # the horizon closes in before the drop: the rails go first, then the posts
        shut = np.clip((16 - s.togo) / 8, 0, 1)
        rgb *= (1 - shut * np.clip(0.35 + 0.5 * np.abs(st["y"]), 0, 0.85))[:, None]
    rgb *= s.light
