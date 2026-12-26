"""The world map hung the wrong way up. A rust-red land sits across the top of the frame with its ragged coast
running down the front posts, the rest of the world dangles in small grey scraps beneath it, and the five stars
of the Southern Cross shine on the floor rail. Each flute note is a gold pin that nudges the paper crooked.

When the drums come the thunder tips the sheet: its grey parallels flop over a quarter turn at a time, showing the
sea-green back of the paper, first rolling, then tumbling at the crowd, then spinning like a globe, then two sheets
at once. The bass fattens the lines, the snare makes the stars leap along the floor, and the kick stamps
the red land brighter and deeper. It never leaves the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Down Under (feat. Colin Hay)", "artist": "Luude, Colin Hay", "bpm": 172, "seconds": 158}
SWATCHES = {"rust": "#e8240a", "ochre": "#ff5a12", "paper": "#8c98a6", "sea": "#007a68", "star": "#f4f8ff", "gold": "#ffc21a"}
STARS = np.array([-0.86, -0.42, 0.0, 0.36, 0.84], np.float32)
SIZES = np.array([0.17, 0.12, 0.15, 0.08, 0.17], np.float32)


def setup(cube):
    at = Place(cube)
    # The sheet hangs on the front and the sides. The back of the frame stays dark.
    use = np.flatnonzero(at.z > -0.72)
    x, y, z = (v[use].astype(np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.72
    # The coast: how far the land hangs below the top, with a gulf, a cape and a long west side
    coast = (0.30 + 0.34 * (x > 0.55) + 0.10 * np.sin(9 * x + 2)).astype(np.float32)
    wide = np.abs(x) > np.abs(y)
    lap = np.where(wide, np.where(x > 0, 2 - y, 6 + y), np.where(y > 0, x, 4 - x)) / 8 % 1.0  # clockwise from the top middle
    floor = np.flatnonzero(front & (y < -0.8))
    ends = np.flatnonzero(front & (np.abs(x) > 0.72) & (y >= -0.8) & (y < 0.2))
    face = np.flatnonzero(front)
    return {"hero": Hero("lead", 480, 1650), "score": Score(), "use": use, "x": x, "y": y, "z": z, "coast": coast,
            "land": (front | (z > 0.4) & (y > 0.85)).astype(np.float32) * np.where(front, 1.0, 0.45).astype(np.float32),
            "near": np.where(front, 1.0, 0.45).astype(np.float32), "grit": (0.78 + 0.22 * at.grain[use]).astype(np.float32),
            "floor": floor, "gaps": x[floor], "ends": ends, "height": y[ends], "face": face, "lap": lap[face].astype(np.float32),
            "roll": 0.0, "goal": 0.0, "nudge": 0.0, "side": 1, "wide": 0.0, "pins": [], "leap": 0, "full": 0.0,
            "sway": 0.0, "stamp": 0.0, "slam": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["pins"].clear()
        st.update(roll=0.0, goal=0.0, nudge=0.0, full=0.0, slam=0.0)

    heavy = s.drive > 0.5
    tip = heavy and (s.drops >= 1 or s.opened > 96)
    top = tip * (1.0 if s.drops >= 2 or s.scene > 3 else 0.55)  # the first time round it only half lets go
    st["full"] += (top - st["full"]) * (1 - np.exp(-beats / (0.3 if tip else 3.0)))
    full, scene = float(st["full"]), s.scene % 4 if st["full"] > 0.5 else 0
    st["sway"] += way * beats / 8
    st["wide"] += (ear.rumble - st["wide"]) * (1 - np.exp(-dt / 0.05))
    st["stamp"] = 1.0 if ear.kick else st["stamp"] * np.exp(-beats / 0.55)
    st["slam"] = 1.0 if s.drop else st["slam"] * np.exp(-beats / 1.6)
    if ear.snap:
        st["leap"] += 1
    if s.drop:
        st["goal"] += way * np.pi
    elif ear.beat and tip and (ear.beats % 2 == 0 or scene == 3):
        st["goal"] += way * np.pi / 2
    if not tip and full < 0.3:  # the paper settles the way it hung
        st["goal"] = round(st["goal"] / (2 * np.pi)) * 2 * np.pi
    st["roll"] += (st["goal"] - st["roll"]) * (1 - np.exp(-beats / 0.42))
    st["nudge"] *= np.exp(-beats / 0.9)
    swing = (0.16 + 0.14 * s.drive) * np.sin(2 * np.pi * st["sway"]) * (1 - full)
    a = st["roll"] + st["nudge"] + swing
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    out = np.zeros((len(x), 3), np.float32)

    # --- the sheet --------------------------------------------------------------------
    if scene == 1:  # tumbling towards the crowd
        up, across = y * ca - z * sa + 0.12 * x, x
    elif scene == 2:  # a globe: meridians slide over the front
        up, across = x * ca - z * sa + 0.35 * y, y
    else:
        up, across = y * ca - x * sa, x * ca + y * sa
    back = up > 0 if full > 0.5 else np.zeros(len(x), bool)  # half the sheet shows its green back
    scraps = (np.abs(across + 0.95) < 0.3) & (np.abs(up + 0.22) < 0.17) | (np.abs(across - 0.95) < 0.3) & (np.abs(up + 0.42) < 0.13)
    scraps = scraps | (np.abs(across - 0.3) < 0.2) & (np.abs(up + 0.98) < 0.25)
    light = scraps * np.float32(0.38 + 0.3 * ear.crack * s.drive * (1 - full))
    if full > 0.03:
        half, gap = 0.03 + 0.035 * full + 0.07 * st["wide"] * full, 0.86
        lines = np.abs((up / gap + 0.5) % 1.0 - 0.5) * gap < half
        if scene == 3:  # a second sheet tips the other way
            lines = lines ^ (np.abs(((y * ca + x * sa) / gap + 0.5) % 1.0 - 0.5) * gap < half)
        light = np.maximum(light, lines * np.float32(full * (0.72 + 0.28 * ear.thump)))
    light *= st["near"] * np.float32(alive)
    out += c["paper"] * (light * ~back)[:, None]
    out += c["sea"] * (light * back * np.float32(1.3))[:, None]

    # --- the red land. It stays ------------------------------------------------------------
    deep = st["coast"] * (0.55 + 0.45 * s.drive) + 0.35 * st["stamp"] * full + 0.9 * st["slam"]
    land = (y > 1 - deep) * st["land"]
    hot = min(1.0, max(st["slam"], 0.75 * st["stamp"] * full))
    red = c["rust"] + (c["ochre"] - c["rust"]) * np.float32(hot)
    out *= (land == 0)[:, None]
    out += red * (land * st["grit"] * np.float32(alive * (0.32 + 0.36 * full**2 + 0.36 * hot * (0.4 + 0.6 * full))))[:, None]

    # --- five stars at floor level -------------------------------------------------------------
    pop = ear.crack * s.drive * (0.35 + 0.65 * full)
    where = STARS + (0.21 if st["leap"] % 2 else -0.21) * np.float32(full)
    size = SIZES * (1 + 0.9 * pop) * (0.85 + 0.15 * np.sin(2 * np.pi * (st["sway"] * 2 + np.arange(5) * 0.37)))
    star = np.clip((size - np.abs(st["gaps"][:, None] - where)) / 0.03, 0, 1).max(axis=1)
    k = st["floor"]
    out[k] *= (1 - 0.9 * star)[:, None]
    out[k] += c["star"] * (star * alive * (0.42 + 0.28 * full**2 + 0.3 * pop))[:, None]
    if full > 0.3 and pop > 0.2:  # the two end stars throw light up the posts
        out[st["ends"]] += c["star"] * ((st["height"] < -1 + 1.1 * pop) * 0.8 * alive * full)[:, None]

    out *= np.float32((1 - 0.30 * h.shine) * s.light)

    # --- the flute --------------------------------------------------------------------------------
    if h.note:
        st["side"] = -st["side"]
        st["nudge"] += st["side"] * (0.24 if full < 0.5 else 0.12)
        # High notes pin the top, low ones the floor, each on the other side from the last
        spot = (0.5 - 0.46 * float(np.clip(h.pitch, 0, 1))) * st["side"] % 1.0
        st["pins"] = st["pins"][-2:] + [[0.0, spot]]
    k = st["face"]
    for i, pin in enumerate(st["pins"]):
        pin[0] += 0.0 if h.on and i == len(st["pins"]) - 1 else beats
        glow = np.exp(-pin[0] / 0.6)
        if glow < 0.08:
            continue
        gap = np.abs((st["lap"] - pin[1] + 0.5) % 1.0 - 0.5)
        hit = k[gap < 0.05 * f.size]
        out[hit] = out[hit] * (1 - glow) + c["gold"] * np.float32(glow * alive * s.hero_light)
    rgb[st["use"]] += out
