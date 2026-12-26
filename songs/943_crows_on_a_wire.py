"""Crows on a wire. The top ring is a sickly yellow sky and the crows are holes in it: they drop in one by
one, front first, and shuffle together until hardly any light is left. The nursery-rhyme bell makes them all
lean the same way at once and opens their red eyes. At the drop they lift together: the ring blazes, wings
tear round it from the front to the back, and their shadows pour down the posts and along the floor to meet
in the middle, one flock shoved on by every beat. Every eight bars the flock turns, and falls upward.
From the third drop the sky itself is blood red."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Omen", "artist": "The Prodigy", "bpm": 140.0, "seconds": 216}
SWATCHES = {"sick": "#d4d800", "acid": "#7fae00", "hot": "#fff7a0", "eye": "#ff0a06", "blood": "#d80a00"}
CROWS = 14


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    half = 1.175
    # Once round the ring: 0-1 is the front from left to right, 1-2 the right side, 2-3 the back, 3-4 the left
    u, v = np.clip(x / (2 * half) + 0.5, 0, 1), np.clip(0.5 - z / (2 * half), 0, 1)
    front, back = z >= np.abs(x) - 1e-3, -z >= np.abs(x)
    ring = np.where(front, u, np.where(back, 3 - u, np.where(x > 0, 1 + v, 4 - v))).astype(np.float32)
    # How far a shadow has run: down a post, then along the floor to the middle of the side
    floor = y < -0.93
    side = np.minimum(np.abs(x), np.abs(z))
    fall = np.where(floor, 2.35 + np.clip(1.3 - side, 0, 1.3), 1.3 - y).astype(np.float32)
    top = np.flatnonzero(y > 0.93)
    below = np.flatnonzero(y <= 0.93)
    away = np.minimum(np.abs(np.stack([ring - 0.5, ring - 4.5])).min(0), 2.0)  # from the front's middle, 0 to 2
    # The front fills first
    home = np.array([0.5, 0.18, 0.82, 1.12, 3.88, 0.34, 0.66, 1.4, 3.6, 1.7, 3.3, 2.05, 2.95, 2.5], np.float32)
    return {"hero": Hero("lead", 480, 1550), "score": Score(), "at": Place(cube), "top": top, "below": below,
            "ring": ring[top], "h": (y[top] - 1.175) / 0.16, "fall": fall[below], "away": away[top].astype(np.float32),
            "gap": (np.abs(np.abs(x) - 1.175) + np.abs(np.abs(z) - 1.175))[below].astype(np.float32),
            "deep": np.clip((z + 0.6) / 1.6, 0, 1)[below].astype(np.float32),
            "deep_top": np.clip((z + 1.9) / 2.2, 0, 1)[top].astype(np.float32),
            "face": (z > 0.9)[below], "floor": floor[below],
            "home": home, "here": np.zeros(CROWS, np.float32), "count": 0.0, "lean": 0.0, "way": 1,
            "eyes": 0.0, "pour": 0.0, "shove": 0.0, "burst": 9.0, "sky": 0.0, "jitter": 0.0, "clap": 0.0, "up": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["here"][:] = 0
        st.update(count=0.0, burst=9.0, up=0.0)

    # --- the bell: every crow leans the same way
    if h.note:
        st["way"], st["eyes"] = -st["way"], 1.0
    st["eyes"] = float(st["eyes"] * np.exp(-beats / 0.7))
    st["lean"] = float(st["lean"] + (st["way"] * h.shine - st["lean"]) * (1 - np.exp(-f.dt / 0.04)))

    # --- who has landed. They come while it's quiet, and lift when the weight is back
    loud = s.drive > 0.5 and s.drops > 0 or s.since < 20
    if s.drop:
        st["burst"] = 0.0
    st["burst"] = min(99.0, st["burst"] + beats)
    if loud:
        st["count"] = 0.0
    else:
        st["count"] += beats / 5
        if s.togo < 28:  # all home before the drop
            st["count"] = max(st["count"], CROWS * (1 - s.togo / 28) * 1.15)
    perched = np.arange(CROWS) < st["count"]
    rate = np.where(perched, 1 - np.exp(-beats / 0.5), 1 - np.exp(-beats / 0.25)).astype(np.float32)
    st["here"] += (perched - st["here"]) * rate
    here = st["here"]

    # --- each beat shoves the shadows on
    if ear.beat or ear.kick and st["shove"] < 0.2:
        st["shove"] = 1.0
    st["shove"] = float(st["shove"] * np.exp(-beats / 0.38))
    st["pour"] += beats * (0.12 + 1.35 * st["shove"]) * (0.4 + 0.6 * s.drive)
    st["clap"] = 1.0 if ear.snap else float(st["clap"] * np.exp(-beats / 0.3))
    st["up"] += ((1.0 if s.scene % 2 and s.drops else 0.0) - st["up"]) * (1 - np.exp(-beats / 0.3))
    sky = c["blood"] if s.drops >= 3 else c["sick"]
    edge = c["hot"] if s.drops < 3 else c["sick"]

    # --- the ring: yellow sky with holes in it
    ring, height = st["ring"], st["h"]
    storm = float(np.clip(s.drive if s.drops else 0.0, 0, 1)) if loud else 0.0
    st["sky"] += ((0.9 if loud else 0.55) - st["sky"]) * (1 - np.exp(-beats / (0.1 if loud else 3)))
    shine = float(st["sky"]) * (0.5 + 0.5 * st["shove"] if loud else 1.0)
    light = np.full(len(ring), shine, np.float32) * (0.25 + 0.75 * st["deep_top"])
    red = np.zeros(len(ring), np.float32)
    if here.max() > 0.02:
        # tail at the bottom, head at the top: leaning moves the head further
        tilt = (0.055 + 0.075 * height) * st["lean"]
        for k in np.flatnonzero(here > 0.02):
            drop_in = float(here[k])
            d = (ring - tilt - float(st["home"][k]) + 2) % 4 - 2
            wings = 1 + 1.1 * float(np.sin(np.pi * min(1, drop_in * 1.02)))  # spread as it lands or leaves
            wide = (0.105 - 0.028 * height) * wings * min(1.0, 2.5 * drop_in)
            hole = np.abs(d) < wide
            light[hole] = 0.0
            look = np.abs(d - 0.03 * st["lean"]) < 0.022
            red[look & (height > 0)] = 1.0
    if loud:
        # wings tearing round from the middle of the front, out and back
        gone = (1.7 * st["away"] - 1.1 * float(st["pour"]) + 0.16 * np.abs(height)) % 1.0
        light *= np.clip((np.abs(gone - 0.5) - 0.20) / 0.03, 0, 1)
        lip = np.abs(np.abs(gone - 0.5) - 0.23) < 0.035
        light += lip * (0.6 * h.shine * shine)
    out = light[:, None] * sky
    out += (red * (max(st["eyes"], 0.25 * h.shine) * alive))[:, None] * c["eye"]
    first = float(np.clip(1 - st["burst"] / 1.2, 0, 1))
    if first > 0:  # the lift: a hot front racing round the wire
        front = np.clip(1 - np.abs(st["away"] - 2.0 * (1 - first)) / 0.16, 0, 1)
        out += front[:, None] * c["hot"]
    rgb[st["top"]] = out * alive

    # --- under the wire
    fall, deep = st["fall"], st["deep"]
    if loud:
        run = fall + 0.5 * (1 + st["shove"]) * st["gap"]  # wings beat: the shadow's edge is a V
        way = 1 - 2 * float(st["up"])
        q = (run / 0.95 - way * st["pour"]) % 1.0
        lit = np.clip((np.abs(q - 0.5) - 0.23) / 0.03, 0, 1)
        fade = 0.22 + 0.78 * st["shove"]
        level = lit * (0.12 + 0.88 * deep) * fade * (0.35 + 0.65 * storm)
        reach = np.clip(3.2 * st["burst"] - fall, 0, 1)  # they take a beat to reach the floor
        level *= reach
        level[st["floor"]] *= 0.55 + 0.6 * st["clap"]
        low = level[:, None] * (sky + (c["acid"] - sky) * np.clip(fall / 3.6, 0, 1)[:, None] * (0.8 if s.drops < 3 else 0.0))
        rim = (np.abs(np.abs(q - 0.5) - 0.225) < 0.045) & st["face"]
        low += (rim * reach * (h.shine * (0.35 + 0.65 * st["eyes"])))[:, None] * c["eye"]
        low += (rim & st["floor"])[:, None] * (0.7 * st["clap"] * edge)
    else:
        # two thin poles under the wire. One crow's shadow slides down them at a time
        q = (fall / 2.6 - 0.35 * st["pour"]) % 1.0
        left = 1 - 0.8 * min(1.0, st["count"] / CROWS)
        pole = st["face"] * np.clip((np.abs(q - 0.5) - 0.16) / 0.03, 0, 1) * (0.32 + 0.4 * st["shove"]) * left
        low = pole[:, None] * c["acid"]
        low += (st["face"] & st["floor"])[:, None] * (st["eyes"] * 0.5 * c["eye"])
    rgb[st["below"]] = low * alive
    rgb *= s.light
    # The eyes go last
    rgb[st["top"]] += (red * (st["eyes"] * alive * max(0.0, s.hero_light - s.light)))[:, None] * c["eye"]
