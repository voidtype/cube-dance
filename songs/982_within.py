"""A geode. At first it's only a dull brown ball, sitting heavy inside the frame, and violet light escapes through
one pinhole in the side that faces the crowd: each note pokes out of a different spot.

The drop saws it in half in one hit: both front posts and the top rail are thick blocks of amethyst with white quartz
rims. Then the halves swing apart, and on both cut faces there is agate: a few chunks of brown crust, a quartz rim, and
rows of amethyst points round a hollow heart. Whenever the bass goes the stone shuts to a nearly black ball with one
violet pinhole, and when it comes back it's cracked open again. A kick sends a ring from the
heart out to the crust, a snare knocks the halves and makes the rows glint, the bass opens the heart, and a note
lights one facet white. Every eight bars the stone is cut or held another way: apart, tumbling over each other, sawn
in slabs that slide, and clapped shut and thrown open. From the second crack on the hearts have been baked: the amethyst
nearest the middle has turned to orange citrine, which is what happens to a real one.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Within", "artist": "Culprate", "bpm": 125.0, "seconds": 257}
SWATCHES = {"crust": "#8a4a1c", "quartz": "#fff0f6", "amethyst": "#8a1cff", "lilac": "#c98cff", "deep": "#4a0ad0",
            "citrine": "#ff8a10"}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    lump = 0.07 * np.sin(5.1 * x + 2 * z) + 0.06 * np.sin(6.3 * y - 3 * x) + 0.05 * np.sin(7 * z + 4 * y)
    grit = cube.rng.random(cube.n).astype(np.float32)
    face = np.flatnonzero(z > 1.0)  # the cut faces look at the crowd
    fx, fy = x[face], y[face]
    # Crystals stand in rows, a hand's width apart, and some are missing
    u, v = (fx + 6) / 0.42, (fy + 6) / 0.42
    cell = np.floor(u).astype(int) * 73 + np.floor(v).astype(int) * 179
    top = (fy > 1.0).astype(np.float32)
    # The first sight of the inside: big blocks up both posts and along the top, each with a quartz rim
    where = (np.where((np.abs(fx) > 1.0) & (fy < 1.05), fy, fx) + 1.36) / 0.68
    rim = np.abs(where % 1 - 0.5)
    chunk = np.floor((x + 3) / 0.45).astype(int) * 31 + np.floor((y + 3) / 0.45).astype(int) * 57 + np.floor((z + 3) / 0.45).astype(int) * 7
    along = np.where((np.abs(fx) > 1.15) & (np.abs(fy) < 1.15), v, u) % 1
    far = np.sqrt(x * x + y * y + z * z) + lump
    return {"hero": Hero("lead", 250, 1500), "score": Score(), "at": Place(cube), "face": face,
            "x": fx, "y": fy, "side": np.where(fx >= 0, 1.0, -1.0).astype(np.float32), "lump": lump[face],
            "far": far.astype(np.float32), "grit": 0.5 + 0.5 * grit, "z": z,
            "front": np.clip((z + 1.3) / 2.6, 0, 1), "behind": (z <= 1.0).astype(np.float32), "angle": np.arctan2(y, x),
            "slabs": np.where(np.floor((fx + 1.4) / 0.47).astype(int) % 2, 1.0, -1.0),
            "dice": cube.rng.random(997).astype(np.float32)[cell % 997], "point": (along < 0.86).astype(np.float32),
            "cut": 0.0, "apart": 0.0, "tilt": 0.0, "slide": 0.0, "heart": 0.3, "flow": 0.0, "goal": 0.0, "flip": 1.0,
            "lean": 0.0, "waves": [], "notes": [], "way": 0.9, "count": 0, "glint": 0.0, "seed": 0.0, "baked": 0.0,
            "loud": 0.0, "top": 1e-3, "sawtime": 99.0,
            "blocks": ((rim < 0.46) * np.maximum(top, np.abs(fx) > 1.0)).astype(np.float32), "rim": (rim > 0.395).astype(np.float32),
            "lumps": (cube.rng.random(997)[chunk % 997] > 0.72).astype(np.float32),
            "spill": (np.clip((z + 0.4) / 1.4, 0, 1) * (z <= 1.0)).astype(np.float32),
            "lo": 0.0, "mass": 0.0, "most": 0.28, "low": 0.0, "shut": True, "cracks": 0}


def weigh(f, st, s):
    """How heavy the low end is, against the heaviest heard."""
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 32:
        return s.drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["lo"] += (now - st["lo"]) * (1 - np.exp(-dt / (0.05 if now > st["lo"] else 0.25)))
    st["mass"] += (st["lo"] - st["mass"]) * (1 - np.exp(-dt))
    st["most"] = max(0.28, st["mass"], st["most"] * np.exp(-dt / 300))
    return st["lo"] / st["most"]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["waves"].clear(), st["notes"].clear()
        st.update(cut=0.0, baked=0.0, loud=0.0, lo=0.0, mass=0.0, low=0.0, shut=True, cracks=0, sawtime=99.0)

    def ease(name, to, up, down=None):  # times in beats
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # How loud it really is: a hushed intro is still a hushed intro when it has a beat
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.2 * f.energy
    ease("loud", now, 0.8, 1.6)
    st["top"] = max(st["loud"], st["top"] * np.exp(-beats / 600), 1e-3)
    power = min(1.0, st["loud"] / (0.85 * st["top"]))
    alive = min(1.0, 3 * f.energy)
    weight = weigh(f, st, s)
    st["sawtime"] += beats
    # Cracked open as the bass lands, shut soon after it goes
    st["low"] = st["low"] + beats if weight < 0.22 else 0.0
    crack = False
    if st["shut"]:
        crack = weight > 0.45
    elif st["low"] > 1.2:
        st["shut"] = True
    if s.drop and weight > 0.3 and st["sawtime"] > 12:
        crack = True
    if crack:
        st["shut"] = False
        if st["sawtime"] > 12:
            st["sawtime"], st["cracks"] = 0.0, st["cracks"] + 1
    since = st["sawtime"]
    busy = max(s.drive, s.storm, 0.9 * min(1.0, weight), 0.95 if since < 8 else 0.0)
    ease("cut", float(not st["shut"]), 0.08, 0.35)
    ease("baked", float(st["cracks"] > 1), 2.0)
    cut = st["cut"]

    # --- what the drums do to it -----------------------------------------------
    st["seed"] += beats
    st["glint"] *= np.exp(-beats / 0.45)
    if ear.beat or ear.kick and st["seed"] > 0.6:
        st["seed"] = 0.0
        st["count"] += 1
        st["goal"] += 0.25
        st["waves"] = st["waves"][-2:] + [0.0]
    if ear.snap:
        st["glint"] = 1.0
        st["flip"] = -st["flip"]
    ease("flow", st["goal"], 0.2)
    ease("heart", 0.14 + 0.36 * ear.rumble, 0.12, 0.5)
    ease("lean", (1.0 if st["count"] % 2 else -1.0) * busy, 0.12)

    scene = s.scene % 4 if busy > 0.45 else 0
    tilt, slide = 0.24 * st["flip"], 0.0
    if busy < 0.45:  # held nearly shut, breathing
        apart, tilt = 0.30 + 0.10 * np.sin(0.4 * f.t / s.span), 0.10 * np.sin(0.25 * f.t / s.span)
    elif scene == 1:  # one half climbs over the other
        apart, tilt = 1.05, (1.05 if st["count"] // 2 % 2 else -1.05)
    elif scene == 2:  # sawn in slabs
        apart, slide = 0.55, 0.42 * st["flip"]
    elif scene == 3:  # clapped shut, thrown open
        apart = (0.12, 0.75, 1.25, 1.35)[st["count"] % 4]
    else:
        apart = 1.20
    ease("apart", apart * cut, 0.35)
    ease("tilt", tilt * cut, 0.22)
    ease("slide", slide, 0.2)

    # --- the whole stone, and after the cut its rounded back ---------------------
    size = 1.90 + 0.14 * f.energy + 0.08 * ear.thump * busy
    stone = np.clip((size - st["far"]) * 14, 0, 1) * st["grit"]
    fresh = st["cracks"] == 0  # not cut yet: dull brown. After that it shuts nearly black
    whole = (0.5 + 0.5 * st["front"]) * (1 - cut) * (0.9 if fresh else 0.22) + 0.75 * st["lumps"] * st["behind"] * cut * (0.35 + 0.65 * power)
    rgb += c["crust"] * (stone * whole * (0.55 + 0.3 * ear.rumble) * alive)[:, None]
    waves = st["waves"] = [w + beats for w in st["waves"] if w < 1.6]
    rgb += c["amethyst"] * (st["spill"] * cut * alive * (0.14 + 0.36 * ear.rumble * power + 0.5 * np.exp(-since / 3)))[:, None]  # it lights the sides
    if cut < 0.98 and fresh:  # light seeping along the inside of the crust
        seam = np.clip(1 - np.abs(st["far"] - size) / 0.05, 0, 1)
        rgb += c["amethyst"] * (seam * alive * (1 - cut) * (0.25 + 0.75 * h.level))[:, None]
    elif waves and cut > 0.5:  # the knock goes back through the stone
        shock = np.clip(1.5 - np.abs(st["z"] - 1.2 + 2.4 * waves[-1]) / 0.22, 0, 1) * st["behind"]
        rgb += c["amethyst"] * (shock * busy * power * (1 - 0.5 * waves[-1]))[:, None]

    # --- the two cut faces -----------------------------------------------------------
    face, x, y = st["face"], st["x"], st["y"]
    if cut > 0.02:
        yy = y - st["side"] * st["tilt"] - st["slabs"] * st["slide"]
        gap = np.abs(x) - st["apart"]
        d = np.sqrt(gap * gap + yy * yy) + 0.6 * st["lump"]
        big = 1.24 + 0.12 * busy  # out to the crust
        quartz = np.clip(1.4 - np.abs(d - big) / 0.06, 0, 1)
        crust = np.clip((d - big - 0.03) * 25, 0, 1) * np.clip((big + 0.42 - d) * 10, 0, 1)
        inner = np.clip((big - 0.05 - d) * 25, 0, 1) * np.clip((d - st["heart"]) * 25, 0, 1)
        band = (d * 1.9 - st["flow"]) % 1.0
        ring = np.zeros_like(d)
        for w in waves:
            ring += np.clip(1.5 - np.abs(d - 1.5 * w) / 0.13, 0, 1) * (1 - w / 1.75)
        body = np.where((band < 0.30)[:, None], c["lilac"] * 0.62,
                        np.where((band < 0.86)[:, None], c["amethyst"], c["deep"] * 0.25))
        if st["baked"] > 0.01:
            near = np.clip((0.68 + 0.16 * ear.rumble - d) * 12, 0, 1) * st["baked"]
            body = body + (c["citrine"] - body) * near[:, None]
        have = (st["dice"] > 0.12) * st["point"]
        half = 1 - 0.28 * busy * (1 - st["side"] * st["lean"])  # each kick is one half's, then the other's
        level = (0.62 + 0.38 * busy) * (0.55 + 0.45 * power) * half * cut * alive
        cutface = body * (inner * (0.10 + 0.90 * have) * level)[:, None]
        cutface += c["crust"] * (crust * 0.9 * level * (st["dice"] > 0.70))[:, None]
        turn = (st["dice"] * 3 + 0.33 * st["count"]) % 1.0  # a different third of the crystals for each snare
        shiny = (turn < 0.30) * st["glint"] * busy + (turn > 0.93) * ear.air
        cutface += c["quartz"] * ((0.65 * quartz + 0.5 * shiny * have * inner) * level)[:, None]
        cutface += c["lilac"] * (ring * inner * busy * level)[:, None]
        slam = 0.0
        if since < 12:  # cracked open in one hit
            hold = min(1.0, 1.7 * np.exp(-since / 3.5)) * cut * alive * (1 - since / 12)
            hold *= 0.80 + 0.20 * np.exp(-st["seed"] / 0.4)
            block = c["amethyst"] + (c["quartz"] - c["amethyst"]) * st["rim"][:, None]
            if st["baked"] > 0.01:
                block += (c["citrine"] - block) * (st["baked"] * (st["side"] * st["lean"] > 0) * (1 - st["rim"]) * (st["dice"] > 0.6))[:, None]
            slam = float(hold)
            cutface *= (1 - st["blocks"] * hold)[:, None]
            cutface += block * (st["blocks"] * hold)[:, None]
        if st["sawtime"] < 0.9:  # the saw goes through: a bright kerf that parts
            kerf = np.clip(1.5 - np.abs(np.abs(x) - 1.3 * min(1.0, st["sawtime"] * 1.2)) / 0.16, 0, 1)
            cutface += c["quartz"] * (kerf * (1 - st["sawtime"] / 0.9))[:, None]
        rgb[face] += cutface

    rgb *= (1 - 0.40 * h.shine) * s.light

    # --- the hero ------------------------------------------------------------------------
    if h.note:
        st["way"] = (st["way"] + 2.39996 + 0.5 * h.pitch) % (2 * np.pi)
        last = st["notes"][-1][3] if st["notes"] else 1.0
        st["notes"] = st["notes"][-2:] + [[0.0, st["way"], h.pitch, -last]]
    for one in st["notes"]:
        one[0] += 0.0 if h.on and one is st["notes"][-1] else beats
        glow = np.exp(-one[0] / 0.4) * alive * s.hero_light
        if glow < 0.03:
            continue
        if cut < 0.98 and fresh:  # out of a pinhole
            off = np.abs((st["angle"] - one[1] + np.pi) % (2 * np.pi) - np.pi)
            ray = np.clip(1.5 - off / 0.12, 0, 1) * (st["z"] > 0.2)
            halo = np.clip(1 - off / 0.42, 0, 1) ** 2 * st["front"]
            rgb += (c["lilac"] * ray[:, None] + c["amethyst"] * (0.6 * halo)[:, None]) * (glow * (1 - cut) * (0.6 + 0.4 * h.level))
        if cut > 0.02:  # one facet, catching the light
            facet = np.clip(1.5 - np.abs(d - 0.25 - 0.8 * one[2]) / 0.11, 0, 1) * (st["side"] == one[3])
            rgb[face] += (0.5 * c["quartz"] + 0.5 * c["amethyst"]) * (facet * glow * cut * (1 - 0.85 * slam) * (0.35 + 0.65 * power))[:, None]
    if not fresh and cut < 0.9:  # shut again: one violet pinhole, up the right-hand post
        dot = np.clip((0.24 + 0.10 * h.level - np.hypot(x - 1.3, y - 0.35)) * 14, 0, 1)
        rgb[face] += c["amethyst"] * (dot * (1 - cut) * alive * (0.55 + 0.45 * h.level))[:, None]
    np.clip(rgb, 0, 1.2, out=rgb)
