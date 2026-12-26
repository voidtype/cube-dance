"""A bullwhip. A plaited violet lash lies coiled on the floor; the kick sends a bump along it, up a front post, and the
snare cracks it at the top corner in a white pinprick with a ring flying off. The drop is a cat-o'-nine-tails: nine red
strokes land one after another across the front, all from one handle in a bottom corner, and swap hands each snare.
Later the tails whirl from the middle like a flail, cut as big crossed slashes, or run up both posts at once.
The growling bass frays them: they swell, shiver and burn hotter while it's open.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Smack My Bitch Up (Noisia Remix)", "artist": "The Prodigy, Noisia", "bpm": 140.0, "seconds": 353}
SWATCHES = {"violet": "#5a14ff", "red": "#ff0618", "white": "#ffe9f0"}
TAILS = 9
GAP = np.pi / 2 / TAILS


def setup(cube):
    at = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    floor, roof = y < -0.8, y > 0.8
    # The lash laid along the frame, for each top corner it can crack at: 0 where it starts, 4 at the crack, 5 at its tip
    paths = []
    for side in (-1, 1):
        d = np.full(cube.n, 99.0, np.float32)
        flat = np.abs(z) > 0.8
        d = np.where(flat & roof, 4 + (1 - side * x), d)
        d = np.where(flat & (side * x > 0.8), 3 + y, d)
        d = np.where(flat & floor, 1 + side * x, d)
        paths.append(d.astype(np.float32))
    # Angle and distance from the handle: in a bottom front corner, or in the middle
    grips = []
    for side in (-1, 1):  # the handle is on this side and the tails fly to the other
        across, high = 1.2 - side * x, y + 1.2
        grips.append((np.arctan2(high, across) + 0.10 * (1 - z), np.hypot(high, across)))
    grips.append((np.arctan2(y, x) + 0.12 * (1 - z), np.hypot(x, y)))
    around = np.arctan2(x, z)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "floor": floor.astype(np.float32), "paths": paths, "grips": grips, "around": around.astype(np.float32),
            "near": np.where(z > 0, 1.0, 0.45).astype(np.float32),
            "tips": [np.sqrt(np.square(x - s) + np.square(y - 1) + np.square(0.6 * (z - 1))) for s in (-1, 1)],
            "side": 0, "kick": 9.0, "snap": 9.0, "hits": 0, "whirl": 0.0, "coil": 0.0, "flare": 0.0, "shiver": 0.0}


def strokes(angle, reach, gap, turn, width):
    """Straight tails from one handle. Which tail is nearest each light, and how much it covers it."""
    q = (angle - turn) / gap
    k = np.rint(q)
    off = reach * np.abs(np.sin((q - k) * gap))
    return k.astype(int), np.clip((width * (0.45 + 0.3 * reach) - off) * 24, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    hard = max(storm, 0.8 * drive)
    build = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.since > 4 else 0.0
    x, y = st["x"], st["y"]
    if f.discontinuity:
        st["kick"] = st["snap"] = 9.0

    st["kick"] += beats
    st["snap"] += beats
    if ear.kick and st["kick"] > 0.7:
        st["kick"] = 0.0
        st["flare"] = 1.0
    if ear.snap and st["snap"] > 0.85 or s.drop or drive > 0.5 and st["snap"] > 4 and ear.beat:
        st["snap"] = 0.0
        st["hits"] += 1
        st["side"] ^= 1
    st["flare"] *= np.exp(-beats / 0.45)
    growl = h.level * hard
    st["shiver"] += beats * 5
    st["coil"] += beats * (0.12 + 0.35 * drive + 0.5 * ear.rumble)
    st["whirl"] += beats * (0.10 + 0.55 * st["flare"] + 0.25 * h.level)
    kick, snap, side = st["kick"], st["snap"], st["side"]
    thump, crack = float(np.exp(-kick / 0.45)), float(np.exp(-snap / 0.35))

    act = (s.scene + s.drops - 1) % 4 if storm > 0.4 and s.drops else -1
    if s.drops and s.since < 24:
        act = 0
    violet, red, white = ink = np.zeros((3, len(x)), np.float32)

    # The coil on the floor, plaited, and always creeping
    plait = np.clip(np.sin(9 * st["around"] - 5 * st["coil"]) * 4 + 1.5, 0, 1)
    violet += st["floor"] * st["near"] * plait * (0.35 + 0.25 * drive + 0.4 * thump * drive) * (1 - 0.6 * build)

    # The lash: a bump runs from the handle to the corner, and the crack lights its whole length
    quiet = 1 - hard
    for one in ((0, 1) if act == 3 else (side ^ 1,)):  # winding up for the next corner
        d = st["paths"][one]
        run = kick * (4.4 if act == 3 else 2.4) if drive > 0.4 else (st["coil"] * 4) % 7
        back = run - d
        length = 0.7 + 0.9 * hard
        bump = np.clip(back * 9, 0, 1) * np.clip((length - back) * 3, 0, 1) * (d < 5)
        power = (0.5 + 0.5 * hard) * (1 - 0.7 * build)
        violet += bump * st["near"] * power
        white += np.clip(1 - np.abs(back) / 0.10, 0, 1) * (d < 5) * st["near"] * power * 0.7
    for one in ((0, 1) if act == 3 else (side,)):
        d = st["paths"][one]
        laid = (d < 5) * st["near"] * np.clip((snap * 14 - (4 - d)) * 2, 0, 1)
        violet += laid * float(np.exp(-snap / 0.7)) * (0.35 + 0.5 * hard) * (1 - build)
        gap = st["tips"][one]
        white += np.clip(1.6 - gap / 0.22, 0, 1) * float(np.exp(-snap / 0.5)) * (1 - 0.8 * quiet * build)
        ring = np.clip(1.5 - np.abs(gap - 0.2 - 2.2 * snap) / 0.07, 0, 1) * float(np.clip(1.1 - snap, 0, 1))
        white += ring * 0.5 * hard
        red += ring * 0.7 * hard

    # The tails
    burn = (0.42 + 0.5 * h.level + 0.35 * thump) * hard * (1 - 0.9 * build)
    wide = 0.085 + 0.045 * growl * (0.4 + h.pitch) + 0.03 * storm
    fray = 0.05 * growl * np.sin(2 * np.pi * (st["shiver"] + 0.8 * st["z"]))
    if act in (-1, 0, 3) and burn > 0.02:
        angle, reach = st["grips"][side]
        k, on = strokes(angle + fray, reach, GAP, GAP / 2, wide)
        if act == 0:
            many = TAILS
        elif act == 3:
            many = 5
        else:
            many = min(TAILS - 2, 2 + s.opened // 24)
        number = np.arange(TAILS)
        order = number if st["hits"] % 4 < 2 else TAILS - 1 - number
        age = snap - order * 0.075  # they land one after another
        struck = (age > 0) * (0.5 + 0.5 * np.exp(-np.maximum(age, 0) / 1.0))
        struck = np.where((number * 4) % TAILS < many, struck, 0)
        fresh = (age > 0) * np.exp(-np.maximum(age, 0) / 0.16) * (struck > 0)
        inside = (k >= 0) & (k < TAILS)
        k = np.clip(k, 0, TAILS - 1)
        red += on * inside * struck[k].astype(np.float32) * burn * (1.0 if act >= 0 else 0.8)
        white += on * inside * fresh[k].astype(np.float32) * hard * 0.8
    elif act == 1:  # a flail whirled from the middle, five tails one way and a violet three the other
        angle, reach = st["grips"][2]
        _, on = strokes(angle + fray, reach, 2 * np.pi / 5, st["whirl"], wide * 2.6)
        red += on * burn * 1.1
        white += on * crack * 0.6
        _, on = strokes(angle, reach, 2 * np.pi / 3, -0.7 * st["whirl"], wide * 1.7)
        violet += on * (0.4 + 0.6 * thump) * hard
    elif act == 2:  # broad slashes, one way and then the other, leaving welts
        for way, late in ((1, 0.0), (-1, 0.5)):
            way = way if side else -way
            t = snap - late
            if t < 0:
                continue
            lean = (x * way + y) * 0.707 + 0.12 * st["z"] + fray
            cross = (y - x * way) * 0.707
            q = lean * 1.5 + 0.5 * late
            cut = np.clip((0.17 + 0.10 * growl - np.abs(q - np.rint(q))) * 14, 0, 1)
            front = np.clip((t * 9 - 1.5 - cross) * 5, 0, 1)
            red += cut * front * burn * (0.45 + 0.75 * float(np.exp(-t / 0.7)))
            white += cut * np.clip(1.3 - np.abs(t * 9 - 1.5 - cross) / 0.35, 0, 1)

    if s.since < 1.5:  # the first blow bursts from the handle
        angle, reach = st["grips"][side]
        white += np.clip(1.5 - np.abs(reach - 4 * s.since) / 0.2, 0, 1) * (1.5 - s.since)
    np.clip(ink, 0, 1.2, out=ink)
    red *= 1 - 0.6 * np.minimum(violet, 1)
    rgb += ink.T @ np.stack([c["violet"], c["red"], c["white"]])
    rgb *= s.light * alive
