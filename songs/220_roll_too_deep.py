"""An ocean trench where huge black swells turn over and over with purple light caught underneath.

The bass is the hero: every bass note heaves the water round by part of a turn. The water itself is
never lit, only the violet crescent trapped on the underside of each roller, with a foam-white lip.
Intro and verses: a swell sloshes through the frame, blue at the surface, violet just below it.
Breakdown: the deep. One cold green lantern swims alone over the sea floor and glows with the
voice, then others come to meet it.
First drop: a wave breaks over the top and down, then barrels roll through from side to side, later
twisted like a corkscrew. Second drop: two barrels cross and burn white only where they overlap,
then the rollers fall down the trench. Later drops take turns between the two.
"""
import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score, inside

API = 1
SONG = {"title": "Roll Too Deep (feat. Subsonic)", "artist": "Sub Focus, Subsonic", "bpm": 174, "seconds": 226}
SWATCHES = {"abyss": "#1238ff", "violet": "#6a10ff", "caught": "#c226ff", "foam": "#f0d4ff", "lantern": "#1effb4"}
R = 1.55       # radius of a barrel, metres
REACH = 3.1    # how far out a barrel goes before it comes round again


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    return {"hero": Hero("bass"), "voice": Hero("voice", 350, 1200), "score": Score(), "at": Place(cube),
            "x": x, "y": y, "z": z, "turn": 0.0, "goal": 0.0, "swim": 0.0, "heat": 0.0, "deep": 0.0}


def one(across, y, along, turn, r=R, twist=0.0):
    """A roller seen end on. Gives its caught light, the foam lip, and the whole dark barrel."""
    where = (turn / 2.0 + 0.5) % 1.0 * 2 * REACH - REACH      # two turns to cross
    u = across - where
    spin = -TAU * turn - np.pi / 2 + twist * along
    away = np.hypot(u, y)
    body = away - r
    # The hollow is a smaller barrel pushed off centre. What's left of the big one is a crescent.
    hollow = np.hypot(u + 0.95 * np.cos(spin), y + 0.95 * np.sin(spin)) - r * 0.98
    moon = np.maximum(body, -hollow)
    tip = np.arctan2(np.sin(np.arctan2(y, u) - spin), np.cos(np.arctan2(y, u) - spin))
    lip = inside(moon) * np.clip(1 - np.abs(tip + 0.95) / 0.28, 0, 1)
    return inside(moon), lip, body


def barrel(across, y, along, turn, twist=0.0):
    """One roller and the next one following half a crossing behind."""
    a, la, body = one(across, y, along, turn, twist=twist)
    b, lb, other = one(across, y, along, turn + 1.0, twist=twist)
    return np.maximum(a, 0.7 * b), np.maximum(la, lb), np.minimum(body, other)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    v = st["voice"].hear(f.audio, s.ear, f.dt, s.span)
    x, y, z = st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["goal"] = st["turn"]
        st["heat"] = 0.0

    # Each bass note heaves the water on, and it never quite stops
    st["goal"] += beats * (0.03 + 0.07 * s.storm)
    if h.note:
        st["goal"] += 0.07 + 0.09 * s.storm
        st["heat"] = 1.0
    st["goal"] = min(st["goal"], st["turn"] + 0.45)
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / 0.45))
    st["heat"] *= np.exp(-beats / 0.7)
    st["swim"] += beats * (0.05 + 0.08 * v.level)
    st["deep"] += (float(s.calm > 4) - st["deep"]) * (1 - np.exp(-beats / 3))
    if st["turn"] > 400:
        st["turn"], st["goal"] = st["turn"] - 400, st["goal"] - 400
    turn, heat, deep = st["turn"], st["heat"], st["deep"]
    alive = min(1.0, 0.25 + 3 * f.energy)
    glow = alive * (0.55 + 0.2 * h.level + 0.3 * heat)
    storm = s.storm > 0.6

    if not storm:
        # The swell: a blue surface, violet hanging under it, black below
        act = min(s.opened // 32, 3)
        ahead = z if act % 2 == 0 else x
        top = 0.95 * np.sin(TAU * turn + ahead * 1.15) + 0.35 * np.sin(TAU * turn * 0.5 + (x + z) * 0.6)
        under = top - y
        line = inside(np.abs(under) - 0.07)
        hang = inside(np.abs(under - 0.55) - (0.14 + 0.06 * act + 0.16 * heat))
        dim = 1 - 0.65 * deep
        rgb += (line * (1.0 * alive * dim))[:, None] * c["abyss"]
        rgb += (hang * glow * dim)[:, None] * c["violet"]
        rgb *= s.light
    else:
        act = (max(0, s.drops - 1) * 2 + s.scene) % 4
        if act == 0:
            moon, lip, _ = barrel(z, y, x, turn)
        elif act == 1:
            moon, lip, _ = barrel(x, y, z, turn, twist=0.75)
        elif act == 2:
            a, la, body = one(z, y, x, turn)
            b, lb, other = one(x, y, z, turn + 1.0)
            both = inside(np.maximum(body, other)) * np.maximum(a, b)
            moon, lip = np.maximum(a, b) * 0.65, np.maximum(both, 0.4 * np.maximum(la, lb))
        else:
            # Rollers falling down the trench, two sides out of step
            side = np.where(x > 0, 0.0, 1.0)
            moon, lip, _ = barrel(-y, z, x, turn + side)
        # The wave breaks: a hard front goes over the top and down the far side, black behind it
        if s.since < 3:
            front = np.pi * (1.15 - 1.5 * s.since / 3 * (2 - s.since / 3))
            angle = np.arctan2(y + 0.9, z if s.drops % 2 else x)
            angle = np.where(angle < -np.pi / 2, angle + TAU, angle)
            gone = angle - front
            show = float(np.clip((s.since - 1.5) / 1.5, 0, 1))
            wave = (gone > 0) & (gone < 0.75)
            rgb += (wave * (1 - 0.6 * show))[:, None] * c["caught"]
            moon, lip = moon * show, np.maximum(lip * show, (gone > 0) & (gone < 0.16))
        tint = c["violet"] + (c["caught"] - c["violet"]) * np.clip(0.75 * heat + 0.4 * h.pitch, 0, 1)
        rgb += (moon * glow * 1.15)[:, None] * tint
        rgb += (lip * alive * (0.45 + 0.55 * s.ear.thump))[:, None] * c["foam"]
        rgb *= s.light

    # The lantern: alone over the sea floor, climbing a little when the voice does. The longer
    # it's deep, the more come to meet it, each one swimming higher and the other way
    if deep > 0.02:
        for i in range(3):
            here = float(np.clip((s.calm - 20 * i) / 6, 0, 1)) if i else 1.0
            if here <= 0:
                break
            way = TAU * (st["swim"] * (1, -1.5, 2)[i] + i / 3)
            fish = np.array([1.75 * np.cos(way), -1.3 + 1.0 * i + 0.9 * v.pitch * v.shine, 1.75 * np.sin(way)])
            fish = np.clip(fish, -1.3, 1.3)
            gap = np.sqrt((x - fish[0]) ** 2 + (y - fish[1]) ** 2 + (z - fish[2]) ** 2)
            lamp = np.clip(1.8 * (1 - gap / (0.5 + 0.45 * v.level)), 0, 1) * (0.65 + 0.35 * v.level)
            rgb += (lamp * here * deep * alive * s.hero_light)[:, None] * c["lantern"]
    np.clip(rgb, 0, 1, out=rgb)
