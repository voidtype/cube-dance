"""The green flash. A fat orange sun sinks down one side of the cube and squashes flat on a hard sea line,
while its reflection climbs from below to meet it and glitter runs over the floor towards you. The singer
stokes it. The drop is the instant it vanishes: an emerald blink splits off the horizon, up and down at once.
Then it's violet dusk with a copper rim, the edge of the Earth's own shadow wheeling round the frame, and each
sung note leaves a green afterimage of the sun on a corner, like the spot in your eye after staring at it.
Later the rim breaks into falling horizons, and then days run past: sun and violet moon circle through the sea,
with a green blink at every sunset. The second drop starts with those days, twice as fast.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Sun Goes Down", "artist": "Nu:Logic", "bpm": 174, "seconds": 271}
SWATCHES = {"sun": "#ff7408", "ember": "#ff2a04", "yolk": "#ffc040", "emerald": "#00ff70",
            "violet": "#6a14ff", "copper": "#ff5218", "moon": "#b48cff"}
SEA = -0.35  # metres, the height of the horizon
WALK = (0, 7, 2, 5, 3, 4, 1, 6)  # corners for the afterimages, each far from the last


def setup(cube):
    p = cube.xyz.astype(np.float32)
    corner = np.stack([np.linalg.norm(p - c, axis=1) for c in cube.corner_xyz]).astype(np.float32)
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube), "p": p, "corner": corner,
            "h": 1.0, "dusk": 0.0, "turn": 0.0, "fall": 0.0, "days": 0.0, "blink": 9.0, "side": -1.0,
            "spots": np.full(8, 9.0), "spot": 0, "glit": 0.0, "voice": 0.0, "kick": 0.0, "stay": 0.0, "act": -1}


def sun(p, y, z, rx, ry):
    """Metres to a squashed ball, roughly."""
    r = np.sqrt(np.square(p[:, 0] / rx) + np.square((p[:, 1] - y) / ry) + np.square((p[:, 2] - z) / rx))
    return (r - 1) * ry


def render(f, rgb):
    v, c, at = f.state, f.colour, f.state["at"]
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, p, beats = s.ear, v["p"], f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    y = p[:, 1]
    if f.discontinuity:
        v.update(h=1.0, dusk=0.0, blink=9.0, side=-1.0)
        v["spots"][:] = 9.0

    def add(mask, colour):
        rgb[:] += mask[:, None] * colour

    if s.drop:
        v["blink"], v["dusk"], v["h"] = 0.0, 1.0, 0.0
    v["blink"] += beats
    night = s.drops > 0 and s.calm < 6
    if not night and v["dusk"] > 0.95 and s.calm >= 6:  # a new day. It sets on the other side
        v["h"], v["side"] = 1.0, 1.0 if s.drops % 2 else -1.0
    v["dusk"] += (night - v["dusk"]) * (1 - np.exp(-beats / 4))
    v["kick"] = max(ear.thump, v["kick"] * np.exp(-beats / 0.7))
    v["voice"] += (h.level - v["voice"]) * (1 - np.exp(-beats / 0.4))
    dusk, day = v["dusk"], 1 - v["dusk"]

    # --- dusk: the rim of the Earth's shadow, falling horizons, or whole days running past
    if dusk > 0.02:
        act = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 3
        push = 0.75 + 0.5 * ear.rumble
        if act == 0:
            v["turn"] += beats * push * np.pi / 8
            lean, way = v["turn"], 0.35 * v["turn"]
            n = np.array([np.sin(lean) * np.cos(way), np.cos(lean), np.sin(lean) * np.sin(way)], np.float32)
            d = p @ n
            add((d < 0) * (d > -0.62) * (1 + 0.8 * d) * dusk * (1.2 + 0.3 * v["kick"]), c["violet"])
            add(skin(d - 0.05, 0.14 + 0.16 * v["kick"]) * dusk * (0.95 + 0.4 * v["kick"]), c["copper"])
        elif act == 1:
            v["fall"] += beats * push * 0.4
            gap = 1.3  # metres between one horizon and the next
            tilt = y + 0.22 * p[:, 0]
            d = (tilt + v["fall"]) % gap
            add((d < 0.17) * dusk * (0.9 + 0.4 * v["kick"]), c["copper"])
            add((d >= 0.17) * (d < 0.48) * dusk * 0.85, c["violet"])
        else:
            was = v["days"]
            v["days"] += beats * push / (16 if s.drops < 2 else 8)
            a = 2 * np.pi * v["days"]
            for sign, col, r in ((1, c["sun"], 1.12), (-1, c["violet"], 0.95)):
                q = np.stack((p[:, 0] - sign * 1.3 * np.cos(a), y - SEA - sign * 1.45 * np.sin(a)), 1)
                d = np.sqrt(np.square(q).sum(axis=1)) - r
                shown = inside(d) * (y > SEA)
                add(shown * dusk * (1.0 + 0.35 * v["kick"]) * (1.0 if sign > 0 else 0.9), col)
                add(skin(d, 0.06) * (y < SEA) * dusk * 0.45, col)
            add((np.abs(y - SEA) < 0.05) * dusk * 0.8, c["copper"])
            if int(was - 0.5) != int(v["days"] - 0.5) and v["blink"] > 3:
                v["blink"] = 0.35  # a smaller one at each sunset
        star = (at.grain > 0.988) * (y > 0) * np.square(np.sin(2 * np.pi * (at.lane + 0.12 * f.t + at.grain * 70)))
        add(star * dusk * 0.6, c["moon"])

    # --- day: the sun, held by the frame wherever it cuts it
    if s.togo < 40:
        v["h"] = max(0.0, v["h"] - v["h"] * min(1.0, beats / max(s.togo, 1e-3)))
    elif not night:
        v["h"] += (0.62 - v["h"]) * (1 - np.exp(-beats / 70))
    rgb *= s.light
    v["glit"] += beats * 0.5
    if day > 0.02:
        lo = v["h"]
        flat = np.clip(1 - lo / 0.65, 0, 1)
        ry, rx = 1.35 * (1 - 0.55 * flat), 1.7 + 0.4 * flat
        mid = SEA - ry * 0.9 + lo * (1.35 + ry)
        z = 1.3 * v["side"]
        up = y > SEA
        d = np.where(up, sun(p, mid, z, rx, ry), 9)
        glow = day * alive * s.hero_light * (0.36 + 0.42 * v["voice"])
        # Hot in the middle, red at the skin and redder as it goes down
        core = np.clip(-d / 0.55, 0, 1)[:, None]
        body = c["ember"] + (c["sun"] - c["ember"]) * np.clip(core + 0.7 * lo, 0, 1) \
            + (c["yolk"] - c["sun"]) * core * (0.4 + 0.6 * v["voice"]) * min(1.0, lo * 2)
        rgb += (inside(d) * glow)[:, None] * body
        # The reflection comes up from below, broken into bars that slide
        e = np.where(up, 9, sun(p, 2 * SEA - mid, z, rx, ry))
        bars = np.sin(2 * np.pi * (y * 4.2 + 0.5 * v["glit"] + 0.15 * np.sin(5 * p[:, 0]))) > 0.0
        side = np.sin(2 * np.pi * (p[:, 2] * 2.2 - v["glit"] * np.sign(-z))) > 0.45
        path = (y < -1.15) * side * (np.abs(p[:, 0]) > 1.1) * (0.3 + 0.7 * v["voice"]) * np.clip(1 - np.abs(p[:, 2] - z) / 2.6, 0, 1)
        rgb += ((inside(e) * bars * 0.7 + 0.8 * path) * glow)[:, None] * c["ember"]
        rgb += (((np.abs(y - SEA) < 0.045) * day * alive * s.hero_light * (0.45 + 0.5 * flat)))[:, None] * c["yolk"]

    # --- the hero in the dusk: a green spot stays in the eye after each note
    if h.note and dusk > 0.5 and v["blink"] > 1.5:
        v["spot"] = (v["spot"] + 1) % 8
        v["spots"][WALK[v["spot"]]] = 0.0
    v["spots"] += beats
    for i, age in enumerate(v["spots"]):
        if age < 4 and dusk > 0.05:
            r = 0.88 - 0.10 * age
            lit = min(1.0, age * 5 + 0.2) * 1.2 * np.exp(-age / 1.8) * dusk
            near = np.flatnonzero(v["corner"][i] < r)
            rgb[near] = rgb[near] * (1 - 0.8 * min(1.0, lit)) + c["emerald"] * (lit * s.hero_light)

    # --- the green flash: the horizon splits and the two halves fly apart
    b = v["blink"]
    if b < 2.2:
        reach = 1.75 * (1 - np.exp(-b / 0.55))
        off = np.abs(y - SEA) - reach
        rgb *= 1 - 0.9 * np.exp(-b / 0.7) * (off > 0)[:, None]
        sheet = inside(np.abs(off + 0.17) - 0.20 - 0.16 * np.exp(-b))
        rgb += (sheet * min(1.0, 2.2 * np.exp(-b / 1.0)))[:, None] * c["emerald"]
