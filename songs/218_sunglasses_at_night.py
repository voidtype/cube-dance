"""The cube wears a pair of black shades in front of a neon sunset.

Four ideas. THE SUN is a big slatted ball, orange over magenta, that only shows where the frame cuts it,
its slits always sinking. THE LENSES are two hard blocks of black, with a gap for the bridge, that slide
down over it and blot it out; all that's left of them is a hot rim. THE GLINT is the riff: every note
sends a slanted white-blue reflection across both lenses, steeper for a higher note. THE LOOK is where
the glasses are: worn, tipped down the nose, turned to the next side, one lens winking.

Intro: night, a single rim drawing itself, and glints on nothing. Breakdown: the shades lift off and the
bare sun goes down. First drop: the shades slam down over a blazing sun. Second drop is the reverse shot:
the world is black and the sunset burns only inside the lenses, one sun sliding out of step in each. In between, a
smaller sun circles the cube and turns violet wherever it passes behind the glass, two sparks run round
the rims, and from the second round of scenes on the slits lean over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sunglasses At Night", "artist": "Camo & Krooked, Tiga, Zyntherius", "bpm": 174, "seconds": 179}
SWATCHES = {"sun": "#ff9a12", "neon": "#ff1464", "dusk": "#6a10d8", "glint": "#7fe0ff", "rim": "#ff2ea0"}
KNOBS = {"glint": Knob(1.0, 0, 1.5), "sun": Knob(0.85, 0.1, 1.2)}
PADS = {"glare": Pad("fire", "glint"), "lift": Pad("hold", "sun")}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    return {"hero": Hero("lead", 280, 1000), "score": Score(), "x": x, "y": y, "z": z,
            "turn": 0.0, "lens": np.array([3.0, 3.0]), "fall": 0.0, "set": 0.0, "glints": [], "draw": 0.0,
            "knock": 0.0, "side": 0, "burn": 0.0, "shows": 0, "gap": 999.0, "hoist": 0.0}


def ramp(v, a, b):
    return np.clip((v - a) / (b - a), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["glints"].clear()
        st["lens"][:] = 3.0
        st["shows"], st["gap"] = 0, 999.0
    st["gap"] += beats
    slammed = s.drop and st["gap"] > 100  # a small lift inside a chorus isn't a new act
    if slammed:
        st["shows"], st["gap"] = st["shows"] + 1, 0.0
    alive = min(1.0, 3 * f.energy)
    x, y, z = st["x"], st["y"], st["z"]
    raging = s.storm > 0.45
    resting = s.calm > 6 and not raging
    intro = st["shows"] == 0 and not raging and not resting
    reverse_shot = st["shows"] >= 2 and st["shows"] % 2 == 0 and raging
    scene = s.scene % 4 if raging else 0
    orbit = scene == 2 and not reverse_shot  # the sun leaves the middle and circles the cube
    late = raging and s.scene >= 4
    blaze = raging and st["gap"] < 1.5  # the first beat of an act: no slits, all heat

    # outside the choruses there's no sun behind the shades, or no shades on it: there lift hauls it up, whole
    hoist = f.pad["lift"].active and not raging

    # --- where the glasses are -------------------------------------------------
    goal_turn = np.pi / 2 * (s.scene // 2 % 2 if raging else 0)
    st["turn"] += (goal_turn - st["turn"]) * (1 - np.exp(-beats / 0.8))
    co, si = np.cos(st["turn"]), np.sin(st["turn"])
    u, w = co * x + si * z, co * z - si * x  # across the face, and through it
    st["knock"] = 1.0 if ear.beat else st["knock"] * np.exp(-beats / 0.35)
    goal = np.array([0.45, 0.45])
    if scene == 1:
        goal -= 0.85  # down the nose: the sun looks over the top
    elif scene == 3:  # a wink, one lens at a time
        goal[(ear.beats // 4) % 2] = -1.0
    if resting or f.pad["lift"].active:
        goal[:] = 2.6
    if slammed:
        st["lens"][:] = 0.45 if st["shows"] % 2 == 0 else 2.8
    st["lens"] += (goal - st["lens"]) * (1 - np.exp(-beats / (0.45 if raging or hoist else 3.0)))
    right = u > 0
    mid = np.where(right, st["lens"][1], st["lens"][0]) - 0.13 * st["knock"] * raging
    # a lens in metres: hard box, the bottom outer corner cut away as on a real pair
    wide = np.abs(np.abs(u) - 0.84) - 0.62
    tall = np.abs(y - mid) - 0.92
    d = np.maximum(np.maximum(wide, tall), 0.75 * (np.abs(u) - 1.2) - (y - mid) - 0.72)
    glass = d < 0

    # --- the sun ---------------------------------------------------------------
    st["fall"] = (st["fall"] + beats / (4 if raging else 8)) % 1.0
    st["set"] = min(1.0, st["set"] + beats / 48) if resting else st["set"] * np.exp(-beats)
    out = 0.0 if intro else 1.0
    st["hoist"] = 1 - (1 - st["hoist"]) * np.exp(-beats / 0.3) if hoist else st["hoist"] * np.exp(-beats / 0.3)
    st["burn"] += (out - st["burn"]) * (1 - np.exp(-beats / 1.0))
    if reverse_shot:  # one sun in each lens, swinging out of step
        swing = np.sin(np.pi / 8 * (ear.beats + f.audio.beat % 1.0))
        cu, cy = np.where(right, 0.95 + 0.5 * swing, -0.95 + 0.5 * swing), np.where(right, 0.5, -0.1) * swing + 0.3
        ball = np.hypot(u - cu, y - cy) - 1.15 - 0.15 * ear.thump
        size = 1.15
    else:
        cy = 0.15 - 1.9 * st["set"]
        cy += (0.3 - cy) * st["hoist"]
        ball = np.sqrt(u * u + (y - cy) ** 2 + 0.35 * (w - 0.5) ** 2) - 1.52 - 0.12 * ear.thump
        size = 1.5
    if orbit:
        way = np.pi / 4 * (ear.beats + f.audio.beat % 1.0)  # once round in two bars
        cy, size = 0.25, 1.05
        ball = np.sqrt((x - 1.15 * np.cos(way)) ** 2 + (z - 1.15 * np.sin(way)) ** 2 + (y - cy) ** 2) - 1.05
    high = ramp(y, cy - size, cy + size)
    lean = 0.45 * u if late else 0.0
    slit = ((y + lean) / 0.8 + st["fall"]) % 1.0 > 0.62 - 0.38 * high  # fatter gaps lower down
    if blaze:
        slit = np.abs(y - cy) < 9.0
        high = np.maximum(high, 0.75)
    if hoist:
        slit = np.abs(y - cy) < 9.0
    sun = (ball < 0) & (slit | orbit)
    behind = sun & glass
    if blaze and reverse_shot:
        sun = glass  # both lenses full of fire
    elif not orbit:
        sun = sun & (glass if reverse_shot else ~glass)
    hue = high[:, None]
    tint = np.where(hue > 0.5, c["neon"] + (c["sun"] - c["neon"]) * (2 * hue - 1),
                    c["dusk"] + (c["neon"] - c["dusk"]) * 2 * hue)
    if orbit:
        tint = np.where(behind[:, None], c["dusk"], tint)
    power = 1.15 if blaze else (0.7 + 0.3 * ear.thump if raging else 0.5) * (1 - 0.25 * h.shine)
    rgb += tint * (sun * power * (1.0 if hoist else st["burn"]) * f.knob["sun"] * alive)[:, None]

    # --- the rim, the only part of the black you can see -------------------------
    front = np.abs(w) > 1.05
    rim = (np.abs(d) < 0.075) | (glass & front & (y - mid > 0.62) & (y > 1.24))
    if intro:  # it draws itself, one side then the other
        st["draw"] = (st["draw"] + beats / 32) % 1.0
        pen = -1.4 + 5.6 * st["draw"]
        rim = rim & (u < pen) & (u > pen - 1.8) & (w > 0)
    slam = np.exp(-st["gap"] / 2.0)
    rim_power = 0.35 + 0.35 * st["knock"] if raging else 0.4
    rgb += (c["rim"] + (c["glint"] - c["rim"]) * slam) * (rim * min(1.0, rim_power + slam) * alive)[:, None]
    if raging and not blaze:  # two sparks run round each rim, and meet at the bridge once a bar
        spin = np.arctan2(y - mid, np.abs(u) - 0.84)
        run = np.pi / 2 * ((ear.beats + f.audio.beat) % 4.0 if f.audio.beat < 1 else ear.beats % 4)
        off = np.abs((np.abs(spin) - np.abs(np.pi - run) + np.pi) % (2 * np.pi) - np.pi)
        spark = rim & (off < 0.2)
        rgb[spark] = c["sun"] * alive
    rgb *= s.light

    # --- reflections: the riff ---------------------------------------------------
    glints = st["glints"]
    if h.note and glints and glints[-1][0] < 0.35 and glints[-1][3] > 0.5:
        glints[-1][0] += 0.10  # a quick note kicks the last reflection onward
        glints[-1][3] = 1.0
    elif h.note:
        st["side"] ^= 1
        glints.append([0.0, 0.25 + 0.9 * h.pitch, 1 - 2 * st["side"], 1.0, 0.20])
    if slammed or f.pad["glare"].pressed:
        glints[:] = [[0.0, 0.7, 1, 1.0, 0.42]]
    del glints[:-2]
    shine = np.zeros(len(x), np.float32)
    for g in glints:
        g[0] += beats / 2.2
        g[3] = max(0.55, g[3] - 0.35 * beats)
        far = np.abs(u * g[2] + g[1] * (y - 0.3) + 2.3 - 4.6 * g[0])
        shine = np.maximum(shine, g[3] * (far < g[4]))
    st["glints"] = [g for g in glints if g[0] < 1]
    where = glass if raging else w > 0
    shine = np.minimum(shine, 1) * where * s.hero_light * f.knob["glint"] * alive
    rgb *= (shine < 0.05)[:, None]
    rgb += c["glint"] * shine[:, None]
