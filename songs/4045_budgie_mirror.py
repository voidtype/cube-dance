"""A budgie in love with its mirror. On the left half of the front face a powder-blue bird with lemon cheeks and a
white head hops along the floor rail and up the post, and a paler one across the glass does exactly the same. It
sidles up to the silver glass in the middle, offers a gold seed and taps. In each chorus the glass swings on its hook
like a pendulum, the other bird slides out of the frame to the back, and the real one whirls round the front square in
a panic, until the glass swings back. In the last chorus the reflection steps out, and they chase each other round.
Behind them the bars of a blush-pink cage rock with the bass.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lovefool - Radio Edit", "artist": "The Cardigans", "bpm": 111.62, "seconds": 193}
SWATCHES = {"blue": "#1c8cff", "deep": "#0a30c8", "lemon": "#ffe000", "white": "#fff4e6", "ghost": "#8cc4d8",
            "blush": "#ff3c78", "silver": "#b8ccd8", "seed": "#ff9c00"}
LAP = 10.4
# Where the bird perches on each beat, in metres from the hook: down the post, then in along the floor to the glass
HOPS = (4.0, 3.5, 4.0, 4.4, 4.62, 4.4, 4.62, 4.62, 3.9, 3.0, 2.2, 1.4, 2.2, 3.0, 3.9, 4.62)


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rail = np.abs(x) < 0.96
    way = np.where(rail, np.where(y > 0, np.abs(x), 5.2 - np.abs(x)), 2.6 - (y + 1.3))
    front = z > 0.98
    side = np.abs(z) <= 0.98
    # Cage bars: hard dashes across the back and along the sides
    count = np.where(side, z, np.where(rail, x, y)) / 0.65
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "front": np.flatnonzero(front), "rest": np.flatnonzero(~front), "back": np.flatnonzero(z < -0.98),
            "way": way, "round": np.where(x < 0, way, LAP - way), "count": count, "left": x < 0,
            "n": 0, "at_u": 4.0, "face": 1.0, "lap": 4.0, "loose": 0.0, "swing": 0.0, "pace": 0.0, "puff": 0.0,
            "rock": 0.0, "songs": [], "tap": 0.0, "seed": 9.0}


def bird(e, c, puff, pale=0.0):
    """Colours for lights ``e`` metres ahead of a bird's middle: tail, body, lemon cheek, white head."""
    out = np.zeros((len(e), 3), np.float32)
    k = 1.3 + 0.35 * puff
    e = e / k
    paint = lambda a, b, col, much: out.__setitem__((e > a) & (e <= b), col * much)
    paint(-1.05, -0.40, c["deep"], 0.9)
    paint(-0.40, 0.20, c["blue"], 1.05)
    paint(0.20, 0.38, c["lemon"], 1.1)
    paint(0.38, 0.62, c["white"], 1.1)
    out[(e > -1.05) & (e < -0.40) & (e % 0.22 < 0.06)] = 0
    if pale:
        grey = out.max(axis=1, keepdims=True) * c["ghost"]
        cheek = ((e > 0.20) & (e <= 0.38))[:, None]
        out += (np.where(cheek, out, grey) * 0.85 - out) * pale
    return out


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["songs"].clear()
        m["n"] = 0
    if s.drop:
        m["n"] = 0
    elif ear.beat:
        m["n"] += 1
    n, go = m["n"], s.drive
    alive = min(1.0, 3 * f.energy)
    big = s.storm > 0.5
    front, rest = m["front"], m["rest"]
    chase = big and (s.drops >= 2 or n >= 64) and n % 64 >= 32   # the reflection has stepped out
    panic = big and (n % 32 < 14 or chase)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    m["loose"] = ease(m["loose"], float(panic), 0.25)
    m["puff"] = 1.0 if ear.snap else ease(m["puff"], 0.0, 0.3)
    m["tap"] = ease(m["tap"], 0.0, 0.3)
    m["seed"] += beats
    m["rock"] = ease(m["rock"], float(n % 2), 0.1)

    # --- the cage, behind: bars that rock from one set to the other with the beat
    bars = (m["count"][rest] + 0.5 * m["rock"]) % 1.0 < 0.18
    rgb[rest[bars]] += c["blush"] * np.float32((0.10 + (0.40 + 0.35 * panic) * ear.rumble * go) * alive)
    fore = (m["count"][front] + 0.5 * m["rock"]) % 1.0 < 0.20                 # the near bars, behind the birds
    rgb[front[fore]] += c["blush"] * np.float32((0.16 + 0.55 * ear.rumble * go) * alive)
    # and the perch, which bounces
    way, x = m["way"][front], m["x"][front]
    floor = m["y"][front] < -1.05
    rgb[front] += c["blush"] * (floor * (np.abs(x) < 0.35 + 1.0 * ear.thump) * (0.25 + 0.6 * ear.thump) * go * alive)[:, None]

    # --- the glass on its hook
    m["pace"] += beats * np.pi / 2
    m["swing"] = ease(m["swing"], 0.46 if panic else 0.0, 0.5)
    tilt = m["swing"] * np.sin(m["pace"])
    gap = np.abs(m["x"] * np.cos(tilt) + (1.3 - m["y"]) * np.sin(tilt)) - 0.11 - 0.12 * m["tap"]
    pane = np.flatnonzero((gap < 0) & (m["z"] > -0.9))
    rgb[pane] = c["silver"] * np.float32((0.75 + 0.35 * m["tap"]) * alive)
    if s.since < 12:                                       # knocked off its hook: the front jolts lemon and settles
        jolt = np.abs(m["way"][front] - 1.3 * s.since) < 0.55 * np.exp(-s.since / 5)
        rgb[front[jolt]] = c["lemon"] * np.float32(1.1 * alive)

    # --- where the bird goes
    if panic:
        m["lap"] = (m["lap"] - beats * LAP / 4) % LAP     # once round in a bar
        m["at_u"], m["face"] = 3.9, 1.0
    else:
        goal = HOPS[n % 16]
        if ear.beat:
            step = goal - HOPS[(n - 1) % 16]
            m["face"] = -1.0 if step < 0 and n % 16 in (9, 10, 11) else 1.0
            if goal > 4.6:
                m["tap"], m["seed"] = 1.0, 0.0
        m["at_u"] = ease(m["at_u"], goal - 0.10 * m["puff"], 0.10)
        m["lap"] = m["at_u"]
    show = alive * s.hero_light
    rgb *= (1 - 0.35 * h.shine) * s.light

    if h.note:
        m["songs"] = m["songs"][-3:] + [0.0]
    m["songs"] = [age + beats for age in m["songs"] if age < 1.6]

    if m["loose"] > 0.5:
        ring = m["round"][front]
        ahead = (m["lap"] - ring + LAP / 2) % LAP - LAP / 2
        look = bird(ahead, c, m["puff"])
        trail = (-ahead - 1.05) % LAP                      # feathers left in the air behind it
        long = 7.5 if s.since < 16 else 4.6
        loose = (trail < long) & (trail % 0.40 < 0.26)
        look += c["blue"] * (loose * (1 - 0.7 * trail / long))[:, None]
        if chase:
            other = (ahead + LAP) % LAP - LAP / 2
            pal = bird(other, c, m["puff"], 1.0)
            look = np.where(pal.max(axis=1, keepdims=True) > 0, pal, look)
        else:                                              # the other one has slid out to the back
            far = (m["lap"] - m["round"][m["back"]] + LAP) % LAP - LAP / 2
            rgb[m["back"]] += bird(far, c, 0.0, 1.0) * (0.8 * show)
        for age in m["songs"]:
            cry = np.abs(np.abs(ahead) - 0.7 - 2.2 * age) < 0.09
            look += c["lemon"] * (cry * (1.6 - age) * 0.8)[:, None]
    else:
        e = (way - m["at_u"]) * m["face"]
        left = m["left"][front]
        look = np.where(left[:, None], bird(e, c, m["puff"]), bird(e, c, m["puff"], 1.0))
        for age in m["songs"]:                             # its song, answered note for note
            cry = np.abs(np.abs(e) - 0.75 - 2.2 * age) < 0.09
            look += c["lemon"] * (cry * (1.6 - age) * np.where(left, 0.85, 0.5))[:, None]
        if m["seed"] < 1:
            grain = np.abs(np.abs(x) - 0.55 * (1 - m["seed"])) < 0.07
            look += c["seed"] * (grain * floor * 1.2)[:, None]
    lit = look.max(axis=1, keepdims=True) > 0
    rgb[front] = np.where(lit, look * show, rgb[front])
