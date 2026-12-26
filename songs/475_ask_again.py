"""A fortune-telling ball. The cube is full of ink-blue liquid and an answer floats somewhere in it.

In the quiet a pale, blurry triangle rises from below, turns a point towards the crowd and sinks again without
saying anything. At the drop it hits the window flat and sharp: one violet triangle wedged into the front frame with
a black margin round it. Each kick turns it over, point up, point down, and the die behind it twists to catch up.
Each snare shakes the ball: the ink slops to one side and a three-sided ripple runs out past the corners. Later the
answer comes as an outline, then spins, and the second drop breaks it into four that argue from corner to corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Could This Be - Original", "artist": "Noisia", "bpm": 172.0, "seconds": 245}
SWATCHES = {"ink": "#0a22d8", "answer": "#8a2cff", "pale": "#cdd6ff", "ripple": "#38c4ff"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {
        "hero": Hero("voice", 300, 560), "score": Score(), "at": Place(cube),
        "x": x, "y": y, "z": z,
        "deep": np.clip((1.3 - z) / 2.6, 0, 1),     # 0 at the window, 1 at the back
        "turn": 0.0, "goal": 0.0, "late": 0.0, "q": 0.0, "float": 0.0, "since": 9.0, "flips": 0,
        "tilt": 0.0, "swing": 0.0, "side": 1.0, "rings": [], "size": 0.8, "sharp": 0.0, "hit": 0.0,
    }


def three(u, v, r):
    """Metres to a three-sided shape with its point up, negative inside. r is centre to side."""
    return np.maximum(-v, 0.866 * np.abs(u) + 0.5 * v) - r


def spun(u, v, a):
    c, s = np.cos(a), np.sin(a)
    return c * u + s * v, c * v - s * u


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["rings"], st["tilt"], st["swing"] = [], 0.0, 0.0
    x, y, z, deep = st["x"], st["y"], st["z"], st["deep"]
    drive, storm = s.drive, s.storm
    here = f.track.phrase.kind if f.track and f.track.phrase else ""
    if here == "intro" and not s.drops:
        drive = 0.3 * drive                              # nobody has shaken it yet
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.since > 8 else 0.0   # the last two bars before an answer
    st["q"] += beats * (0.22 + 0.5 * drive)
    st["float"] += beats / 20
    st["since"] += beats
    st["hit"] *= np.exp(-beats / 0.5)
    q = st["q"]
    scene = 0 if s.since < 16 else (s.scene + 3 * max(0, s.drops - 1)) % 4
    if storm < 0.7:
        scene = 0 if s.scene % 2 == 0 else 1

    # What the drums do: turn the die over, shake the ball
    if s.drop:
        st["goal"] = np.pi / 3 * (2 * round(st["goal"] * 3 / np.pi / 2) + 1)    # point down: wide across the top
        st["since"], st["hit"], st["flips"] = 0.0, 1.0, 0
        st["rings"] = [0.0]
    elif drive > 0.4 and (ear.kick and st["since"] > 0.8 or ear.beat and st["since"] > 1.9):
        st["goal"] += np.pi / 3 * (3 if scene == 2 else 1)
        st["since"], st["hit"] = 0.0, 1.0
        st["flips"] += 1
    if ear.snap and drive > 0.4 and (not st["rings"] or st["rings"][-1] > 0.7):
        st["rings"] = st["rings"][-2:] + [0.0]
        st["side"] = -st["side"]
        st["swing"] += 2.4 * st["side"]
    if drive < 0.4:
        st["goal"] += beats * 0.13
    pace = 0.32 if scene == 2 else 0.12
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / pace))
    st["late"] += (st["goal"] - st["late"]) * (1 - np.exp(-beats / 0.6))
    step = min(beats, 0.25)
    st["swing"] += (-5.0 * st["tilt"] - 1.1 * st["swing"]) * step
    st["tilt"] += st["swing"] * step
    st["sharp"] += ((1.0 if drive > 0.4 else 0.0) - st["sharp"]) * (1 - np.exp(-beats / (0.2 if drive > 0.4 else 3)))
    sharp = st["sharp"]

    # The die: blurry and drifting up from below, or flat against the glass
    rise = -1.0 + 1.0 * np.sin(2 * np.pi * st["float"] - 1.2)
    low = rise * (1 - sharp) - 1.5 * hold * sharp
    big = 1.08 + 0.13 * ear.rumble * sharp + 0.35 * np.exp(-s.since / 4) - 0.35 * hold
    st["size"] += (big - st["size"]) * (1 - np.exp(-beats / 0.15))
    size = st["size"]
    lag = np.clip(st["late"] - st["turn"], -1.6, 1.6)
    if scene == 3 and hold == 0:
        # four answers, two corners at a time
        now = (x * y > 0) == (st["flips"] % 2 == 0)
        u, v = np.abs(x) - 1.05, np.abs(y) - 0.95
        u, v = spun(u, v, np.pi / 4 + 2 * np.pi / 3 * (st["turn"] * 3 / np.pi % 1))
        d = three(u, v, np.where(now, 0.62 * size, 0.22))
    else:
        u, v = spun(x, y - low, st["turn"] + lag * deep)
        d = three(u, v + 0.24 * sharp, size)              # its flat side sits along a rail
    soft = 0.04 + 0.55 * (1 - sharp)
    body = np.clip(0.5 - d / soft, 0, 1)
    rim = np.clip(1.6 - np.abs(d + 0.07) / 0.07, 0, 1) * sharp
    if scene == 1:                                        # an outline with a smaller one inside it
        body = body * 0.10 + np.clip(1.5 - np.abs(d + 0.16) / 0.13, 0, 1) * 0.9
        body += 0.8 * np.clip(1.5 - np.abs(d + 0.62) / 0.12, 0, 1)

    # The ink, with a black margin round the answer
    swirl = np.sin(1.9 * x + 1.4 * np.sin(1.6 * y + q) + q) + np.sin(2.3 * z - 1.7 * y - 0.8 * q + 1.2 * x)
    top = -0.35 + 1.15 * drive + 0.35 * ear.rumble + st["tilt"] * x + 0.10 * np.sin(2.4 * x + 1.8 * z + 3 * q) - 1.5 * hold
    wet = np.clip((top - y) * 9, 0, 1)
    margin = np.clip((d - 0.10) * 5, 0, 1)
    ink = wet * margin * (0.05 + 0.85 * np.clip(3 * swirl - 3.0, 0, 1)) * (0.45 + 0.35 * drive + 0.30 * ear.rumble)
    skin = np.clip(1.4 - np.abs(top - y) / 0.06, 0, 1) * margin
    fade = alive * (1 - 0.65 * hold)
    rgb += c["ink"] * (ink * fade)[:, None]
    rgb += c["ripple"] * (skin * (0.35 + 0.3 * drive) * fade)[:, None]

    # The ripple of a shake: three straight sides running outwards
    if st["rings"]:
        st["rings"] = [r + beats for r in st["rings"] if r + beats < 1.3]
        a, b = spun(x, y, st["turn"] + np.pi / 3)
        for r in st["rings"]:
            edge = three(a, b, 0.55 + 1.5 * r)
            rgb += c["ripple"] * (np.clip(1.5 - np.abs(edge) / 0.10, 0, 1) * (1.2 - 0.85 * r) * drive
                                  * np.clip(1 - 1.5 * deep, 0, 1) * fade)[:, None]

    rgb *= s.light

    # The answer itself
    near = np.clip(1 - 1.7 * deep, 0, 1) + 0.25 * (deep > 0.95) * (scene == 2)
    glow = 0.40 + 0.35 * h.level + 0.30 * st["hit"]
    say = sharp * (1 - 0.6 * hold)
    tone = c["pale"] * (0.62 * (1 - sharp)) + c["answer"] * say
    rgb += tone * (body * near * glow * alive * s.hero_light * 1.15)[:, None]
    lip = rim * (deep < 0.1) * (0.25 + 0.55 * st["hit"] + 0.4 * h.shine) * say
    rgb += c["pale"] * (lip * alive * s.hero_light)[:, None]
