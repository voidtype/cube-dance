"""An eye painted by a steady hand, in oxblood, bone white and black, as on an old coffin. The top edge is the
upper lid and the bottom edge the lower one, both only brush strokes with black in the middle. The iris is a
tight bone-white disc that won't stay on the front: it walks right round the cube, cut off by both lids along the
beams and swelling into a round eyeball with a black pupil each time it crosses a post, while a second one
follows on the far side. It jumps on every syllable that's sung. Kicks press the lids thick, claps splash bone.
Every eight bars, and whenever the beat comes back, it winks: the lids let go of the beams and close like two
jaws that meet and bite in the middle of the posts. Then the eye opens looking the other way, painted differently.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Egyptian Lover (fucked grid", "artist": "Space Cowboy", "bpm": 124.2, "seconds": 304}
SWATCHES = {"oxblood": "#b00820", "bone": "#fff0d6", "clay": "#ff4a2a"}

GLANCES = (0.0, -0.14, 0.12, 0.20, -0.06, -0.20, 0.08, -0.10)


def setup(cube):
    p = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (p.x, p.y, p.z))
    # Once round the cube is 4, with 0 in the middle of the front, 1 the right side, 2 the back, 3 the left
    ring = np.where(np.abs(z) >= np.abs(x), np.where(z > 0, x / 2, 2 - x / 2), np.where(x > 0, 1 - z / 2, 3 + z / 2)) % 4
    beam = np.abs(y) > 0.70
    tiles = np.floor((x + 1) * 5) * 7 + np.floor((y + 1) * 5) * 31 + np.floor((z + 1) * 5) * 3
    side = (np.abs(z) < 0.70) & (x > 0.70)
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "ring": ring.astype(np.float32), "y": y, "high": np.abs(y),
        "beam": beam, "upper": beam & (y > 0), "lower": beam & (y < 0), "post": ~beam,
        "far": np.where(z > 0.70, 1.0, 0.16).astype(np.float32), "near": np.where(z > 0.70, 1.0, 0.30).astype(np.float32), "front": z > 0.70,
        "mid": np.abs((ring + 0.5) % 1.0 - 0.5).astype(np.float32),  # 0 in the middle of an edge, 0.5 in a corner
        "rim": np.clip(np.abs(np.abs(y) - 0.86) / 0.13, 0, 1).astype(np.float32),
        "tile": (np.abs(tiles) % 11).astype(int), "deep": ((0.8 - z) / 1.6).astype(np.float32),
        "tail": side & (y > 0.70), "curl": side & (y < -0.70),
        "at": 0.0, "way": 1.0, "glance": 0.0, "aim": 0.0, "look": 0, "press": 0.0, "leaf": 0.0, "clap": 0,
        "drawn": 0.0, "wink": 9.0, "winks": 0, "scene": 0, "calm": 0.0, "flick": 9.0, "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(drawn=0.0, wink=9.0, calm=0.0, scene=0)
    busy = float(np.clip(1.4 * s.drive - 0.2, 0, 1))
    alive = min(1.0, 4 * f.energy)

    # --- when to wink: the beat is back, or eight bars have gone by ---
    if s.drive < 0.4:
        st["calm"] += beats
    back = busy > 0.7 and st["calm"] > 8 and ear.beat
    turn = s.scene != st["scene"] and busy > 0.5
    if (back or turn or s.drop) and st["wink"] > 8:
        st["wink"], st["winks"], st["way"] = 0.0, st["winks"] + 1, -st["way"]
    if busy > 0.7 and ear.beat:
        st["calm"] = 0.0
    st["scene"] = s.scene
    st["wink"] = min(99.0, st["wink"] + beats)
    paint = st["winks"] % 4  # how the lids are painted this time

    # --- the hand, the walk and the glance ---
    st["drawn"] = min(1.0, st["drawn"] + beats / 16 * (alive > 0.3))
    if h.note or ear.snap and h.held < 0.15 and busy > 0.5:
        st["look"] += 1
        st["aim"] = GLANCES[st["look"] % len(GLANCES)]
    st["glance"] += (st["aim"] - st["glance"]) * (1 - np.exp(-dt / 0.045))
    st["at"] = (st["at"] + st["way"] * beats * (0.12 + 0.21 * busy)) % 4
    if ear.kick:
        st["press"], st["flick"] = 1.0, 0.0
    if ear.snap:
        st["leaf"], st["clap"] = 1.0, st["clap"] + 1
    st["press"] *= np.exp(-beats / 0.40)
    st["leaf"] *= np.exp(-beats / 0.55)
    st["flick"] = min(9.0, st["flick"] + beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / 0.04))
    press, leaf, bass = st["press"] * busy, st["leaf"], st["bass"] * busy
    y, high, ring, mid, near = st["y"], st["high"], st["ring"], st["mid"], st["near"]

    # --- the lids, by their outline: a kick squeezes the black middle shut ---
    line = np.clip((st["rim"] - (0.50 - 0.62 * press)) / 0.12, 0, 1)
    if paint == 1:  # dry strokes, running with the eye
        line = line * ((ring * 6 - st["at"] * 3) % 1.0 < 0.62)
    elif paint == 3:  # only the corners of the eye are painted, and the bass pulls them longer
        line = line * (mid > 0.36 - 0.22 * bass)
    # The upper lid runs right across; the lower one is shorter, so the eye is an almond
    lower = st["lower"] * (mid < 0.25 + 0.2 * press) if paint != 3 else st["lower"]
    ink = (st["upper"] * (0.60 + 0.40 * press) + lower * (0.45 + 0.50 * bass)) * line
    corner = 0.14 + 0.46 * bass + 0.25 * (paint == 2)  # the corners open with the bass
    ink += st["post"] * (high < corner) * (0.12 + 0.78 * bass)
    # The first time, the brush goes round from the left of the front
    wet = (ring + 0.5) % 4 / 4 < st["drawn"]
    rgb += (ink * wet * st["far"] * (0.55 + 0.45 * busy) * alive)[:, None] * c["oxblood"]
    if st["drawn"] < 1:
        tip = np.abs((ring + 0.5) % 4 / 4 - st["drawn"]) < 0.02
        rgb += (tip * alive)[:, None] * c["bone"]
    splash = ((st["tile"] + 3 * st["clap"]) % 11 < 2) & wet
    rgb += (splash * st["far"] * leaf * alive * (0.25 + 0.75 * busy))[:, None] * c["clay"]

    # --- the flick past the corner, and the curl that falls from it ---
    run, deep = st["flick"] / 0.8, st["deep"]
    tail = st["tail"] * (np.abs(deep - run) < 0.22) + st["curl"] * (np.abs(deep - run + 0.5) < 0.22)
    rgb += (tail * 0.8 * busy * alive)[:, None] * c["oxblood"]
    rgb *= s.light

    # --- the iris, and the one that follows it on the far side ---
    size = 0.17 + 0.03 * h.level + 0.04 * bass
    shine = s.hero_light * alive * (0.62 + 0.38 * max(h.level, 0.6 * leaf))
    where = st["at"] + st["glance"]
    d = np.abs((ring - where + 1) % 2 - 1)  # two of them, half a lap apart
    tall = 0.70 * np.sqrt(np.clip(1 - np.square(d / (size + 0.05)), 0, 1))
    disc = np.where(st["beam"], d < size, high < tall)
    pupil = np.where(st["beam"], d < 0.022, high < 0.13 + 0.05 * press)
    dark = np.where(st["beam"], d < size + 0.07, high < tall + 0.16)  # a black ring keeps it clear of the lids
    rgb *= (1 - dark)[:, None]
    rgb += (disc * ~pupil * np.maximum(near, 0.45) * shine)[:, None] * c["bone"]

    # --- the wink: two jaws leave the beams, meet in the middle of the posts, and bite ---
    w = st["wink"]
    if w < 3.5:
        shut = min(1.0, w / 0.45) ** 2 if w < 2 else 1 - float(np.clip((w - 2) / 1.5, 0, 1)) ** 2
        lip = 0.17 + 0.86 * (1 - shut)
        rgb *= 1 - shut
        away = high - lip  # behind the lip of each jaw is positive
        edge = np.abs(away) < 0.17
        bite = np.exp(-max(0.0, w - 0.45) / 0.8)
        jaw = (away >= 0.17) & (away < 0.60) & (np.sin(y * 34) > -0.45)
        rgb += (edge * near * alive * (0.75 + 0.25 * bite))[:, None] * c["bone"]
        rgb += (jaw * near * alive * (0.75 + 0.45 * bite))[:, None] * c["oxblood"]
    np.clip(rgb, 0, 1, out=rgb)
