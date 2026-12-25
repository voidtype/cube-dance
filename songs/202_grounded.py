"""Roots gripping. Brown and moss-green roots knot round the frame and lift the whole cube out of the ground.

Four ideas. ROOTS draw themselves along the frame from the soil, twisted like rope, thick at the
base and one strand thin at the tip. The GRIP is the growling bass, the hero: every note a lime knot
clenches round a post, hand over hand upwards, wide and loose at first and then tight and hot. The HEAVE
is the drop: each kick hauls the cube up a notch, so the layers of soil jerk down past the posts and
sag back a little. SAP is the singer: pale gold beads that run up inside the roots.

Intro: one root feels its way up one post. Breakdown: the grip lets go and thin hairs hang and sway from
the top. First drop: the heave, then one huge root winding round the cube like a snake, then a pull
from corner to corner. Later drops: the ground tears off at a tilt and the roots dangle from above.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Grounded - Opiuo Remix", "artist": "KOAN Sound/Javeon McCarthy/Opiuo", "bpm": 175, "seconds": 318}
SWATCHES = {"bark": "#a83c08", "clay": "#d81e04", "moss": "#2f8a08", "lime": "#b4ff18", "sap": "#ffd070"}
KNOBS = {"grip": Knob(1.0, 0.3, 1.5), "roots": Knob(1.0, 0.2, 1.4)}
PADS = {"heave": Pad("fire", "clay"), "clench": Pad("hold", "lime")}
TAU = 2 * np.pi
# Each root is a walk from corner to corner. Bits: 4 is x, 2 is y, 1 is z.
UP = ((0, 2, 6, 7), (5, 7, 3, 2), (4, 6, 2, 3), (1, 3, 7, 6))
DOWN = ((2, 0, 1, 5), (7, 5, 4, 0), (6, 4, 5, 1), (3, 1, 0, 4))
PULL = ((0, 2, 3, 7), (0, 4, 6, 7), (0, 1, 5, 7))
POSTS = ((0, 2), (5, 7), (4, 6), (1, 3))


def _root(cube, walk):
    """Distance along the root in edges, and the angle round the pipe it's wound on."""
    far, angle = np.full(cube.n, 99.0, np.float32), np.zeros(cube.n, np.float32)
    for i, (a, b) in enumerate(zip(walk, walk[1:])):
        idx, along = cube.route(a, b)
        axis = {4: 0, 2: 1, 1: 2}[a ^ b]
        side = cube.xyz[idx] - (cube.corner_xyz[a] + cube.corner_xyz[b]) / 2 * 0.95
        u, v = [j for j in range(3) if j != axis]
        new = i + along < far[idx]
        far[idx[new]] = (i + along)[new]
        angle[idx[new]] = np.arctan2(side[:, v], side[:, u])[new]
    on = np.flatnonzero(far < 90)
    return far[on], angle[on], on


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("bass", 50, 240), "voice": Hero("voice", 330, 900), "score": Score(), "at": at,
            "up": [_root(cube, w) for w in UP], "down": [_root(cube, w) for w in DOWN],
            "pull": [_root(cube, w) for w in PULL], "posts": [_root(cube, w) for w in POSTS],
            "grips": [], "count": 0, "haul": 0.0, "goal": 0.0, "grow": 0.0, "beats": 0.0, "wind": 0.0,
            "reach": 0.0, "sap": [], "kick": 0.0, "hair": 0.0, "fist": 9.0}


def rope(root, reach, twist, width=0.0, girth=1.0):
    """A twisted root drawn as far as `reach`: solid at its base, one strand at the tip."""
    far, angle, _ = root
    age = np.clip((reach - far) * 1.1 + 0.25, 0, 1) * girth
    strand = np.cos(angle - far * 2 * TAU + twist)
    return np.clip((strand - 0.80 + 1.5 * age + width) * 5, 0, 1) * (far < reach)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    hero, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, hero)
    ear, step = s.ear, f.dt / s.span
    voice.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["grips"].clear(), st["sap"].clear()
        st.update(grow=0.0, reach=0.0, kick=0.0, fist=9.0)
    st["beats"] += step
    beats = st["beats"]
    heave = ear.beat or f.pad["heave"].pressed
    st["kick"] = 1.0 if heave else st["kick"] * np.exp(-step / 0.5)
    st["fist"] = 0.0 if s.drop else st["fist"] + step
    if s.drop:
        st["goal"] += 1.2
        st["grow"] = 0.2
        st["grips"].clear()
    if heave:
        st["goal"] += 0.24
        st["wind"] += 0.10
    st["goal"] -= 0.025 * step * (s.storm > 0.3)  # the weight sags between pulls
    st["haul"] += (st["goal"] - st["haul"]) * (1 - np.exp(-step / 0.16))
    st["wind"] += 0.012 * step
    storm = s.storm > 0.5
    calm = s.calm > 6 and not storm
    late = s.drops >= 2 or s.scene // 3 % 2 == 1
    k = f.knob["roots"]
    alive = min(1.0, 4 * f.energy)

    def paint(mask, colour, bright=1.0, on=None):
        lit = np.flatnonzero(mask)
        rgb[lit if on is None else on[lit]] += (mask[lit] * bright)[:, None] * colour

    if storm:
        st["grow"] = min(3.2, st["grow"] + 0.10 * step)
        scene = s.scene % 3
        if scene == 0:
            # HEAVE: layers of soil hauled down past the posts. Later the ground tears off at a tilt.
            if late:
                p = turned(f.cube.xyz, 0.4 + 0.05 * beats, 0.55, 0.0)[:, 1]
            else:
                p = f.cube.xyz[:, 1]
            level = (p + st["haul"]) / 1.75
            part = level % 1.0
            torn = 0.15 + 0.10 * np.exp(-max(0.0, st["fist"] - 1) / 1.2)  # the first layer up is a thick one
            paint(part < torn, c["clay"], 0.55 + 0.45 * st["kick"])
            paint((part > torn + 0.05) & (part < torn + 0.095), c["bark"], 0.75)
            for i, r in enumerate(st["down" if late else "up"]):
                paint(rope(r, min(st["grow"], 1.7 if late else 2.2), 0.4 * i + 1.5 * st["haul"], girth=0.75), c["moss" if i % 2 else "bark"], 0.75 * k, r[2])
        elif scene == 1:
            # WIND: one enormous root round the whole cube, tightening on every kick
            way = -1 if late else 1
            turns = 0.75 + 0.18 * st["kick"]
            coil = (at.up * turns * 1.35 - way * at.around - st["wind"] * 1.5) % 1.0
            size = 0.15 + 0.05 * hero.level
            paint(coil < size, c["bark"], 0.85)
            paint((coil > size) & (coil < size + 0.035), c["moss"], 1.0)
            if late:
                other = (at.up * turns * 1.35 + at.around + st["wind"] * 1.5) % 1.0
                paint((other < 0.08) & (coil >= size), c["clay"], 0.8)
        else:
            # PULL: roots shoot from one buried corner to the one across, and haul back
            goal = 0.9 + 2.15 * max(hero.level, 0.6 * st["kick"])
            st["reach"] += (goal - st["reach"]) * (1 - np.exp(-step / (0.3 if goal > st["reach"] else 1.2)))
            for i, r in enumerate(st["pull"]):
                if late:
                    r = (3 - r[0], r[1], r[2])
                paint(rope(r, st["reach"], beats * 0.4, girth=0.8), c[("bark", "moss", "clay")[i]], 0.9 * k, r[2])
                tip = np.abs(r[0] - st["reach"]) < 0.05
                paint(tip, c["sap"], 0.9, r[2])
    elif calm:
        # The grip lets go: hairs hang from the top and sway, two at a time
        st["grow"] = max(0.35, st["grow"] - 0.06 * step)
        st["hair"] += step
        for i, r in enumerate(st["down"]):
            long = 0.55 + 0.35 * np.sin(st["hair"] / 16 * TAU + i * TAU / 4) + 0.9 * st["kick"]
            if int(st["hair"] / 16) % 4 == i:  # one at a time feels its way right down and along the floor
                long += 1.5 * np.sin(np.pi * (st["hair"] / 16 % 1.0)) ** 2
            paint(rope(r, long, st["hair"] * 0.12 * TAU + i, girth=0.35), c["moss"], 0.7 * k * alive, r[2])
            paint(np.abs(r[0] - long) < 0.025, c["sap"], (0.25 + 0.75 * voice.level) * alive, r[2])
    else:
        # One root feels its way out of the soil; more join as the beat goes on
        count = 1 if s.opened < 24 and not s.drops else 2 if s.opened < 56 else 3
        st["grow"] += step * (0.03 + 0.10 * st["kick"])
        if st["grow"] > 3.0:
            st["grow"] = 0.15
        for i, r in enumerate(st["up"][:count]):
            long = st["grow"] * (1 - 0.22 * i)
            paint(rope(r, long, 0.6 * i, girth=0.7), c["bark" if i != 1 else "moss"], 0.8 * k * alive, r[2])
            paint(np.abs(r[0] - long) < 0.03, c["sap"], alive, r[2])

    # SAP: the singer sends a bead up the roots
    if voice.note and len(st["sap"]) < 5:
        st["sap"].append([0.0, st["count"] % 4])
    for bead in st["sap"]:
        bead[0] += 0.55 * step
        r = st["down" if calm or late else "up"][bead[1]]
        paint(np.abs(r[0] - bead[0]) < 0.055, c["sap"], 0.8 * alive, r[2])
    st["sap"] = [b for b in st["sap"] if b[0] < 3]
    rgb *= s.light

    # GRIP: a knot clenches round a post, hand over hand
    if hero.note and (storm or s.drive > 0.4 or hero.level > 0.7):
        st["count"] += 1
        n = st["count"]
        st["grips"].append([n % 4, 0.16 + 0.17 * (n // 2 % 5), 0.0])
        st["grips"] = st["grips"][-3:]
    if st["grips"]:
        hold = f.pad["clench"].held
        for j, g in enumerate(st["grips"]):
            last = j == len(st["grips"]) - 1
            g[2] += step
            tight = np.exp(-g[2] / 0.35)
            size = 0.055 + 0.13 * tight
            bright = (0.35 + 0.65 * max(hero.level, tight)) if last and hero.on or hold else np.exp(-g[2] / 1.0)
            for which in ((g[0], g[0] ^ 1) if storm else (g[0],)):
                far, angle, on = st["posts"][which]
                gap = np.abs(far - g[1])
                knot = gap < size
                # what the hand holds is crushed dark on both sides, so the knot stands clear
                rgb[on[(gap < size + 0.09) & ~knot]] *= 1 - 0.9 * min(1.0, bright)
                rgb[on[knot]] *= 1 - min(1.0, bright)
                bite = np.cos(angle + far * 5 * TAU) > -0.3 - 1.0 * (1 - tight)
                paint(knot & bite, c["lime"], bright * f.knob["grip"] * s.hero_light * (1.0 if storm else 0.8), on)
        st["grips"] = [g for g in st["grips"] if g[2] < 6]
    # THE FIRST GRAB: on a drop all four posts are seized at once, and the fists squeeze shut
    if st["fist"] < 5:
        size = 0.07 + 0.19 * np.exp(-max(0.0, st["fist"] - 0.8) / 0.9)
        fade = min(1.0, (5 - st["fist"]) / 1.5)
        for i, (far, angle, on) in enumerate(st["posts"]):
            # level the first time, then hand over hand, the other way up on each drop
            at_ = 0.5 if s.drops < 2 else 0.68 if (i // 2 + s.drops) % 2 else 0.32
            gap = np.abs(far - at_)
            rgb[on[gap < size + 0.10]] *= 1 - fade
            dug = np.abs((far - at_) / size % 0.5 - 0.25) > 0.03  # dark lines between the fingers
            paint((gap < size) & dug, c["lime"], fade, on)
    np.clip(rgb, 0, 1, out=rgb)
