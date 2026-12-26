"""Electronic music of every kind, and songs with no genre at all. Solids turn inside the cube.

You only see where the frame cuts through them. A solid clicks round on each beat: a box, then two
crossing sheets, a ring, and two balls lit only where they overlap. A dot steps through sixteen
places like a sequencer and plays the lead. On a drop the solids turn inside out.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, box, donut, flavour, inside, skin, slab, turned

API = 1
SWATCHES = {"acid": "#b4ff00", "plum": "#b010ff", "ice": "#20c8ff", "coral": "#ff4a28", "white": "#f4f8ff"}
KNOBS = {"size": Knob(1.0, 0.7, 1.4), "edge": Knob(0.13, 0.05, 0.3), "steps": Knob(0.9, 0, 1.3), "spin": Knob(1.0, 0, 2)}
PADS = {"next": Pad("fire", "ice"), "inside out": Pad("hold", "acid"), "steps": Pad("hold", "white"), "spin": Pad("hold", "plum")}
WIRES = (("ice", "coral"), ("acid", "plum"), ("coral", "acid"), ("plum", "ice"))


def setup(cube):
    at = Place(cube)
    return {"score": Score(), "hero": Hero("lead"), "at": at, "xyz": cube.xyz, "angle": 0.0, "goal": 0.0, "pump": 0.0,
            "scene": 0, "last": None, "step": -1, "trail": np.zeros(32), "ring": (at.around * 16).astype(int) % 16,
            "roof": at.y > 0.93, "floor": at.y < -0.93, "flip": 0.0}


def render(f, rgb):
    st, k, at, h = f.state, f.knob, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if s.scene != st["last"] or f.pad["next"].pressed:
        st["last"], st["scene"] = s.scene, st["scene"] + 1
    scene = (st["scene"] - 1 + flavour(f, 4)) % 4
    one, two = (f.colour[n] for n in WIRES[(flavour(f, 16) // 4 + st["scene"] // 4) % 4])
    alive = min(1.0, 3 * f.energy)

    # An eighth of a turn on each beat, quickly, then still. In a breakdown it glides instead.
    if ear.beat and ear.drive > 0.35:
        st["goal"] += np.pi / 8 * k["spin"] * (-1 if f.reverse else 1)
    st["goal"] += beats * (0.10 * (1 - ear.drive) + 0.8 * f.pad["spin"].held)
    if not f.freeze:
        st["angle"] += (st["goal"] - st["angle"]) * (1 - np.exp(-beats / 0.16))
    st["pump"] = 1.0 if ear.kick else st["pump"] * np.exp(-beats / 0.35)
    a, big = st["angle"], k["size"] * (1 + 0.16 * st["pump"] * ear.drive) * (1 + 0.15 * (f.size - 1))
    edge = k["edge"] * (1 + 0.7 * st["pump"])
    p = turned(st["xyz"], a, 0.62 * a, 0.3)
    parts = []
    if scene == 0:
        parts = [(box(p, 1.12 * big, 0.62 * big, 1.12 * big), one), (box(p, 0.5 * big, 1.5, 0.5 * big), two)]
    elif scene == 1:
        parts = [(slab(p, 0.10 * big), one), (slab(turned(st["xyz"], -a, 1.2, 0.5 * a), 0.10 * big), two)]
    elif scene == 2:
        parts = [(donut(p, 1.35 * big, 0.28), one), (donut(turned(st["xyz"], 0, 1.57, a), 1.35 * big, 0.16), two)]
    else:
        off = 0.75 * np.array([np.cos(a), 0.4 * np.sin(2 * a), np.sin(a)])
        left, right = ball(st["xyz"] - off, 1.45 * big), ball(st["xyz"] + off, 1.45 * big)
        both = np.maximum(left, right)
        parts = [(both, one), (np.minimum(np.abs(left), np.abs(right)), two)]

    if s.drop:
        st["flip"] = 1.0
    st["flip"] = max(0.0, st["flip"] - beats / 8)
    solid = st["flip"] > 0 or f.pad["inside out"].held
    for i, (d, tint) in enumerate(parts):
        flat = scene == 1 or scene == 3 and i == 0
        shape = inside(d) if solid and i == 0 or flat else skin(d, edge)
        rgb += shape[:, None] * tint * ((0.85 if i == 0 else 0.6) * alive * (0.55 + 0.45 * max(ear.drive, h.level)))

    # The sequencer: roof one way, floor the other. A step stays lit if the lead played on it.
    step = int((ear.beats + min(f.audio.beat, 0.999)) * 4) % 16
    if step != st["step"]:
        st["step"] = step
        st["trail"][step] = 0.35 + 0.65 * max(h.level, ear.crack)
        st["trail"][16 + (15 - step)] = 0.25 + 0.75 * ear.thump
    st["trail"] *= np.exp(-beats / 0.5)
    level = np.where(st["roof"], st["trail"][st["ring"]], 0) + np.where(st["floor"], st["trail"][16 + st["ring"]], 0)
    lit = level > 0.12
    rgb[lit] = rgb[lit] * 0.3 + f.colour["white"] * (level[lit] * max(k["steps"], f.pad["steps"].held) * alive)[:, None]
    rgb *= s.light
