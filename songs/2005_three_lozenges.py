"""Three red lozenges pinned at one point, like a badge on a bonnet: hard-edged folded metal plates, each on its
own swivel, slicing the frame wherever they happen to be turned. First one blade alone, then two, then three.
Every sixteen beats they swing round and very nearly line up, then one slips and it falls apart again.
The acid line works them like a lathe: each note shaves a white sliver off the next blade's rim, and the sliver
flies off outwards.

At the drop they snap into place, hold still for one bar, and spin off as a propeller. It tips over into a
helicopter, then the pin fails and the blades tumble separately. The next drop has two propellers, front and
back, turning against each other, and the one after spins on the cube's long diagonal.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Mitsubitchi", "artist": "The Subs", "bpm": 126, "seconds": 320}
SWATCHES = {"red": "#ff0610", "fold": "#a80008", "steel": "#e8f1ff"}
KNOBS = {"spin": Knob(1.0, 0.2, 2.0), "slivers": Knob(1.0, 0.0, 1.5)}
PADS = {"snap": Pad("fire", "red"), "loose": Pad("hold", "steel")}
THIRD = 2 * np.pi / 3
LONG = 1.2                         # half the length of a lozenge, in metres
WIDE = LONG * np.tan(np.pi / 6)    # half its width: three of them would tile a hexagon
SLANT = np.hypot(LONG, WIDE)
# How far each blade is out of true: yaw, pitch, and turn about the pin
ASTRAY = np.array([[1.1, 0.35, 0.5], [-0.8, 0.9, -0.7], [0.4, -1.2, 0.9]])
WANDER = np.array([[0.21, 0.13, 0.17], [-0.17, 0.19, 0.11], [0.13, -0.23, -0.19]])


def setup(cube):
    return {"hero": Hero("lead", 250, 1200), "score": Score(), "at": Place(cube), "xyz": np.array(cube.xyz, np.float32),
            "clock": 0.0, "roll": 0.0, "pace": 0.0, "snap": 99.0, "there": np.array([1.0, 0, 0]), "next": 0,
            "glint": np.zeros(3), "cuts": [], "thump": 0.0, "off": 1.0, "kick": 0.0, "tip": np.zeros(2)}


def lozenge(p, roll, thick, grow=1.0):
    """Metres to a plate with one point on the pin, and which side of its fold each light is on."""
    a, b = np.cos(roll).astype(np.float32), np.sin(roll).astype(np.float32)
    u, w = p[:, 1] * a + p[:, 0] * b, p[:, 0] * a - p[:, 1] * b
    flat = (np.abs(u - LONG * grow) * WIDE + np.abs(w) * LONG - LONG * WIDE * grow) / SLANT
    return np.maximum(flat, np.abs(p[:, 2]) - thick), w > 0


def render(f, rgb):
    v, c, h = f.state, f.colour, f.state["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v.update(snap=99.0, cuts=[], pace=0.0, off=1.0)
    storm = s.drops > 0 and s.storm > 0.45
    scene, kind = s.scene % 3 if storm else 0, (s.drops - 1) % 3
    v["thump"] = max(ear.thump, v["thump"] * np.exp(-f.dt / 0.12))
    v["clock"] += beats
    v["snap"] = min(99.0, v["snap"] + beats)
    if s.drop or f.pad["snap"].pressed:
        v.update(snap=0.0, roll=0.0, pace=0.0, cuts=[])
        v["glint"][:] = 1
    held = v["snap"] < 4
    loose = (storm and scene == 2 or f.pad["loose"].held) and not held

    # How many blades there are yet
    count = 3 if s.drops or held else min(3, 1 + s.opened // 32)
    there = (np.arange(3) < count).astype(float)
    v["there"] += (there - v["there"]) * (1 - np.exp(-beats / 0.3))

    # Nearly lining up: close at the end of each sixteen beats, then the slip
    k = v["clock"] / 16 % 1
    near = 1 - 0.78 * (3 * (k / 0.88) ** 2 - 2 * (k / 0.88) ** 3) if k < 0.88 else 0.22 + 0.78 * ((k - 0.88) / 0.12) ** 0.5
    want = 0.0 if held or storm and not loose else 1.0 if loose else near
    v["off"] += (want - v["off"]) * (1 - np.exp(-beats / (0.05 if held else 0.5)))

    # The propeller winds up after its one still bar, and each kick shoves it
    v["kick"] = 1.0 if ear.kick else v["kick"] * np.exp(-beats / 0.4)
    speed = (0.13 + 0.09 * v["kick"]) * 2 * np.pi * f.knob["spin"]
    aim = 0.0 if held or not storm else speed * min(1.0, (v["snap"] - 4) / 6 + 0.25)
    v["pace"] += (aim - v["pace"]) * (1 - np.exp(-beats / 0.25))
    v["roll"] = (v["roll"] + v["pace"] * beats) % (2 * np.pi)
    lay = np.zeros(2)
    if storm and not held:
        turn = v["snap"] - 4
        if kind == 2:
            lay = np.array([np.pi / 4, 0.615])                      # looking down the long diagonal
        elif scene == 1:
            lay = np.array([0.25 * turn, np.pi / 2 - 0.25])         # tipped over into a helicopter
        else:
            lay = np.array([0.35 * np.sin(turn * np.pi / 16), 0.0])
    v["tip"] += (lay - v["tip"]) * (1 - np.exp(-beats / (0.05 if held else 0.8)))

    if h.note:                                                       # the lathe bites the next blade along
        v["next"] = (v["next"] + 1) % max(1, count)
        v["glint"][v["next"]] = 1.0
        v["cuts"] = v["cuts"][-4:] + [[0.0, v["next"]]]
    v["glint"] *= np.exp(-f.dt / 0.16)
    for cut in v["cuts"]:
        cut[0] += beats
    v["cuts"] = [cut for cut in v["cuts"] if cut[0] < 1.0]

    thick = 1.05 + 0.12 * v["thump"]
    if held or storm and not loose:
        thick = 3.0 if kind != 2 and scene != 1 else 0.85 + 0.15 * v["thump"]
        if held:
            thick = 3.0
    # Two propellers turning against each other, one in front and one behind
    way = np.where(v["xyz"][:, 2] > 0, 1, -1).astype(np.float32) if storm and kind == 1 and not loose else np.float32(1)
    solid = np.zeros(f.cube.n, np.float32)
    fold = np.zeros(f.cube.n, np.float32)
    white = np.zeros(f.cube.n, np.float32)
    stun = np.exp(-v["snap"] / 1.2) if held else 0.0
    thick, stun = float(thick), float(stun)
    size = 1.0 if held or storm and not loose else 1.2     # slack on the pin, so a loose blade still reaches the frame
    for i in range(3):
        glint = float(v["glint"][i])
        if v["there"][i] < 0.05:
            continue
        spin = 2.2 if loose else 1.0
        astray = v["off"] * (ASTRAY[i] + np.sin(v["clock"] * WANDER[i] * spin + i) * 0.8)
        if loose:
            astray = astray + v["clock"] * WANDER[i] * 2.4
        p = turned(v["xyz"], v["tip"][0] + astray[0], v["tip"][1] + astray[1])
        d, side = lozenge(p, np.asarray((v["roll"] + astray[2]) * way + i * THIRD, np.float32), thick,
                          float(v["there"][i]) * size * (1 + 0.05 * glint))
        blade = np.clip(0.5 - d / 0.03, 0, 1)
        solid = np.maximum(solid, blade * float(0.75 + 0.25 * v["thump"]))
        fold = np.where(blade > 0.5, side, fold)
        rim = np.clip(1.6 - np.abs(d) / (0.030 + 0.03 * glint), 0, 1) * (0.10 + 0.9 * glint + stun)
        for age, which in v["cuts"]:
            if which == i:                                           # the shaving, flying off
                sliver = np.clip(1.6 - np.abs(d - 0.06 - 0.75 * age) / 0.035, 0, 1) * (1 - age) ** 1.5
                rim = np.maximum(rim, sliver * f.knob["slivers"])
        white = np.maximum(white, rim)
    fold = fold[:, None]
    rgb += (c["red"] * fold + c["fold"] * (1 - fold)) * (solid * float((1 - 0.25 * h.shine) * s.light))[:, None]
    white = np.minimum(1, white) * float(s.hero_light)
    rgb *= (1 - white)[:, None]
    rgb += c["steel"] * white[:, None]
