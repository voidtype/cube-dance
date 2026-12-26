"""A die-cut sleeve with a lamp behind it. Slate-blue card slides along the frame, square slots are punched
through it by the kick, and white light stands in the holes until the next sheet slides over and shuts them,
cut off from one side, never faded. The famous burst of sixteenths punches edge after edge like a stuck machine.

One post is the printed colour code: hard blocks of ochre, green and rust that move up one place per bass note.
When the beat leaves, the sheets part and one cold blue plane stands in the dark, turning slowly.
In the chorus the code comes off its post: four tilted cards, one of each colour, step through the cube a notch
a beat with the lamp in their slots. Every eight bars the press moves to different edges.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Blue Monday", "artist": "New Order", "bpm": 130.54, "seconds": 448}
SWATCHES = {"lamp": "#fff6e4", "slate": "#3a5f96", "cold": "#1238ff", "ochre": "#f0a010", "green": "#0c9a48",
            "rust": "#d83408"}
KNOBS = {"lamp": Knob(1.0, 0.3, 1.4), "card": Knob(0.65, 0.0, 1.0), "code": Knob(0.9, 0.0, 1.2)}
PADS = {"punch": Pad("fire", "lamp"), "plane": Pad("hold", "cold")}

CODE = 2  # the post with the printed strip
# Where the press works: edges on even beats, on odd beats, and one at a time in a burst
PRESS = [([10, 8], [5, 1], [0, 4, 6, 0, 4, 6]),        # rails across, top front with bottom back
         ([3, 7], [11, 9], [1, 10, 5, 8, 1, 10]),      # rails in depth
         ([0, 6], [4, 10], [10, 11, 5, 3, 10, 11]),    # posts, then the lid goes round
         ([10, 1, 0], [5, 8, 4, 6], [3, 11, 7, 9, 3, 11])]  # the front card, then the back one
SLOTS = 6


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    return {"voice": Hero("voice"), "bass": Hero("bass"), "score": Score(fade=False), "at": at,
            "along": np.clip(cube.xyz01[np.arange(cube.n), axis], 0, 0.9999),
            "open": np.zeros(12), "slide": 0.0, "burst": 0, "gap": 9.0, "next": [10, 8], "sheet": 0.0,
            "tape": np.array([0, 1, 3, 2, 2, 3, 1, 0, 3, 2, 0, 3, 1, 1, 3, 2]), "step": 0, "nudge": 0.0,
            "calm": 0.0, "yaw": 0.3, "big": 0.0, "spin": 0.5, "notch": 0.0, "goal": 0.0, "flash": 0.0}


def render(f, rgb):
    s, c, k, g = f.state, f.colour, f.knob, f.state["at"]
    score = s["score"].follow(f, s["voice"])
    ear, span = score.ear, score.span
    bass = s["bass"].hear(f.audio, ear, f.dt, span)
    beats = f.dt / span
    if f.discontinuity:
        s["open"][:] = 0
        s["calm"] = s["big"] = s["flash"] = 0.0
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down)))

    ease("calm", max(float(score.calm > (3 if score.opened >= 16 else 24)), f.pad["plane"].held), 1.5, 0.4)
    chorus = score.since < 64 or bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    ease("big", float(chorus and score.drive > 0.4), 0.08, 1.0)
    big, calm = s["big"], s["calm"]

    # --- the press ---------------------------------------------------------
    s["open"] = np.maximum(0, s["open"] - beats / 0.62)
    s["gap"] += beats
    s["sheet"] = min(1.0, s["sheet"] + beats / 0.7)
    even, odd, turn = PRESS[(ear.beats // 32) % 4]
    hit = ear.beat or f.pad["punch"].pressed
    if hit:
        now, s["next"] = (even, odd) if ear.beats % 2 else (odd, even)
        s["open"][now] = 1.0
        s["sheet"], s["burst"] = 0.0, 0
        s["slide"] += 1
        s["goal"] += 1
    elif (ear.kick or ear.snap) and s["gap"] > 0.17:  # between beats: the stutter
        s["open"][turn[s["burst"] % 6]] = 1.0
        s["burst"] += 1
    if hit or ear.kick or ear.snap:
        s["gap"] = 0.0
    s["flash"] = 1.0 if hit else max(0.0, s["flash"] - beats / 0.75)
    part = s["along"] * SLOTS % 1.0
    slot = np.abs(part - 0.5) < 0.31
    plain = (1 - big) * alive

    # The next sheet slides over its edges, holes already cut in it, dark for now
    waiting = np.zeros(12)
    waiting[s["next"]] = 1.0
    card = waiting[g.edge] * (s["along"] < s["sheet"]) * ~slot * (g.edge != CODE)
    rgb += c["slate"] * (card * k["card"] * plain * (1 - calm))[:, None]
    # The lamp in the slots, shut from one side by the card sliding past
    shut = (part - 0.19) / 0.62 < s["open"][g.edge]
    lamp = slot * shut * (s["open"][g.edge] > 0) * (g.edge != CODE)
    rgb += c["lamp"] * (lamp * k["lamp"] * plain)[:, None]

    # --- the giant cards of the chorus -----------------------------------------
    s["notch"] += (s["goal"] - s["notch"]) * (1 - np.exp(-beats / 0.12))
    if big > 0.01:
        s["spin"] += beats * 0.035 * (-1 if score.drops % 2 == 0 else 1)
        lean = (0.62, 1.1, 0.3, 1.57)[score.scene % 4]
        p = turned(f.cube.xyz, s["spin"], lean)
        deep = (p[:, 1] + 2.0 + 0.25 * s["notch"]) / 1.0
        which, inside = (np.floor(deep).astype(int)) % 4, deep % 1.0
        sheet = inside < 0.36
        hole = (np.abs((p[:, 0] / 0.42 + 0.5 * which) % 1.0 - 0.5) < 0.27) & (np.abs(inside - 0.18) < 0.13)
        inks = np.stack((c["ochre"], c["green"], c["rust"], c["slate"] * 0.8))[which]
        rgb += inks * (sheet * ~hole * big * alive * (0.42 + 0.25 * s["flash"]))[:, None]
        lit = (np.abs(inside - 0.18) < 0.13 * s["flash"]) & hole
        rgb += c["lamp"] * (lit * big * alive * k["lamp"])[:, None]
        # The burst still punches real edges, over the top
        burst = np.zeros(12)
        burst[turn] = s["open"][turn] if s["burst"] else 0.0
        rgb += c["lamp"] * (slot * (burst[g.edge] > 0.35) * (g.edge != CODE) * big * alive)[:, None]

    # --- the plane --------------------------------------------------------------
    s["yaw"] += beats * 0.045
    sung = s["voice"].shine * float(score.opened > 32) * 0.6 * (1 - big)
    plane = max(calm, sung if sung > 0.25 else 0.0)
    if plane > 0.02:
        off = np.abs(np.cos(s["yaw"]) * f.cube.xyz[:, 0] - np.sin(s["yaw"]) * f.cube.xyz[:, 2])
        cut = off < 0.05 + 0.15 * plane
        rgb *= (1 - cut * plane)[:, None]
        rgb += (c["cold"] * (0.8 + 0.2 * s["voice"].level)) * (cut * plane * alive)[:, None]
        rgb += c["lamp"] * ((np.abs(off - 0.05 - 0.15 * plane) < 0.018) * plane * calm * 0.6 * alive)[:, None]

    # --- the colour code, one block per bass note -----------------------------------
    if bass.note:
        s["step"] += 1
        s["nudge"] = 1.0
    s["nudge"] *= np.exp(-beats / 0.2)
    block = g.up * 11
    post = (g.edge == CODE) & (block % 1.0 > 0.12)
    ink = s["tape"][(block.astype(int) - s["step"]) % 16]
    inks = np.stack((c["ochre"], c["green"], c["rust"], np.zeros(3, np.float32)))[ink]
    rgb[post] = (inks * (k["code"] * alive * (0.4 + 0.6 * max(s["nudge"], 0.6 * bass.level)) * (1 - 0.6 * calm)))[post]
    f.light("punch", c["lamp"], 0.2 + 0.8 * s["flash"])
