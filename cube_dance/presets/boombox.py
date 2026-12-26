"""Hip-hop, rap and R&B. The cube is a boombox: two sides are speakers and the voice is a white bar.

Kicks punch brackets out of the corners of the left and right sides, and snares answer from the
middle of the front and back. Every eight bars it changes: the speakers, a lowrider that drops one
corner at a time, then a record on the roof that jerks back when the voice scratches it.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, flavour

API = 1
SWATCHES = {"gold": "#ffb000", "grape": "#7a18ff", "teal": "#00d8b4", "brick": "#ff2a18", "voice": "#fff4e0"}
KNOBS = {"punch": Knob(1.0, 0.3, 1.5), "voice": Knob(1.0, 0, 1.4), "bounce": Knob(0.7, 0, 1.2)}
PADS = {"next": Pad("fire", "gold"), "boom": Pad("fire", "brick"), "hold": Pad("hold", "voice"), "low": Pad("toggle", "grape")}
PAIRS = (("gold", "grape"), ("teal", "brick"), ("brick", "gold"), ("grape", "teal"))


def setup(cube):
    at = Place(cube)
    return {"score": Score(fade=False), "hero": Hero("voice", 200, 1200), "at": at, "scene": 0, "last": None,
            "sides": np.abs(at.x) > 0.93, "ends": (np.abs(at.z) > 0.93) & (np.abs(at.x) <= 0.93),
            "bar": (at.z > 0.93) & (at.y > 0.93), "kick": 0.0, "snare": 0.0,
            "tilt": np.zeros(2), "speed": np.zeros(2), "goal": np.zeros(2), "disc": 0.0, "jerk": 0.0}


def render(f, rgb):
    st, k, at, h = f.state, f.knob, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if s.scene != st["last"] or f.pad["next"].pressed:
        st["last"], st["scene"] = s.scene, st["scene"] + 1
    one, two = (f.colour[n] for n in PAIRS[(flavour(f, 4) + st["scene"] // 3) % 4])
    alive = min(1.0, 3 * f.energy)

    st["kick"] = 1.0 if ear.kick or f.pad["boom"].pressed else st["kick"] * np.exp(-beats / 0.75)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.7)
    scene = (st["scene"] - 1) % 3

    if scene == 0:  # the speakers
        reach = 0.12 + 0.78 * st["kick"] * k["punch"]
        cone = st["sides"] & (at.arm < reach)
        rim = st["sides"] & (np.abs(at.arm - reach) < 0.09)
        rgb[cone] += one * (0.45 + 0.40 * st["kick"]) * alive
        rgb[rim] += one * alive
        rgb[st["ends"] & (at.arm > 1 - 0.75 * st["snare"])] += two * st["snare"]
    elif scene == 1:  # the lowrider: a hard sheet on springs, one corner down on each beat
        if ear.beat:
            step = ear.beats % 4
            st["goal"] = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)][step], float) * k["bounce"]
            st["speed"] += st["goal"] * 3
        st["speed"] += ((st["goal"] - st["tilt"]) * 60 - st["speed"] * 6) * min(f.dt, 0.03)
        st["tilt"] = np.clip(st["tilt"] + st["speed"] * f.dt, -1.4, 1.4)
        height = at.y + 0.25 + 0.55 * (at.x * st["tilt"][0] + at.z * st["tilt"][1])
        rgb[np.abs(height) < 0.13] += one * alive
        rgb[(height < -0.13) & (height > -0.13 - 0.5 * st["kick"])] += two * 0.5 * st["kick"]
        rgb[(at.y > 0.93) & at.corner] += two * st["snare"]
    else:  # the record
        if h.note:
            st["jerk"] = -0.9
        st["jerk"] *= np.exp(-beats / 0.35)
        st["disc"] += beats * (0.125 + st["jerk"]) * (-1 if f.reverse else 1) * (not f.freeze)
        turn = (at.around - st["disc"]) % 0.5  # two grooves, across from each other
        roof = at.y > 0.93
        rgb[roof & (turn < 0.24)] += one * alive
        rgb[roof & (turn >= 0.24) & (turn < 0.29)] += f.colour["voice"] * 0.7 * alive
        rgb[~roof & (at.y < -0.93) & (at.arm < 0.9 * st["kick"])] += two * (0.35 + 0.6 * st["kick"])
        rgb[at.post & ((turn < 0.10) | (turn > 0.42)) & (at.up < 0.30 + 0.70 * st["snare"])] += one * 0.8 * alive

    if f.pad["low"].active:
        rgb *= 0.35
    # The voice, on top: a mouth that opens from the middle of the front rail
    wide = max(h.level * h.shine, f.pad["hold"].held) * k["voice"]
    mouth = st["bar"] & (np.abs(at.x) < 0.05 + 0.85 * wide)
    rgb[mouth] = f.colour["voice"] * (0.10 + 0.9 * wide) * alive
    rgb[at.corner] += one * (0.5 * ear.burst)
