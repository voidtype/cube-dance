"""A guard dog on a chain. Rusty links lead from a staple in the front bottom corner, up the post, to a low red
shape with a white muzzle. Each kick it lunges, the chain cracks straight and white, and it is jerked back. Soon
there's a second one on the other post: they strain at each other along the top and always stop a hand short.
On the snare the jaws shut: white teeth slam up and down the front posts.

At the drop the staple comes out of the wall. The dogs tear round the front of the cube with the slack chains
whipping after them, a crack of light running down the links, and the bass snarls red along the floor and sides.
In a breakdown one lies chained again, breathing, watching you.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "8718163_Back_Off_Original_Mix", "artist": "", "bpm": 174.0, "seconds": 242}
SWATCHES = {"rust": "#c8400c", "blood": "#ff0a14", "tooth": "#fff4e6", "eye": "#ffd000", "iron": "#8f6a5a"}
KNOBS = {"temper": Knob(1.0, 0.4, 1.6)}
PADS = {"bite": Pad("fire", "tooth")}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # which side of the face each light is on, then how far round: up the left post, over the top, down, back
    side = np.abs(y) > np.abs(x)
    lap = np.where(side, np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2),
                   np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2))
    deep = (1 - z) / 2  # 0 at the front, 1 at the back
    # and for a chained dog: up its own post, then along the top to the middle. Below zero is the floor.
    reach = np.where(side, np.where(y > 0, 1 + (1 - np.abs(x)) / 2, -(1 - np.abs(x)) / 2), (y + 1) / 2)
    flat = np.abs(cube.xyz).argmin(axis=1)
    return {"growl": Hero("bass", 40, 220), "score": Score(), "lap": (lap + 0.4 * deep).astype(np.float32),
            "reach": (reach + 0.5 * deep).astype(np.float32), "fade": np.where(deep < 0.15, 1.0, 0.6 - 0.25 * deep).astype(np.float32),
            "left": x < 0, "front": deep < 0.15, "post": flat == 1, "low": (flat == 0) & (y < 0), "depth": flat == 2,
            "y": np.abs(y), "near": (deep < 0.15) | (flat == 2) & (deep < 0.5), "saw": ((cube.xyz[:, 0] + cube.xyz[:, 2]) * 2.6).astype(np.float32),
            "dog": 0.5, "speed": 0.0, "taut": 0.0, "run": 0.0, "surge": 0.0, "bite": 9.0, "crack": 9.0,
            "loose": False, "pulled": 99.0, "gap": 9.0, "clock": 0.0, "jump": 0}


def dog_and_chain(rgb, c, s, behind, mask, length, tight, ear, power):
    """``behind`` is how far each light trails the muzzle, in edges. The chain ends ``length`` back."""
    at = np.flatnonzero((behind > -0.03) & (behind < length) & mask & ((behind < 0.54) | s["near"]))
    behind, fade = behind[at], s["fade"][at] * power
    body = (behind > 0.07) & (behind < 0.50)
    fur = 0.55 + 0.45 * np.sin(behind * 60 + 9 * ear.rumble)  # hackles, up with the growl
    muzzle = behind <= 0.07
    collar = np.abs(behind - 0.52) < 0.02
    slack = (1 - tight) * 0.045 * np.sin(behind * 11 - 9 * s["clock"])  # loose links shiver
    chain = (behind > 0.55) & (((behind + slack) * 9) % 1.0 < 0.50)
    whip = np.exp(-np.abs(behind - 0.5 - 2.6 * s["crack"]) / 0.10) * (s["crack"] < 1)
    links = c["rust"] * (0.75 + 0.25 * ear.rumble) + (c["tooth"] - c["rust"]) * np.clip(tight + whip, 0, 1)[:, None]
    light = c["blood"] * (body * (0.35 + 0.65 * ear.rumble) * (0.55 + 0.45 * fur))[:, None]
    light += c["tooth"] * (muzzle * (0.8 + 0.4 * ear.thump))[:, None]
    light += c["eye"] * collar[:, None] + links * chain[:, None]
    rgb[at] += light * fade[:, None]


def render(f, rgb):
    s, c = f.state, f.colour
    p = s["score"].follow(f, s["growl"])
    ear = p.ear
    beats = f.dt / p.span
    if f.discontinuity:
        s.update(loose=False, pulled=99.0, bite=9.0, crack=9.0, speed=0.0, dog=0.5)
    alive = min(1.0, 3 * f.energy)
    drums = p.drive > 0.4
    temper = f.knob["temper"]
    s["clock"] += beats
    s["gap"] += beats
    s["bite"] += beats
    s["crack"] += beats
    s["pulled"] += beats
    was, s["loose"] = s["loose"], drums and (p.drops > 0 or p.opened >= 124)
    if s["loose"] and not was or p.drop:
        s["pulled"], s["run"] = 0.0, 1.5
    hit = ear.kick or ear.beat and s["gap"] > 0.9
    if hit:
        s["gap"], s["surge"] = 0.0, 1.0
    if ear.snap and s["bite"] > 1.3 and (drums or p.opened > 0) or f.pad["bite"].pressed:
        s["bite"] = s["crack"] = 0.0
    s["surge"] *= np.exp(-beats / 0.35)
    s["taut"] *= np.exp(-beats / 0.4)

    if s["loose"]:
        s["run"] += beats * (0.32 + 0.85 * s["surge"]) * temper
        back = -1 if p.scene % 4 == 2 else 1  # they turn on their heels for a while
        packs = 3 if p.scene % 4 == 3 else 2
        gap = 4 / packs
        behind = (back * (s["run"] - s["lap"])) % gap
        behind = np.where(behind > gap - 0.03, behind - gap, behind)
        dog_and_chain(rgb, c, s, behind, True, min(gap - 0.28, 1.45), 0.0, ear, alive)
    else:
        # on the chain: a spring, a lunge on each kick and a hard stop at the end of it
        end = 1.0 + 0.44 * min(1.0, p.opened / 24) if drums else 0.72
        if hit and drums:
            s["speed"] += 5.5 * temper
        rest = 0.62 + 0.03 * np.sin(s["clock"] * 0.8) if drums else 0.60 + 0.05 * np.sin(s["clock"] * 0.4)
        step = min(beats, 0.1)
        s["speed"] += (18 * (rest - s["dog"]) - 5 * s["speed"]) * step
        s["dog"] += s["speed"] * step
        if s["dog"] > end:
            s["dog"], s["speed"], s["taut"] = end, -2.2, 1.0
        mask = np.ones(len(s["left"]), bool) if p.opened >= 24 and drums or p.drops else s["left"]
        behind = s["dog"] - s["reach"]
        dog_and_chain(rgb, c, s, behind, mask & (s["reach"] > -0.02), 9.0, s["taut"], ear, alive * (1.0 if drums else 0.65))
        staple = (np.abs(s["reach"]) < 0.05) & mask & s["front"]
        rgb += c["iron"] * (staple * alive * (0.4 + s["taut"]))[:, None]

    # --- the snarl: jagged red on the floor and down the sides, as wide as the bass is deep ------------
    if drums:
        jag = np.abs(s["saw"] % 1.0 - 0.5) * 2 < 0.08 + 0.45 * ear.rumble
        where = (s["low"] | s["depth"]) if s["loose"] else s["low"] & s["front"]
        rgb += c["blood"] * (jag * where * ear.rumble * 0.65 * alive * s["fade"])[:, None]

    # --- the bite: teeth close from both ends of the posts, and open again --------------------------------
    if s["bite"] < 1.0:
        shut = min(1.0, s["bite"] / 0.10) * (1 - max(0.0, s["bite"] - 0.25) / 0.75)
        jaw = s["y"] > 1 - (0.92 if s["loose"] else 0.55) * shut
        teeth = (s["y"] * 5.5) % 1.0 < 0.70
        where = s["post"] & (s["front"] | s["loose"] & (p.drops > 1))
        rgb += c["tooth"] * (jaw * teeth * where * alive * np.exp(-s["bite"] / 0.5) * s["fade"])[:, None]

    # --- the staple comes out: a white tear along the whole floor and up both posts -----------------------
    if s["pulled"] < 2:
        tear = np.abs(s["reach"] + 0.5 - 1.6 * s["pulled"]) < 0.24
        rgb += c["tooth"] * (tear * (1 - s["pulled"] / 2) * alive)[:, None]
        rgb += c["blood"] * (s["front"] * np.exp(-s["pulled"] / 0.35) * 0.9 * alive)[:, None]
    f.light("bite", c["tooth"], 0.25 + 0.75 * ear.crack)
    rgb *= p.light
