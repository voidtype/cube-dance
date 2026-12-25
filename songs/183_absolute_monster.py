"""The cube is a cupboard with something shaggy shut inside it.

Intro: a crack of lamplight down the free side of the door, which jolts at each kick. Then two eyes open
on two neighbouring top corners, look about and blink, and claws come tapping round the door. The growling
bass is the monster's voice: each growl bristles its fur, narrows its pupils and rakes three claw marks
across the frame. In a breakdown it's just the eyes, half asleep, turning up on another side of the cupboard.
At the drop the door is flung right round the cube on its hinge, and the hairy thing comes out behind it,
stomping from foot to foot in violet fur. Every eight bars it does something else: stomp, slash, bite.
The second drop lets out two of them, in slime green, dancing across each other, blood red where they meet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Absolute Monster", "artist": "Rene LaVice", "bpm": 173, "seconds": 252}
SWATCHES = {"fur": "#7a14ff", "tips": "#ff2fb0", "slime": "#35ff1e", "moss": "#12a818", "eye": "#ffc400",
            "claw": "#ff2408", "bone": "#fff0d8", "lamp": "#ff8a24"}
KNOBS = {"shag": Knob(1.0, 0.2, 1.8), "claws": Knob(1.0, 0, 1.5)}
PADS = {"slash": Pad("fire", "claw"), "blink": Pad("hold", "eye"), "door": Pad("fire", "lamp")}
H = 1.3


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    sides = []  # the lights as the monster sees them when it looks out of each side of the cupboard
    for q in range(4):
        sides.append(np.stack((x, y, z), 1).astype(np.float32))
        x, z = z, -x
    step = np.zeros(cube.n)
    for part in cube.runs:
        step[part] = np.arange(part.stop - part.start)
    tuft = (step // 9).astype(int) + at.run * 40
    rnd = cube.rng.random(tuft.max() + 1)[tuft].astype(np.float32)
    return {"hero": Hero("bass", 50, 400), "score": Score(), "at": at, "side": sides, "step": step.astype(np.float32),
            "tuft": rnd, "face": 0, "look": np.zeros(2), "goal": np.zeros(2), "lid": 0.0, "blink": 0.0,
            "wait": 6.0, "slashes": [], "door": 9.0, "jolt": 0.0, "bite": 9.0, "foot": 1, "sway": 0.0, "hop": 1.0,
            "clock": 0.0, "scene": 0, "fear": 0.0, "bristle": 0.0, "hand": 1, "tap": 0, "asleep": False, "outings": 0, "last": 999.0}


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, at = sc.ear, s["at"]
    beats = 0.0 if f.freeze else f.dt / sc.span
    alive, rng = min(1.0, 3 * f.energy), f.cube.rng
    if f.discontinuity:
        s["slashes"].clear()
        s.update(door=9.0, bite=9.0, scene=sc.scene, outings=0, last=999.0)
    s["clock"] += beats * (-1 if f.reverse else 1)
    ease = lambda n: 1 - np.exp(-beats / n)

    storming = sc.storm > 0.6 and sc.drops > 0
    s["last"] += beats
    if sc.drop:
        s["outings"] += s["last"] > 100  # a loop or a second hit isn't a new outing
        s["last"] = 0.0
    second = storming and s["outings"] % 2 == 0
    asleep = sc.calm > 6 and not storming
    if sc.drop or f.pad["door"].pressed:
        s["door"] = 0.0
        s["slashes"].clear()
    if sc.scene != s["scene"] or asleep and not s["asleep"]:  # it turns up on another side
        s["face"] = (s["face"] + 1) % 4
        s["lid"] = 0.0
    if sc.drop:
        s["face"] = 0  # out of the front, where the door was
    s["scene"], s["asleep"] = sc.scene, asleep
    p = s["side"][s["face"]]
    x, y, z = p.T
    act = ((sc.scene + sc.drops - 1) % 3) if storming else -1
    fur, tips = (c["moss"], c["slime"]) if second else (c["fur"], c["tips"])

    # --- the voice ----------------------------------------------------------------
    s["bristle"] += (h.level - s["bristle"]) * ease(0.08 if h.level > s["bristle"] else 0.5)
    growl = s["bristle"]
    if ear.beat:
        s["foot"] *= -1
        s["hop"] = 0.0
        s["jolt"] = 1.0
        s["tap"] += 1
    s["hop"] = min(1.0, s["hop"] + beats)
    s["jolt"] *= np.exp(-beats / 0.25)
    s["sway"] += (s["foot"] - s["sway"]) * ease(0.18)
    s["door"] += beats
    s["bite"] += beats

    # --- the fur: tufts with dark partings, longer when it growls -------------------
    if storming:
        reach = f.knob["shag"] * (0.12 + 0.55 * growl) * (s["tuft"] - 0.25 + 0.25 * np.sin(s["clock"] * np.pi + 9 * s["tuft"]))
        parting = (s["step"] / 9 % 1.0) < 0.72
        out = np.clip(s["door"] / 1.5, 0, 1)  # it comes out behind the door
        lift = 0.45 * np.sin(np.pi * s["hop"])
        size = (1.22 if act == 0 else 0.98) * out + 0.08 * ear.thump

        def beast(cx, cz, r):
            q = np.sqrt(np.square((x - cx) / 1.1) + np.square((y + 0.8 - lift) / 1.55) + np.square(z - cz))
            return q - r - reach

        a = beast(1.05 * s["sway"], 0.6, size)
        bodies = [a]
        if second:
            bodies.append(beast(-1.05 * s["sway"], -0.6, size))
        for d in bodies:
            on = inside(d, 0.03) * parting
            tip = np.clip(1 + d / 0.35, 0, 1) ** 2
            rgb += (on * (0.5 + 0.5 * growl) * (1 - tip))[:, None] * fur
            rgb += (on * tip * (0.65 + 0.35 * growl))[:, None] * tips
        if second:
            both = inside(np.maximum(bodies[0], bodies[1]) - 0.3, 0.03)
            rgb *= (1 - both)[:, None]
            rgb += (both * (0.5 + 0.5 * growl))[:, None] * c["claw"]

    # --- the bite: jagged jaws that meet on the snare --------------------------------
    if act == 2:
        if ear.snap and s["bite"] > 0.7:
            s["bite"] = 0.0
        b = s["bite"]
        gape = 1.05 * (np.clip(b / 0.9, 0, 1) ** 0.7) + 0.05
        zig = 0.3 * np.abs((at.around * 12 % 1.0) * 2 - 1)
        jaw = np.abs(y) + zig - gape
        teeth = inside(np.abs(jaw - 0.12) - 0.13, 0.02)
        front = z > -0.4
        rgb *= (1 - teeth * front)[:, None]
        rgb += (teeth * front * (0.55 + 0.45 * np.exp(-b / 0.4)))[:, None] * c["bone"]

    # --- the door ------------------------------------------------------------------
    if s["door"] < 3:
        turn = np.arctan2(H - z, x + H + 0.05)  # about the hinge, 0 along the front
        turn = np.where(turn < -0.4, turn + 2 * np.pi, turn)
        edge = -0.3 + 2.3 * np.clip(s["door"] / 2.0, 0, 1) ** 0.8
        slat = (turn < edge) & (turn > edge - 0.38)
        fade = np.clip(3 - s["door"], 0, 1)
        rgb *= (1 - (turn > edge) * fade)[:, None]  # still shut in the dark ahead of it
        rgb += (slat * fade)[:, None] * c["lamp"]
    if not storming:
        free = (x > 1.02) & (z > 1.02)
        ajar = 0.03 + 0.20 * s["jolt"] * sc.drive
        crack = free & (np.abs(x - 1.2) < ajar) & (np.abs(y) < 1.0)
        rgb += (crack * alive * (0.35 + 0.65 * s["jolt"]) * (0.35 if asleep else 1.0))[:, None] * c["lamp"]
        if sc.opened >= 16 and not asleep:  # four claws round the door, tapping one by one
            for i in range(4):
                here = -0.75 + 0.42 * i
                down = s["jolt"] if s["tap"] % 4 == i else 0.0
                nail = inside(np.maximum(np.abs(y - here - 0.12 * (x - H)) - 0.055, H - 0.55 - 0.5 * down - x), 0.02) * (z > 0.9)
                rgb += (nail * alive * (0.4 + 0.6 * down))[:, None] * c["claw"]
    rgb *= sc.light

    # --- three claws at a time, one rake for each growl ------------------------------
    gap = 1.9 if act == 1 else 3.8
    ready = not s["slashes"] or s["slashes"][-1][0] > (0.9 if act == 1 else gap)
    if (h.note and ready and not asleep and (sc.opened >= 16 or storming) and act != 2) or f.pad["slash"].pressed:
        s["hand"] *= -1
        s["slashes"].append([0.0, s["hand"], rng.uniform(-0.35, 0.35), int(rng.integers(0, 4))])
    for mark in s["slashes"]:
        mark[0] += beats
    s["slashes"] = [m for m in s["slashes"] if m[0] < 3][-3:]
    for age, hand, off, side in s["slashes"]:
        q = s["side"][side]
        lean = q[:, 0] * hand * 0.8 + q[:, 1] * 0.6 + off
        along = 1.5 - 3.4 * np.clip(age / 0.45, 0, 1)  # the paw comes down
        cut = np.zeros(at.n)
        for j in (-0.42, 0.0, 0.42):
            cut = np.maximum(cut, inside(np.abs(lean - j) - 0.075, 0.015))
        cut = cut * (q[:, 1] - 0.4 * q[:, 0] * hand > along) * (q[:, 2] > -0.2)
        hot = np.exp(-age / 0.35)
        power = cut * np.exp(-age / 1.1) * f.knob["claws"] * sc.hero_light * alive * (1.0 if storming else 0.6)
        rgb *= (1 - np.clip(power, 0, 1))[:, None]
        rgb += power[:, None] * (c["claw"] * (1 - hot) + c["bone"] * hot)

    # --- the eyes, always on top -----------------------------------------------------
    s["wait"] -= beats
    if s["wait"] < 0:
        s["wait"] = rng.choice([2.0, 4.0, 4.0, 8.0])
        s["goal"] = rng.uniform(-1, 1, 2)
        if rng.random() < 0.6:
            s["blink"] = 1.0
    s["blink"] = max(0.0, s["blink"] - beats / 0.6)
    s["look"] += ((np.array([s["sway"], 0.2]) if storming else s["goal"]) - s["look"]) * ease(0.3)
    want = 0.0 if s["blink"] > 0.3 or f.pad["blink"].held else 0.38 if asleep else 1.0 if storming else 0.7
    if sc.opened < 8 and not sc.drops and not asleep:
        want *= 0.45  # only slits to begin with
    if sc.togo < 8:
        want = 1.0
    s["lid"] += (want - s["lid"]) * ease(0.15 if not asleep else 0.6)
    glow = sc.hero_light * alive * (0.55 + 0.45 * growl if not asleep else 0.6 + 0.15 * np.sin(s["clock"] * np.pi / 8))
    big = 0.62 + 0.10 * growl
    for sign in (-1, 1):
        ex, ey = (x - sign * 1.12), y - 1.08
        ez = z - 1.08
        r = np.sqrt(ex**2 + ey**2 + ez**2)
        slant = ey + 0.35 * sign * -ex * (0 if asleep else 1)
        ball = inside(r - big, 0.02) * (np.abs(slant) < big * s["lid"] + 0.01)
        px, py = 0.2 * s["look"][0], 0.14 * s["look"][1]
        slit = (np.abs(ex - px) < 0.15 - 0.08 * growl) & (np.abs(ey - py) < 0.34)
        shut = inside(r - big - 0.1, 0.02)  # a dark socket, so they stand out from the fur
        rgb *= (1 - shut)[:, None]
        rgb += (ball * ~slit * glow)[:, None] * c["eye"]
        rgb += (ball * slit * glow)[:, None] * c["claw"] * 0.8
    np.clip(rgb, 0, 1, out=rgb)
