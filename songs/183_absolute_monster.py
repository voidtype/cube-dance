"""The cube is a cupboard with something shaggy shut inside it.

Intro: a crack of lamplight down the free side of the door, which jolts at each kick. Then two eyes open
on two neighbouring top corners, look about and blink, and claws come tapping round the door. The growling
bass is the monster's voice: each growl pushes a bar of lamplight out along the floor, narrows its pupils
and rakes claw marks across the frame. In a breakdown it sleeps with one eye open, and at each growl its
fleas hop a little further along the frame. Then it stirs, and after the first outing something else is
scratching back from the opposite corner in the next colour to come. Before a drop it squints, shuts its eyes, and it's all black.
First drop: the eyes snap open over a thick wedge of lamplight as the planked door is flung open, and round it comes
violet fur, with a pale ripple running through it at every growl. Every eight bars it does something else:
(the lit doorway stands open behind its back) stomps on the floor, hangs upside down from the ceiling with its eyes at the bottom, or bites.
Second drop: two doors burst from opposite corners and two of them get out, in slime green, blood red where
they meet. Third drop: no door left, just one huge pair of jaws tearing open round a corner, and pink fur.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside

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
    return {"hero": Hero("bass", 50, 400), "score": Score(), "at": at, "fleas": Walkers(cube, 5), "hop_left": 0.0, "ripple": 9.0, "side": sides, "step": step.astype(np.float32),
            "tuft": rnd, "face": 0, "look": np.zeros(2), "goal": np.zeros(2), "lid": 0.0, "blink": 0.0,
            "wait": 6.0, "slashes": [], "door": 9.0, "jolt": 0.0, "bite": 9.0, "foot": 1, "sway": 0.0, "hop": 1.0,
            "clock": 0.0, "scene": 0, "fear": 0.0, "bristle": 0.0, "hand": 1, "tap": 0, "asleep": False, "outings": 0, "last": 999.0, "loose": False}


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

    song = f.track if f.track and f.track.phrase else None
    chorus = not song or song.phrase.kind == "chorus"
    # once out it stays out: the beat in this chorus thins every eight bars, and that's no reason to go home
    storming = sc.drops > 0 and (sc.storm > 0.6 or s["loose"] and chorus and sc.calm < (32 if song else 8))
    s["loose"] = storming
    s["last"] += beats
    if sc.drop:
        s["outings"] += s["last"] > 100  # a loop or a second hit isn't a new outing
        s["last"] = 0.0
    outing = max(0, s["outings"] - 1) % 3  # one behind the door, then two, then the jaws
    second = storming and outing == 1
    hush = sc.togo < 1.3 and not sc._looped  # eyes shut, not a sound, unless the DJ is looping that last beat
    asleep = 6 < sc.calm < 32 and not storming  # eight bars of peace, then it stirs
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
    act = (sc.scene + outing) % 3 if storming else -1
    hang = -1 if act == 1 else 1  # upside down from the ceiling
    fur, tips = (c["moss"], c["slime"]) if second else (c["tips"], c["bone"]) if outing == 2 else (c["fur"], c["tips"])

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
    s["ripple"] = 0.0 if h.note and s["ripple"] > 0.45 else s["ripple"] + beats

    # --- the fur: tufts with dark partings, longer when it growls -------------------
    if storming:
        reach = f.knob["shag"] * (0.12 + 0.55 * growl) * (s["tuft"] - 0.25 + 0.25 * np.sin(s["clock"] * np.pi + 9 * s["tuft"]))
        parting = (s["step"] / 9 % 1.0) < 0.72
        out = np.clip(s["door"] / (1.5 if outing else 0.8), 0, 1)  # it comes out behind the door
        lift = 0.45 * np.sin(np.pi * s["hop"])
        size = ((1.22, 1.2, 1.1)[act] + 0.08 * min(sc.scene // 3, 2)) * out + 0.08 * ear.thump  # it grows

        def beast(cx, cz, r, way):
            q = np.sqrt(np.square((x - cx) / 1.1) + np.square((y * way + 0.8 - lift) / 1.55) + np.square(z - cz))
            return q - r - reach

        a = beast(1.05 * s["sway"], 0.6, size, hang)
        bodies = [a]
        if second:
            bodies.append(beast(-1.05 * s["sway"], -0.6, size, 1))
        for d in bodies:
            on = inside(d, 0.03) * parting
            tip = np.clip(1 + d / 0.35, 0, 1) ** 2
            rgb += (on * (0.5 + 0.5 * growl) * (1 - tip))[:, None] * fur
            rgb += (on * tip * (0.65 + 0.35 * growl))[:, None] * tips
            if s["ripple"] < 1.2:  # each growl runs out through the fur
                ring = on * inside(np.abs(d + 1.0 - 1.1 * s["ripple"]) - 0.10, 0.02)
                rgb *= (1 - ring)[:, None]
                rgb += (ring * (1 - 0.4 * s["ripple"]))[:, None] * (c["eye"] if outing == 2 else c["bone"])
        if second:
            both = inside(np.maximum(bodies[0], bodies[1]) - 0.3, 0.03)
            rgb *= (1 - both)[:, None]
            rgb += (both * (0.5 + 0.5 * growl))[:, None] * c["claw"]

    # --- the doorway it left open behind its back: one lit post and its sill, changing sides each bar ---
    if storming and outing == 0 and s["door"] > 2.5:
        way = 1 if s["tap"] // 4 % 2 else -1
        frame = (z < -1.0) & ((way * x > 1.0) | (y * hang < -1.0) & (way * x > -0.2))
        rgb *= (1 - frame)[:, None]
        rgb += (frame * (0.6 + 0.4 * s["jolt"]))[:, None] * c["lamp"]

    # --- the bite: jagged jaws that meet on the snare --------------------------------
    if act == 2:
        if ear.snap and s["bite"] > 0.7:
            s["bite"] = 0.0
        b = s["bite"]
        gape = 1.05 * (np.clip(b / 0.9, 0, 1) ** 0.7) + 0.05
        zig = 0.3 * np.abs((at.around * 12 % 1.0) * 2 - 1)
        jaw = np.abs(y) + zig - gape
        teeth = inside(np.abs(jaw - 0.15) - 0.17, 0.02)
        front = z > -0.4
        rgb *= (1 - teeth * front)[:, None]
        rgb += (teeth * front * (0.55 + 0.45 * np.exp(-b / 0.4)))[:, None] * c["bone"]

    # --- the door ------------------------------------------------------------------
    if s["door"] < 3:
        age = s["door"]
        rgb *= np.clip(age - 1 if outing else (age - 0.3) / 0.5, 0, 1)  # nothing but the door to begin with
        swing = np.clip(age / 2.0, 0, 1)
        power = np.clip(3 - age, 0, 1)
        if outing == 2:  # the jaws tear open round one corner
            zig = 0.42 * np.abs((at.around * 10 % 1.0) * 2 - 1)
            wide = 0.38 + 0.9 * swing ** 1.3
            maw = (np.abs(y) + zig > wide) & (x + z > -0.8 + 1.4 * swing)
            rgb *= (1 - maw * power)[:, None]
            rgb += (maw * power)[:, None] * np.where((np.abs(y) > wide + 0.12)[:, None], c["tips"], c["bone"])
        else:
            edge = (0.80 + 0.95 * swing) if second else 0.45 + 1.6 * swing
            # the first time the near post is lit from the hit, and then it swings away
            back = -0.4 + 1.95 * (swing if second else np.clip((age - 0.5) / 2.0, 0, 1)) ** 0.7
            met = np.zeros(at.n, bool)
            for way in ((1, -1) if second else (1,)):  # wedges about a hinge, one or two opposite corners
                far, deep = way * x + H + 0.05, H - way * z
                turn = np.arctan2(deep, far)
                plank = np.hypot(deep, far) / 0.43 % 1.0 < 0.8
                leaf = (turn < edge) & (turn > back) & plank
                if not second:
                    leaf &= np.hypot(deep, far) > 0.75  # its hinge stays dark, so the wedge has a clear shape
                hot = leaf & (turn > edge - 0.16)
                rgb *= (1 - leaf * power)[:, None]
                rgb += (leaf * power)[:, None] * np.where(hot[:, None], c["bone"], c["slime"] if way < 0 else c["lamp"])
                if way < 0:
                    both = leaf & met
                    rgb[both] = c["claw"] * power
                met = leaf
    if not storming:
        free = (x > 1.02) & (z > 1.02)
        ajar = 0.03 + 0.20 * s["jolt"] * sc.drive
        crack = free & (np.abs(x - 1.2) < ajar) & (np.abs(y) < 1.0)
        rgb += (crack * alive * (0.35 + 0.65 * s["jolt"]) * (0.35 if asleep else 1.0))[:, None] * c["lamp"]
        # who is in there? After each outing there's another one, scratching at the opposite corner
        guests = ((1, c["lamp"], c["claw"]),)
        if s["outings"]:
            other = c["slime"] if outing == 0 else c["tips"]
            guests += ((-1, other, other),)
        if not asleep and sc.opened >= 8:  # the growl pushes the lamplight out along the floor
            for way, glare, _ in guests:
                spill = (y < -1.0) & (way * z > 1.0) & (way * x > 1.15 - 2.1 * growl) & (growl > 0.12)
                rgb += (spill * alive * 0.8)[:, None] * glare
        if h.note:
            s["hop_left"] = 0.22
        hop = min(s["hop_left"], beats * 0.6)
        s["hop_left"] -= hop
        s["fleas"].move(hop)
        if asleep:  # its flank swells and sinks in the dark, away from the open eye
            breath = 0.5 - 0.5 * np.cos(s["clock"] * np.pi / 4)
            flank = (x < -1.0) & (z < -1.0) & (np.abs(y + 0.2) < 0.25 + 0.7 * breath)
            rgb += (flank * alive * 0.8)[:, None] * c["fur"]
        if asleep:  # they jump, stop, and jump again
            flea = (s["fleas"].light(0.24) > 0.35).max(axis=1)
            rgb += (flea * alive * (0.6 + 0.4 * (hop > 0)))[:, None] * c["tips"]
        if sc.opened >= 16 and not asleep:  # four claws round the door, tapping one by one
            for way, _, paint in guests:
                k = np.flatnonzero((way * z > 0.9) & (way * x > 0.2))
                px, py = way * x[k], y[k]
                for i in range(4):
                    down = s["jolt"] if s["tap"] % 4 == (i if way > 0 else 3 - i) else 0.0
                    here = -0.75 + 0.42 * i + 0.12 * (px - H)
                    nail = inside(np.maximum(np.abs(py - here) - 0.055, H - 0.55 - 0.5 * down - px), 0.02)
                    rgb[k] += (nail * alive * (0.4 + 0.6 * down))[:, None] * paint
    rgb *= sc.light * (not hush)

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
        power = cut * np.exp(-age / 1.1) * f.knob["claws"] * sc.hero_light * (not hush) * alive * (1.0 if storming else 0.6)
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
        want = 0.0 if hush else 0.3  # it squints, and then it's gone
    if s["door"] < (1.0 if outing == 2 else 0.1):
        want = 0.0
    elif s["door"] < 1.0 and not f.pad["blink"].held:
        want = 1.0  # wide open with the door
    s["lid"] += (want - s["lid"]) * ease(0.6 if asleep and not hush else 0.12)
    glow = sc.hero_light * alive * (0.55 + 0.45 * growl if not asleep else 0.6 + 0.15 * np.sin(s["clock"] * np.pi / 8))
    big = 0.62 + 0.10 * growl
    for sign in (-1, 1):
        if s["lid"] < 0.04 or asleep and sign < 0:  # shut, or asleep with one eye open
            continue
        ex, ey = (x - sign * 1.12), y * hang - 1.08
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
    if f.pad["blink"].held:  # screwed shut: one hard line from eye to eye, front and back
        seam = (y * hang > 1.0) & (np.abs(z) > 1.0) & (np.abs(x) < 1.25)
        rgb *= (1 - seam)[:, None]
        rgb += seam[:, None] * c["eye"]
    np.clip(rgb, 0, 1, out=rgb)
