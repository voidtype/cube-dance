"""A cheap robot learns to dance. Its arm is three edges of the cube with amber servos at the joints:
every growl of the bass clunks one joint into a new pose, in four visible notches, never smoothly.
It boots in the intro from a standby light and a loading bar, drops by falling flat like a door and
bouncing, then works through its routine: arm, cardboard-box shuffle, a jammed test screen of loading
bars with an error corner, and at last the one perfect move, a gliding pink pirouette, the only smooth
thing in the show. In the breakdown it's back on standby, dreaming that move while the bar reloads.
At the second drop it tips again but catches itself halfway, swings up and nails it, with a partner copying its arm across the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned

API = 1
SONG = {"title": "Bot", "artist": "deadmau5", "bpm": 128, "seconds": 393}
SWATCHES = {"tin": "#d8f0e0", "lcd": "#38ff5a", "servo": "#ff8a00", "error": "#ff1208", "grace": "#ff2c9c"}
KNOBS = {"arm": Knob(1.0, 0, 1.4), "grace": Knob(1.0, 0, 1.4)}
PADS = {"fall": Pad("fire", "servo"), "perfect": Pad("hold", "grace")}
BARS = ((0, 1), (6, 7), (2, 3), (4, 5))  # four level edges side by side: the test screen


def setup(cube):
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube),
            "xyz": cube.xyz.astype(np.float32), "base": 0, "axes": [2, 4, 1], "age": [9.0] * 3, "old": [],
            "moves": 0, "yaw": 0.0, "want": 0.0, "load": 0.0, "fill": np.array([3, 6, 2, 5]),
            "spin": 0.0, "fall": 99.0, "side": 1, "err": 0.0, "kick": 0.0, "step": 0, "bars": 0.0}


def corners_of(s):
    at = [s["base"]]
    for a in s["axes"]:
        at.append(at[-1] ^ a)
    return at


def clunk(s, rng):
    """Move one joint. Mostly the wrist, sometimes the elbow, and now and then the whole arm."""
    s["moves"] += 1
    n, at = s["moves"], corners_of(s)
    joint = 0 if n % 8 == 0 else 1 if n % 3 == 0 else 2
    s["old"] = [[at[j], at[j + 1], 0.0] for j in range(joint, 3)]
    for j in range(joint, 3):
        no = {s["axes"][j]} | ({s["axes"][j - 1]} if j else set())
        s["axes"][j] = int(rng.choice([a for a in (4, 2, 1) if a not in no]))
        s["age"][j] = -0.12 * (j - joint)


def limb(f, rgb, a, b, colour, reach=1.0):
    """One stiff piece of arm: six blocks with gaps, drawn out from its joint."""
    idx, along = f.cube.route(a, b)
    lit = (along <= reach) & (along * 6 % 1.0 > 0.14)
    rgb[idx] = np.maximum(rgb[idx], colour * lit[:, None])


def arm(f, rgb, s, power, mirror=0):
    c, at = f.colour, [v ^ mirror for v in corners_of(s)]
    skinny = c["lcd"] if mirror else c["tin"]
    for a, b, age in s["old"]:
        if age < 0.6:
            limb(f, rgb, a ^ mirror, b ^ mirror, c["servo"] * 0.35 * power * (1 - age / 0.6),
                 1 - np.floor(age / 0.6 * 4) / 4)
    for j in range(3):
        notch = np.clip(np.ceil(s["age"][j] / 0.07), 0, 4) / 4
        hot = np.exp(-max(s["age"][j], 0) / 0.5)
        if notch:
            limb(f, rgb, at[j], at[j + 1], skinny * power * (0.65 + 0.6 * hot), notch)
        rgb[f.cube.corner[at[j]]] += c["servo"] * power * (0.10 + 0.8 * hot)
    rgb[f.cube.corner[at[3]]] += skinny * power * (0.15 + 0.8 * s["hero"].level)


def pirouette(s, rgb, colour, power, tilt=0.3):
    """The perfect move: two arms and a trailing skirt, turning without a single jerk."""
    p = turned(s["xyz"], s["spin"], tilt * np.sin(s["spin"] * 0.5), 0.0)
    behind = np.arctan2(p[:, 2], p[:, 0]) % np.pi
    tail = np.clip(1 - behind / 0.95, 0, 1) ** 2
    lead = behind < 0.13
    rgb += colour * (power * 0.75 * tail)[:, None]
    rgb += np.array([1.0, 0.8, 0.9], np.float32) * (power * 0.75 * lead)[:, None]


def loading(f, rgb, a, b, count, colour, dim=0.05, cells=10):
    idx, along = f.cube.route(a, b)
    solid = along * cells % 1.0 > 0.2
    full = np.floor(along * cells) < count
    rgb[idx] += colour * (solid * np.where(full, 1.0, dim))[:, None]


def render(f, rgb):
    h, st, c = f.state["hero"], f.state, f.colour
    s = st["score"].follow(f, h)
    ear, beats, g = s.ear, f.dt / s.span, st["at"]
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(old=[], load=0.0, fall=99.0, err=0.0, kick=0.0)
    st["age"] = [a + beats for a in st["age"]]
    for o in st["old"]:
        o[2] += beats
    st["fall"] += beats
    st["err"] *= np.exp(-beats / 0.8)
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["step"] += 1
    playing = s.drive > 0.4
    if s.drop or f.pad["fall"].pressed:
        st["fall"], st["side"], st["load"] = 0.0, -st["side"], 0.0
    # Its clock: a move for each growl, at most two a beat; the beat keeps it going if the bass drones
    if min(st["age"]) > 0.45 and (h.note or ear.beat and min(st["age"]) > 1.6) and playing and way:
        clunk(st, f.cube.rng)
        st["want"] += way * np.pi / 8 * (1 if st["moves"] % 4 else -2)
        n = st["moves"] % 4
        st["fill"][n] = (st["fill"][n] + int(f.cube.rng.integers(2, 6))) % 9 + 1
        if st["moves"] % 7 == 0:
            st["err"] = 1.0
    # The box overshoots each notch a little, like a cheap motor
    st["yaw"] += (st["want"] + 0.12 * np.sin(min(st["age"][2], 1) * np.pi * 3) * np.exp(-2.5 * max(st["age"][2], 0))
                  - st["yaw"]) * (1 - np.exp(-beats / 0.05))
    st["spin"] += way * beats * np.pi / (4 if playing else 10)

    caught = s.drops >= 2                               # it has learned: no falling flat this time
    face = 2 if caught else 3.5                           # beats until it is back on its feet
    scene = s.scene % 4
    if s.drops >= 2:
        scene = (3, 0, 2, 1)[scene]
    storm = s.storm
    booting = not s.drops and storm < 0.5
    big = alive * (0.55 + 0.45 * storm)

    if not playing:                                     # standby: a breath, a bar, and a dream
        breath = 0.25 + 0.75 * np.sin(s.ear.beats + f.t * 1.1) ** 2
        rgb[f.cube.corner[st["base"]]] += c["error"] * (0.7 * breath * alive)
        st["load"] = min(9.0, st["load"] + (0.5 if h.note else 0) + beats * 0.08)
        loading(f, rgb, 4, 5, int(st["load"]), c["lcd"] * 0.8 * alive)
        if s.calm > 4:
            pirouette(st, rgb, c["grace"], 0.38 * alive * min(1.0, (s.calm - 4) / 8) * f.knob["grace"], 0.6)
    elif st["fall"] < face:
        pass                                            # flat on its face, see below
    elif booting:                                       # power on: the bar fills a cell a beat
        loading(f, rgb, 4, 5, s.opened % 11, c["lcd"] * alive * (0.5 + 0.5 * st["kick"]))
        if s.opened > 8:
            arm(f, rgb, st, 0.7 * alive * f.knob["arm"])
    elif scene == 0 or f.pad["perfect"].held:
        arm(f, rgb, st, big * f.knob["arm"])
        if s.drops >= 2:
            arm(f, rgb, st, 0.8 * big * f.knob["arm"], mirror=7)
    elif scene == 1:                                    # the box shuffle: hips one way, head the other
        bob = 0.16 * (1 if st["step"] % 2 else -1)
        for lift, turn, tone in ((-0.72 + bob, 1, "tin"), (0.78 - bob, -1, "servo")):
            p = turned(st["xyz"], turn * st["yaw"], 0.0, 0.22 * turn * (1 if st["moves"] % 2 else -1), (0, lift, 0))
            shell = skin(box(p, 1.22, 0.34, 1.22), 0.15)
            rgb += c[tone] * (shell * big * (0.4 + 0.75 * h.level))[:, None]
    elif scene == 2:                                    # the self test: four bars that never agree
        for i, (a, b) in enumerate(BARS):
            hot = 1.2 if i == st["moves"] % 4 else 0.6
            if i % 2:
                a, b = b, a
            loading(f, rgb, a, b, st["fill"][i], c["lcd"] * big * hot, 0.03)
        rgb[f.cube.corner[(st["moves"] // 7 * 3) % 8]] += c["error"] * big * (0.2 + 1.1 * st["err"])
        post = g.post & (g.quarter == st["moves"] // 2 % 4)
        rgb += c["tin"] * (post * (np.abs(g.y - (1 - 0.5 * (st["moves"] % 5))) < 0.16) * big)[:, None]
    if storm > 0.3 and playing and scene == 3 and st["fall"] >= face and not booting or f.pad["perfect"].held:
        pirouette(st, rgb, c["grace"], big * (0.7 + 0.45 * h.level) * f.knob["grace"])
        rgb[f.cube.corner[st["base"]]] += c["servo"] * (0.7 * st["kick"] * big)

    # The drop: it tips over like a door on its hinge, hits the floor, bounces twice and lies there twitching
    t = st["fall"]
    if t < face:
        if caught:                                      # halfway down it catches itself and swings back up
            lean = np.pi / 2 * (1 - 0.6 * np.sin(np.pi * t / 2) ** 2)
        elif t < 1:
            lean = np.pi / 2 * (1 - t ** 2.2)
        else:
            lean = 0.55 * abs(np.sin(np.pi * (t - 1))) * np.exp(-(t - 1) * 0.8) if t < 3 else 0.0
        x, y = st["side"] * st["xyz"][:, 0] + 1.3, st["xyz"][:, 1] + 1.3
        d = -x * np.sin(lean) + y * np.cos(lean)
        sheet = inside(np.abs(d) - 0.24, 0.02)
        under = np.clip(1 - np.abs(d) / 0.9, 0, 1) * (d > 0) * (t < 1 or caught) * (0.9 if caught else 0.35)
        hit = np.exp(-max(t - 1, 0) / 0.6) if t >= 1 else 0.6
        rgb += c["tin"] * (sheet * alive * (0.45 + 0.65 * hit))[:, None] + c["grace" if caught else "servo"] * (under * alive)[:, None]
        if t >= 1 and not caught:                       # sparks jump out of the posts where it landed
            ring = np.abs(y - 2.6 * min(1.0, np.floor((t - 1) * 4 + 1) / 8)) < 0.11
            rgb += c["error"] * (ring * g.post * alive * 1.1)[:, None]
    rgb *= max(s.light, 0.6 * s.hero_light if not playing else 0)
    f.light("fall", c["servo"], 0.2 + 0.8 * st["kick"])
    f.light("perfect", c["grace"], 0.3 + 0.7 * (scene == 3))
