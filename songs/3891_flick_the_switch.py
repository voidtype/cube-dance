"""One brass toggle on a black wall, on the front left post, with a cool white finger leaning on it a
little harder each bar. It bends, creaks, nearly goes and springs back. Once there are drums more toggles
join it on the front face, and every hit or word throws the next one over.

At the drop the big one goes. The cube is cut in two by a flat plane, one half full of humming contact
bars and the other dead. Every snare throws the plane over like a lever, so the lit half and the dark half
change places, ice blue one way and sodium amber the other. A kick is a white spark that jumps off the
blade. Each eight bars the switch is mounted another way: upright, lying down, tilted, then a four-way.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Flick the Switch (Waeys Remix)", "artist": "T>I, Inja", "bpm": 175.0, "seconds": 268}
SWATCHES = {"brass": "#ffae3a", "finger": "#dcecff", "ice": "#1fa8ff", "sodium": "#ff6a00", "spark": "#ffffff"}
KNOBS = {"bars": Knob(1.0, 0.4, 1.5)}
PADS = {"flick": Pad("fire", "spark")}
# Toggles on the front face: (from corner, to corner, where along that edge)
BOARD = ((1, 3, .5), (5, 7, .5), (3, 7, .3), (1, 5, .7), (3, 7, .7), (1, 5, .3), (1, 3, .82), (5, 7, .18))


def setup(cube):
    at = Place(cube)
    flat = np.abs(cube.xyz).argmin(axis=1)
    along = cube.xyz[np.arange(cube.n), flat].astype(np.float32)  # metres along its own edge
    side = np.where(at.x + at.y >= 0, 1.0, -1.0).astype(np.float32)
    return {"voice": Hero("voice", 250, 1400), "score": Score(), "at": at, "along": along, "side": side,
            "board": [cube.route(a, b) + (m,) for a, b, m in BOARD],
            "way": -np.ones(len(BOARD)), "pos": -np.ones(len(BOARD)), "hot": np.zeros(len(BOARD)), "next": 0,
            "clock": 0.0, "lever": 0.0, "speed": 0.0, "angle": 0.0, "goal": 0.0, "flips": 0, "gap": 9.0,
            "hum": 0.0, "sparks": [], "snap": 0.0, "mount": 0.0}


def render(f, rgb):
    s, c, g = f.state, f.colour, f.state["at"]
    voice = s["voice"]
    p = s["score"].follow(f, voice)
    ear, dt = p.ear, f.dt
    beats = dt / p.span
    if f.discontinuity:
        s["sparks"].clear()
        s.update(gap=9.0, snap=0.0, speed=0.0, clock=0.0)
    alive = min(1.0, 3 * f.energy)
    s["clock"] += beats
    s["gap"] += beats
    on = p.drops > 0 and (p.drive > 0.4 or p.since < 8)
    s["power"] = s.get("power", 0.0) + ((1.0 if on else 0.0) - s.get("power", 0.0)) * (1 - np.exp(-beats / (0.05 if on else 0.7)))
    power = s["power"]

    # --- the switchboard: before the drop, and whenever the drums are away ------------------
    small = (1 - power) * alive
    if small > 0.02:
        drums = p.drive > 0.4
        count = len(BOARD) if p.drops else int(np.clip(1 + p.opened // 6, 1, len(BOARD)))
        if count > 1 and (ear.kick or ear.snap or voice.note):
            i = s["next"] = (s["next"] + 1) % count
            s["way"][i] *= -1
            s["hot"][i] = 1.0
        s["pos"] += (s["way"] - s["pos"]) * (1 - np.exp(-beats / 0.07))
        s["hot"] *= np.exp(-beats / 0.8)
        # the finger leans for four bars, a step harder each one, then slips off
        turn = s["clock"] % 16
        lean = 0.0 if turn > 15 else (int(turn) // 4 + 1 + 0.6 * (turn % 4) / 4) / 4.6
        push = lean ** 1.4 * (0.92 + 0.08 * np.sin(s["clock"] * 19) * lean)
        for _ in range(2):  # a springy lever: it wobbles when let go
            s["speed"] += (160 * (push - s["lever"]) - 7 * s["speed"]) * min(beats, .1) / 2
            s["lever"] = float(np.clip(s["lever"] + s["speed"] * min(beats, .1) / 2, -0.6, 1.1))
        for i, (idx, u, mid) in enumerate(s["board"][:count]):
            alone = i == 0 and count < 4
            here = mid + 0.13 * (2 * s["lever"] - 1 if alone else s["pos"][i])
            wide = 0.085 + 0.05 * (alone or drums)
            block = np.abs(u - here) < wide
            tone = c["brass"] if alone else c["ice"] if s["way"][i] > 0 else c["sodium"]
            rgb[idx] += tone * (block * (0.5 + 0.7 * max(s["hot"][i], alone * 0.7)) * small)[:, None]
            tip = np.abs(u - here - wide * (1 if alone or s["way"][i] > 0 else -1)) < 0.022
            rgb[idx] += c["spark"] * (tip * small)[:, None]
            if alone and lean > 0:  # the finger, from the floor up to the lever
                rod = (u < here - wide - 0.025) & (u > here - wide - 0.025 - 0.36 * lean)
                rgb[idx] += c["finger"] * (rod * (0.35 + 0.55 * lean) * small)[:, None]
        if drums:  # the wire behind the board buzzes with the bass, along the front only
            wire = (g.z > 0.9) & ((s["along"] * 7 + s["clock"]) % 1.0 < 0.22)
            rgb += c["brass"] * (wire * (0.12 + 0.5 * ear.rumble) * small * p.drive)[:, None]

    # --- the big switch ----------------------------------------------------------------------
    four = p.scene % 4 == 3
    flick = f.pad["flick"].pressed or p.drop
    flick = flick or on and (ear.snap and s["gap"] > 1.4 or ear.beat and s["gap"] > 2.4)
    if flick:
        s["flips"] += 1
        s["gap"], s["snap"] = 0.0, 1.0
        s["goal"] += np.pi / 2 if four else np.pi
    s["snap"] *= np.exp(-beats / 0.35)
    if power > 0.02:
        mount = (0.22, np.pi / 2, -0.8, 0.0)[p.scene % 4]
        s["mount"] += (mount - s["mount"]) * (1 - np.exp(-beats / 0.5))
        s["angle"] += (s["goal"] - s["angle"]) * (1 - np.exp(-beats / 0.10))
        kickback = 0.16 * np.sin(s["gap"] * 11) * np.exp(-s["gap"] / 0.45)  # it bounces on its stop
        a = s["angle"] + s["mount"] + kickback
        lean = 0.18 * g.z
        d = g.x * np.cos(a) + g.y * np.sin(a) + lean
        if four:
            other = g.y * np.cos(a) - g.x * np.sin(a) + lean
            d = np.where(d * other > 0, 1.0, -1.0) * np.minimum(np.abs(d), np.abs(other))
        s["hum"] += beats * (0.35 + 1.1 * ear.rumble)
        duty = np.clip((0.34 + 0.30 * ear.rumble + 0.10 * (p.drops > 1)) * f.knob["bars"], 0, 0.9)
        bars = (s["along"] * s["side"] * (3.2 if p.drops < 2 else 4.6) - s["hum"]) % 1.0 < duty
        tone = c["ice"] if s["flips"] % 2 else c["sodium"]
        rgb += tone * ((d > 0.05) * bars * power * alive * (0.62 + 0.38 * ear.rumble + 0.35 * s["snap"]))[:, None]
        # the blade itself, white while it swings
        blade = np.abs(d) < 0.05 + 0.09 * s["snap"]
        rgb += c["spark"] * (blade * power * alive * (0.45 + 0.8 * s["snap"]))[:, None]
        if ear.kick or p.drop:
            s["sparks"] = s["sparks"][-2:] + [0.0]
        for i, age in enumerate(s["sparks"]):
            age += beats
            s["sparks"][i] = age
            jump = np.abs(d - 0.1 - 1.9 * age) < 0.13
            rgb += c["spark"] * (jump * power * alive * max(0.0, 1 - age / 0.95))[:, None]
        s["sparks"] = [age for age in s["sparks"] if age < 0.95]
        if p.since < 3:  # the drop: the live half burns solid
            rgb += tone * ((d > 0.05) * np.exp(-p.since / 1.1))[:, None]
    f.light("flick", c["ice"] if s["flips"] % 2 else c["sodium"], 0.3 + 0.7 * s["snap"])
    rgb *= p.light
