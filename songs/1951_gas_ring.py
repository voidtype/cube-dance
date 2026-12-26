"""A gas ring that won't catch. White sparks tick round the bottom square in the dark, each with a
puff of blue that dies, while unlit gas shimmers higher and higher above them. The drop is the whoomp:
fire runs both ways round from the front and a crown of blue flame leaps up the posts, tips gold. One
patient knob, a pointer going round the front face, turns it up and down. Kicks punch the flames up,
claps knock gold off the tips, and the voice is a tall gold flame that moves along the front. Later
drops light the grill above as well, burning orange downwards to meet it."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Must Be The Feeling", "artist": "NERO", "bpm": 128, "seconds": 243}
SWATCHES = {"blue": "#0a3cff", "core": "#35c8ff", "gold": "#ffb020", "spark": "#f4f6ff", "grill": "#ff5206",
            "gas": "#3c8f86"}
NAMES = ("blue", "core", "gold", "spark", "grill", "gas")
BLUE, CORE, GOLD, SPARK, GRILL, GAS = range(6)
HOPS = (0.0, 0.95, 4.0, -0.95, 0.45, 2.0, -0.45, 6.0)  # where the spark jumps, mostly along the front


def frac(v):
    return v - np.floor(v)


def setup(cube):
    at = Place(cube)
    x, y, z, up = (v.astype(np.float32) for v in (at.x, at.y, at.z, at.up))
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-3)
    a, b = x / m, z / m
    # Round the ring: the front from left to right is -1 to 1, then right, back and left
    ring = np.where(np.abs(a) > np.abs(b), np.where(a > 0, 2 - b, 6 + b), np.where(b > 0, a, 4 - a)).astype(np.float32)
    face = z > 0.75
    # The dial on the front: 0 at the bottom left corner, clockwise over the top, 1 at the bottom right
    dial = (frac((225 - np.degrees(np.arctan2(y, x))) / 360) * 360 / 270).astype(np.float32)
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "x": x, "up": up, "ring": ring, "face": face,
            "from_front": np.minimum(np.abs(ring), 8 - np.abs(ring)), "dial": np.where(face, dial, 9.0),
            "tongue": np.floor(ring * 3).astype(int) % 24, "part": np.abs(frac(ring * 3) - 0.5) * 2,
            "post": at.post | at.corner, "near": (0.75 + 0.25 * z).astype(np.float32), "wave": 2.5 * x + 3.5 * z,
            "seed": cube.rng.random(24), "ink": np.zeros((len(NAMES), cube.n), np.float32),
            "burn": 0.0, "gas": 0.15, "punch": 0.0, "time": 0.0, "go": 99.0, "lands": 0, "was": "", "quiet": 0.0,
            "spark": 9.0, "hop": 0, "puffs": [], "notes": [], "voice": 0.0, "leak": 0.0, "top": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, up, ring = s.ear, st["up"], st["ring"]
    beats = f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    drive, storm = float(s.drive), float(s.storm)
    ink = st["ink"]
    ink.fill(0)
    if f.discontinuity:
        st["puffs"].clear(), st["notes"].clear()
        st.update(go=99.0, burn=0.0, quiet=0.0)

    def ease(name, to, rise, fall=None):
        st[name] += float(to - st[name]) * (1 - math.exp(-beats / (rise if to > st[name] else fall or rise)))

    # Where the next chorus is, and the moment the gas catches
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else ""
    togo = float(s.togo)
    if song and kind != "chorus" and song.next_phrase and song.next_phrase.kind == "chorus":
        togo = min(togo, float(song.next_phrase_in or 0.0) / s.span)
    out = togo < 8  # someone has turned it off, and is trying to light it again
    st["go"] = min(99.0, st["go"] + beats)
    back = st["quiet"] > 8 and drive > 0.75 and ear.beat and not out
    first = kind == "chorus" and st["was"] not in ("chorus", "") and f.energy > 0.15
    st["was"] = kind
    if (s.drop or first or back) and st["go"] > 8:
        st["go"], st["burn"], st["punch"] = 0.0, 1.0, 1.0
        st["lands"] += 1
        st["puffs"].clear()
    go = st["go"]
    st["quiet"] = st["quiet"] + beats if drive < 0.4 else 0.0 if drive > 0.75 else st["quiet"]
    ease("burn", float(drive > 0.35 and not out or go < 6), 0.4, 0.5)
    big = storm > 0.4 or go < 6

    # The knob: a new setting every eight beats in a verse, every sixteen in a chorus
    if big:
        want = (1.0, 0.62, 0.85, 0.50)[int(go) // 16 % 4 if go < 99 else ear.beats // 16 % 4]
    else:
        want = (0.22, 0.38, 0.28, 0.48)[ear.beats // 8 % 4]
    ease("gas", want if not out else 0.04, 0.5 if go < 4 else 2.0)
    gas = st["gas"]
    if ear.beat:
        st["punch"] = 1.0
    st["punch"] *= math.exp(-beats / 0.38)
    st["time"] += beats

    # --- the flames: one tongue for every third of a side, each with its own flicker
    burn = st["burn"]
    if burn > 0.03:
        leap = 1.1 * math.exp(-go / 3.0) if go < 12 else 0.0
        tall = burn * (0.10 + 0.54 * gas * (0.5 + 0.5 * drive) + 0.20 * st["punch"] * drive * (0.6 + 0.4 * big) + leap)
        dance = 0.80 + 0.20 * np.sin(2 * np.pi * (st["time"] * (0.5 + 0.5 * st["seed"]) + st["seed"] * 7))
        shape = 1 - 0.55 * st["part"]
        height = (tall * dance).astype(np.float32)[st["tongue"]] * shape
        caught = st["from_front"] < go * 8
        wide = 0.24 + 0.26 * gas + 0.14 * st["punch"] * drive  # on the bottom rails you see how fat each one is
        there = (up < height) & caught & (st["post"] | (st["part"] < wide))
        level = up / np.maximum(height, 0.02)
        glow = there * st["near"] * alive * burn
        tip = level > 0.74
        ink[BLUE] += glow * ~tip * (0.95 + 0.30 * st["punch"] * drive)
        ink[CORE] += glow * (level < 0.30) * (0.08 + 0.34 * st["punch"] * drive)
        ink[GOLD] += glow * tip * 1.0
        # The grill overhead
        ease("top", float(big and st["lands"] > 1 and (st["lands"] + s.scene) % 2 == 0), 0.5, 1.0)
        if st["top"] > 0.03:
            drop = 0.60 * height * st["top"]
            hang = (1 - up < drop) & caught & (st["post"] | (st["part"] < 0.7 * wide)) & ~there
            ink[GRILL] += hang * st["near"] * (0.75 + 0.35 * st["punch"]) * alive
        # The front of the fire as it runs round
        if go < 0.7:
            ink[SPARK] += (np.abs(st["from_front"] - go * 8) < 0.35) * (up < 0.5) * 1.0

    # Claps knock the tips off: gold rings float up the posts and break on the top square
    if ear.snap and drive > 0.4 and burn > 0.5 and not out:
        st["puffs"] = st["puffs"][-2:] + [0.0]
    st["puffs"] = [p + beats for p in st["puffs"] if p < 1.6]
    for p in st["puffs"]:
        high = min(1.0, 0.35 + 0.35 * gas + 0.75 * p)
        fade = 1 - p / 1.65
        ink[GOLD] += ((np.abs(up - high) < 0.045) & st["post"]) * fade * 0.95 * st["near"] * alive

    # --- it won't catch: sparks, a puff of blue that dies, and what's building up above them
    ease("leak", (1 - burn) * (0.35 + 0.65 * float(np.clip(1 - togo / 16, 0, 1))), 3.0, 0.3)
    st["spark"] += beats
    if (ear.beat or ear.snap or ear.kick) and burn < 0.5 and st["spark"] > 0.2:
        st["spark"] = 0.0
        st["hop"] += 1
    if burn < 0.6 and st["spark"] < 2:
        gap = np.abs(ring - HOPS[st["hop"] % 8])
        gap = np.minimum(gap, 8 - gap)
        age = st["spark"]
        ink[SPARK] += ((gap < 0.20) & (up < 0.16)) * math.exp(-age / 0.16) * 1.3 * alive
        ink[BLUE] += ((gap < 0.25 + 0.5 * age) & (up < 0.10 + 0.30 * age)) * math.exp(-age / 0.45) * 0.8 * alive
    if st["leak"] > 0.03:
        t = st["time"]
        ripple = np.sin(16 * up - 2.2 * t + 1.6 * np.sin(st["wave"] + 0.7 * t))
        reach = 0.25 + 0.80 * st["leak"]
        ink[GAS] += ((ripple > 0.45) & (up > 0.08) & (up < reach)) * st["near"] * (0.20 + 0.35 * st["leak"]) * alive
    ink *= float(s.light)

    # --- the knob, drawn over the front: a pointer, and marks for how far it's been turned
    dial, bright = st["dial"], (0.55 + 0.45 * st["punch"] * drive) * alive * float(s.light)
    pointer = np.abs(dial - gas) < 0.035
    marks = (dial < gas - 0.05) & (frac(dial * 12) < 0.22) & (burn < 0.5)
    ink[:, pointer | marks] *= 0.15
    ink[SPARK] += pointer * bright
    ink[GOLD] += marks * 0.5 * bright

    # --- the voice: a tall gold flame that steps along the front as the tune does
    ease("voice", h.level * h.on, 0.06, 0.4)
    if h.note:
        st["notes"] = st["notes"][-2:] + [[0.0, float(np.clip(2.2 * h.pitch - 1.1, -0.95, 0.95))]]
    for one in st["notes"]:
        newest = one is st["notes"][-1]
        one[0] += 0.0 if newest and h.on else beats
        shine = math.exp(-one[0] / 0.4) * (max(0.35, st["voice"]) if newest else 0.6) * alive * float(s.hero_light)
        if shine > 0.03:
            here = st["face"] & (np.abs(st["x"] - one[1]) < 0.17)
            ink[:, here] *= 1 - 0.85 * min(1.0, shine)
            ink[GOLD] += here * shine * 1.15
            ink[SPARK] += here * shine * 0.25
    rgb += ink.T @ np.stack([c[k] for k in NAMES])
