"""White light bends at a corner and comes out as six thin colours.

There are exactly six shortest ways along a cube's frame from one corner to the opposite one, and
six colours here, so each colour owns a way. That's the prism.
1. The lead is a flash of white in the prism corner. It parts into darts, one colour in
   the intro and all six from the first drop. They take different edges, red quickest and violet last, and they meet again as white in the far corner, which then
   becomes the prism for the next notes.
2. The intro is one white beam, bending at each corner and leaving one colour behind on each edge.
3. The breakdown is under water: a white sheet of light hits a rocking surface, kinks, and
   fans out below it as six coloured sheets, seen only where the frame cuts them.
4. The drop draws the six ways out of one corner as hard lines, and the beat re-deals which colour
   goes which way. Every second drop has a prism at both ends. Eight bars on, the water fan spins.
"""
import itertools

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Day 6: Bending Light", "artist": "Pola & Bryson/Hugh Hardie", "bpm": 174, "seconds": 229}
SWATCHES = {"beam": "#fff4e6", "red": "#ff1408", "amber": "#ff8a00", "green": "#12f03c",
            "cyan": "#00d2ff", "blue": "#1034ff", "violet": "#a010ff", "water": "#0a5a78"}
KNOBS = {"split": Knob(1.0, 0, 1.5), "water": Knob(1.0, 0, 1.5)}
PADS = {"split": Pad("fire", "beam"), "fan": Pad("hold", "cyan")}
NAMES = ("red", "amber", "green", "cyan", "blue", "violet")
WAYS = ((4, 2, 1), (4, 1, 2), (2, 1, 4), (2, 4, 1), (1, 4, 2), (1, 2, 4))  # first edges are shared in pairs
SLOW = 1 - 0.055 * np.arange(6)  # violet bends most and arrives last


def setup(cube):
    at = Place(cube)
    # Each edge has strips on two faces: one for each of the two colours that may share it
    flat = np.abs(cube.xyz)
    axis = flat.argmin(axis=1)
    u, v = flat[np.arange(cube.n), (axis + 1) % 3], flat[np.arange(cube.n), (axis + 2) % 3]
    side = np.where(np.abs(u - v) < 1e-3, at.run % 2 == 0, u > v)
    ways = []
    for start in range(8):
        for w in WAYS:
            here, idx, far = start, [], []
            for leg, turn in enumerate(w):
                i, along = cube.route(here, here ^ turn)
                idx.append(i), far.append(along + leg)
                here ^= turn
            idx, first = np.unique(np.concatenate(idx), return_index=True)
            ways.append((idx, np.concatenate(far)[first].astype(np.float32)))
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": at, "side": side, "ways": ways,
            "xyz": cube.xyz.astype(np.float32), "splits": [], "prism": 0, "notes": 0, "deal": 0,
            "grow": 0.0, "fan": 0.0, "yaw": 0.6, "rock": 0.0, "walk": [], "head": 0.0, "kick": 0.0, "snap": 0.0,
            "slide": 0.0, "slam": 0.0, "raging": False, "loud": 0.0, "peak": 1e-3}


def way(m, rgb, colours, start, c, deal, amount, thin=False):
    """Put colour c on its way out of a corner. amount(distance in edges) is the brightness."""
    idx, far = m["ways"][start * 6 + (c + deal) % 6]
    b = amount(far)
    if thin:
        b = b * (m["side"][idx] == (c % 2 == 0))
    on = b > 0.004
    rgb[idx[on]] += colours[c] * b[on][:, None]


def fan(m, rgb, colours, beam, water, yaw, level, tilt, strength):
    """A sheet of white that kinks at the water and parts into six."""
    x, y, z = m["xyz"].T
    u = x * np.cos(yaw) + z * np.sin(yaw)
    w = z * np.cos(yaw) - x * np.sin(yaw)
    top = level + tilt * w
    down = top - y
    over, under = np.flatnonzero(down < 0), np.flatnonzero(down >= 0)
    white = np.clip(2.2 - np.abs(u[over] + 0.55 + 0.75 * down[over]) / 0.06, 0, 1)
    rgb[over] += (white * strength)[:, None] * beam
    u, deep = u[under] + 0.55, down[under]
    lit = np.stack([np.clip(2.2 - np.abs(u - deep * (-0.40 + 0.36 * i)) / 0.055, 0, 1) for i in range(6)], 1)
    rgb[under] += (lit * strength) @ np.stack(colours)
    line = np.flatnonzero(np.abs(down) < 0.044)
    rgb[line] += (np.clip(2 - np.abs(down[line]) / 0.022, 0, 1) * strength * 1.2)[:, None] * water


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    colours = [c[n] for n in NAMES]
    if f.discontinuity:
        m["splits"].clear(), m["walk"].clear()
        m["fan"] = m["grow"] = m["slam"] = 0.0
    alive = min(1.0, 4 * f.energy)
    step = 0.0 if f.freeze else beats
    turn = -step if f.reverse else step

    def ease(name, to, over):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / over))

    m["kick"] = 1.0 if ear.beat else m["kick"] * np.exp(-beats / 0.45)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beats / 0.4)
    m["slam"] *= np.exp(-beats / 1.2)
    if s.drop:
        m["prism"] ^= 7
        m["grow"], m["slam"], m["fan"] = 1.5, 1.0, 0.0
        m["splits"].clear(), m["walk"].clear()
    storm, calm = s.storm, 1 - s.drive
    scene = s.scene % 3 if s.drops % 2 else (s.scene + 1) % 3
    if s.drops == 0:
        scene = 0
    # A verse only keeps the lines if it's as loud as the drops, so the bridge falls back to the water
    now = float(np.sqrt(np.square(f.audio.wave).mean())) if f.audio.wave is not None and len(f.audio.wave) else f.energy
    ease("loud", now, 6.0)
    m["peak"] = max(m["peak"] * np.exp(-f.dt / 200), m["loud"], 1e-3)
    if storm < 0.65 and m["loud"] < 0.62 * m["peak"]:
        storm *= 0.5
    raging = m["raging"] = storm > (0.34 if m["raging"] else 0.41)
    # While the beat is there but it isn't a drop, every other eight bars are the walking beam's
    wet = (calm > 0.5 and (s.drops or s.opened > 40)) or raging and scene == 2 or not raging and s.opened > 40 and s.scene % 2 == s.drops % 2
    ease("fan", float(wet or f.pad["fan"].held), 0.8 if raging else 2.0)

    # The light narrows over the last bars of a build, so the drop has somewhere to go
    hush = 0.4 + 0.6 * float(np.clip((s.togo - 20) / 10, 0, 1)) if s.since > 8 else 1.0

    # The water, with the light bent in it
    m["yaw"] += turn * (0.16 if raging else 0.025)
    m["rock"] += turn * 0.16
    if m["fan"] > 0.02:
        level = 0.35 + 0.28 * np.sin(0.4 * m["rock"]) + (0.30 * m["kick"] if raging else 0)
        fan(m, rgb, colours, c["beam"], c["water"], m["yaw"], level, 0.30 * np.sin(m["rock"]),
            m["fan"] * alive * k["water"] * (0.95 if raging else 0.6) * hush)
        if raging and s.drops > 1:  # and a second sheet through the first
            fan(m, rgb, colours, c["beam"], c["water"], m["yaw"] + np.pi / 2, level, 0, m["fan"] * alive * 0.7 * k["water"] * hush)

    # One beam that bends at each corner. Each edge it leaves keeps a single colour.
    walking = not raging and m["fan"] < 0.6
    m["head"] += step * (0.5 if s.drive > 0.5 else 0.3)
    if walking and (not m["walk"] or m["head"] >= 1):
        start = m["walk"][-1][1] if m["walk"] else m["prism"]
        last = start ^ m["walk"][-1][0] if m["walk"] else 0
        turns = [t for t in (4, 2, 1) if t != last]
        m["walk"].append([start, start ^ int(turns[int(f.cube.rng.integers(len(turns)))]), m["deal"] % 6])
        m["walk"], m["head"], m["deal"] = m["walk"][-5:], 0.0, m["deal"] + 1
    if m["walk"]:
        show = alive * (1 - m["fan"]) * (1 - storm)
        for age, (a, b, tone) in enumerate(reversed(m["walk"])):
            idx, along = f.cube.route(a, b)
            behind = m["head"] + age - along
            white = (behind > 0) * (behind < 0.55)
            left = (behind >= 0.55) * np.clip((2.4 - behind) / 1.2, 0, 1) * m["side"][idx]
            rgb[idx] += (c["beam"] * (0.85 * white)[:, None] + colours[tone] * (0.75 * left)[:, None]) * show
        if not raging and storm < 0.02 and not walking:
            m["walk"].clear()

    # The drop: six hard lines out of the prism
    if raging and scene < 2 or m["slam"] > 0.3:
        m["grow"] += step * 1.2
        m["slide"] += step * 0.5
        if ear.beat and s.since > 3 and ear.beats % 2 == 0:
            m["deal"] += 1
        both = scene == 1
        g, slide, reach = m["grow"], m["slide"], 1.0 if storm < 0.65 else 1.5 if both else 3.0  # a verse half opens it
        glow = alive * max(storm, 0.8) * (1 - 0.8 * m["fan"]) * (0.42 + 0.5 * m["kick"]) * hush
        # It lands as white, bright and solid along the first edges, which drains outward into the six
        fresh = float(np.clip((3.0 - s.since) / 1.5, 0, 1)) * (0.45 if both else 0.7)
        white = (0.6 if both else 1.02) * float(np.clip(1.6 - s.since / 2.5, 0, 1)) if s.since < 4 else 0.0
        if s.since < 2.5 and storm > 0.6:
            reach = 1.0 if both else 2.0  # the far corner waits, so the shape is stark for two beats

        for start in ((m["prism"], m["prism"] ^ 7) if both else (m["prism"],)):
            for i in range(6):
                def line(far, i=i):
                    head = g * SLOW[i]
                    tip = np.clip(1.5 - np.abs(far - head) / 0.12, 0, 1)
                    gaps = (far * 2 - slide * (1 + 0.1 * i) + i / 6) % 1.0 < 0.54  # dashes running outward
                    lit = np.maximum(gaps * glow, fresh * alive) * (far > white)
                    return (far < min(head, reach)) * lit + tip * (far < reach) * alive * hush
                way(m, rgb, colours, start, i, m["deal"], line, thin=True)
            if white > 0:
                for i in (0, 2, 4):  # one way for each of the three first edges
                    way(m, rgb, [c["beam"]] * 6, start, i, 0, lambda far: (far < white) * alive)
    if m["slam"] > 0.1:  # the white that everything comes out of
        rgb[f.cube.corner[m["prism"]]] += c["beam"] * (1.2 * m["slam"] * alive)
    # The snare: the far corner, where the colours are one again
    if storm > 0.05 and m["snap"] > 0.05:
        rgb[f.cube.corner[m["prism"] ^ 7]] += c["beam"] * (0.7 * m["snap"] * storm)

    rgb *= (1 - 0.6 * h.shine * (1 - min(1.0, 1.5 * m["slam"]))) * s.light

    # The lead: white in the prism, then darts on their own ways, then white again
    if h.note or f.pad["split"].pressed:
        m["notes"] += 1
        if m["notes"] % 6 == 0:
            m["prism"] ^= 7 if m["notes"] % 12 else 5
        m["splits"] = m["splits"][-3:] + [[m["prism"], 0.0, 0.3 + 0.3 * h.pitch]]
        # The song learns to split: one colour in the intro, more each eight bars, six from the first drop
        many = 6 if raging else 2 if m["fan"] > 0.3 else 4 if s.drops else 1 + min(3, s.opened // 32)
        m["splits"][-1].append([(m["notes"] * 5 + j * 6 // many) % 6 for j in range(many)])
        if s.since < 2 and raging:  # the drop's own lines lead, so notes over it are single darts
            m["splits"][-1][3] = m["splits"][-1][3][:2]
        m["splits"] = m["splits"][-(2 if raging else 1 + (s.drive > 0.5)):]
    pace = 1.3 if s.drive > 0.5 else 0.7
    for one in m["splits"]:
        one[1] += step * pace
        start, gone, long, which = one
        for i in which:
            def dart(far, i=i):
                behind = gone * SLOW[i] - far
                return ((behind > 0) & (behind < long)) * 1.25
            way(m, rgb, colours, start, i, 0, lambda far: dart(far) * alive * s.hero_light * (0.45 + 0.55 * hush) * k["split"])
        spark = np.exp(-gone / 0.35) + np.exp(-abs(gone - 3.15) / 0.12)
        near = m["at"].gaps
        for corner, b in ((start, np.exp(-gone / 0.35)), (start ^ 7, spark - np.exp(-gone / 0.35))):
            if b > 0.02:
                rgb += c["beam"] * ((near[:, corner] < 0.17) * b * alive * s.hero_light * k["split"])[:, None]
    m["splits"] = [one for one in m["splits"] if one[1] < 4.2]
    f.light("split", c["beam"], 0.2 + 0.8 * h.shine)
