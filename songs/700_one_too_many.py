"""A market balance as big as the stage. One heavy beam lies across the cube, seen where it cuts the frame, with
a brass pan hanging off each end down the front posts. Every few beats another iron block clanks onto a pan and
the beam lurches over, overshoots and settles. The riff is the pointer: each note stamps a brass block on the
front rails, left for low and right for high, and shoves the beam that way. The drop is one weight too many:
the beam slams upright, the pans let go and the blocks go down in a heap along the floor. From then on it can't
be balanced. It heaves over a quarter turn at a time while every kick drops another pair of blocks on the heap,
until the heap tips out and starts again. The scenes turn it into a see-saw, then two beams that cross like
shears, and after the second drop there are two from the start."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Exceeder - Original Mix", "artist": "Mason", "bpm": 128.0, "seconds": 405}
SWATCHES = {"brass": "#ffb300", "iron": "#c4102e", "hot": "#fff0c0"}
QUARTER = np.pi / 2


def setup(cube):
    at = Place(cube)
    x, up, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    front = z > 0.75
    floor = (up < 0.12) & (np.abs(x) < 0.8)
    lid = (up > 0.88) & (np.abs(x) < 0.8)
    column = at.post | at.corner
    # Blocks have a gap between them, up the posts and along the floor
    gap = np.where(floor, (np.abs(x) * 4.4) % 1, (up * 8.5) % 1)
    return {"hero": Hero("lead", 280, 1200), "score": Score(), "x": x, "y": (2 * up - 1).astype(np.float32), "up": up,
            "near": np.where(front, 1.0, np.where(z < -0.75, 0.45, 0.6)).astype(np.float32),
            "front": front.astype(np.float32), "column": (column * np.where(z > 0, 1.0, 0.45)).astype(np.float32),
            "right": x > 0, "rails": ((floor | lid) & front).astype(np.float32),
            "pile": np.where(floor, 0.02 + 0.55 * (0.8 - np.abs(x)), up).astype(np.float32),
            "piled": ((floor & (z > -0.75)) | column & (z > 0) | column & (up < 0.3)).astype(np.float32),
            "brick": (gap > 0.20).astype(np.float32), "lid": (lid & front).astype(np.float32),
            "angle": 0.05, "speed": 0.0, "goal": 0.0, "load": [1, 1], "drops": [], "heap": 0.0, "stamps": [],
            "count": 0, "slam": 99.0, "clap": 9.0, "knock": 0.0, "swing": 0.0,
            "low": 0.35, "top": 0.65}


def beam(st, angle, half):
    """Where a beam at this angle cuts the frame, and which end each light is on."""
    a, b = float(np.cos(angle)), float(np.sin(angle))
    off = np.abs(st["y"] * a - st["x"] * b)
    return np.clip((half - off) * 22, 0, 1), st["x"] * a + st["y"] * b > 0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(drops=[], stamps=[], heap=0.0, load=[1, 1], angle=0.05, speed=0.0, goal=0.0, slam=99.0)
    alive = min(1.0, 3 * f.energy)
    busy = s.drive * alive if s.drive > 0.4 else 0.0
    waiting = s.togo < 4 and s.since > 8
    hold = 0.3 + 0.7 * s.togo / 4 if waiting else 1.0
    broken = busy > 0 and (s.drops > 0 or s.storm > 0.5) and not waiting
    scene = s.scene % 4
    x, up, near = st["x"], st["up"], st["near"]
    brass, iron, hot = (np.zeros_like(x) for _ in range(3))
    st["slam"] += beats
    st["clap"] += beats
    st["knock"] *= np.exp(-dt / (0.35 * s.span))

    # --- what pushes the beam ---
    if s.drop:
        st.update(slam=0.0, count=0, goal=QUARTER * (1 if st["angle"] >= 0 else -1), load=[1, 1], heap=0.55)
        st["drops"] = []
        st["knock"] = 1.0
    if ear.beat and busy:
        st["count"] += 1
        n = st["count"]
        if broken:
            if scene == 1:                       # a see-saw, every two beats
                if n % 2 == 0:
                    st["goal"] = 0.72 * (1 if n % 4 else -1)
                    st["knock"] = 0.8
            elif n % (2 if scene == 3 else 4) == 0:      # a quarter turn at a time
                st["goal"] = (np.round(st["goal"] / QUARTER) + (1 if s.scene % 2 == 0 else -1)) * QUARTER
                st["knock"] = 1.0
        elif n % 4 == 0 and not waiting:         # another weight, usually on the heavy side
            side = 1 if n % 32 < 16 else 0
            st["load"][side] = min(5, st["load"][side] + 1)
            if n % 16 == 0:                      # and then it's cleared for the other pan
                st["load"] = [1, 1]
            st["drops"] = st["drops"][-5:] + [[0.0, side]]
            st["goal"] = 0.17 * (st["load"][0] - st["load"][1])
            st["knock"] = 0.7
    if not broken:
        if waiting:
            st["goal"] = 0.0
        elif not busy:
            st["swing"] += beats / 8
            st["goal"] = 0.30 * np.sin(2 * np.pi * st["swing"])
        # Back from a spin the short way round
        turns = np.round(st["angle"] / np.pi) * np.pi
        st["angle"] -= turns
    if h.note:
        # Left and right are the lowest and highest notes of this riff, whatever they are
        st["low"] = min(h.pitch, st["low"] + 0.01)
        st["top"] = max(h.pitch, st["top"] - 0.01, st["low"] + 0.08)
        tone = float(np.clip((h.pitch - st["low"]) / (st["top"] - st["low"]), 0, 1))
        st["stamps"] = st["stamps"][-3:] + [[0.0, tone]]
        if not broken:
            st["speed"] += 1.6 * (0.5 - tone)
    pull, drag = (150.0, 13.0) if broken else (28.0, 3.6)        # it slams, or it sways
    steps = max(1, int(np.ceil(dt / 0.012)))
    for _ in range(steps):
        st["speed"] += (pull * (st["goal"] - st["angle"]) - drag * st["speed"]) * dt / steps
        st["angle"] += st["speed"] * dt / steps
    angle = st["angle"]

    # --- the beam ---
    half = 0.13 + 0.06 * busy + 0.06 * st["knock"] + (0.09 if broken else 0.0)
    power = (0.60 + 0.40 * busy + 0.3 * st["knock"]) * alive * hold
    bar, heavy = beam(st, angle, half)
    bar = bar * near * power
    brass += bar * heavy
    iron += bar * ~heavy
    if broken and (scene == 2 or s.drops >= 2 or scene == 3):    # shears
        bar, heavy = beam(st, -angle + (QUARTER if scene == 3 else 0), half)
        bar = bar * near * power
        iron += bar * heavy
        brass += bar * ~heavy

    # --- the pans, on their chains, while they still hang ---
    if not broken:
        end = float(np.clip(np.tan(np.clip(angle, -0.75, 0.75)), -0.95, 0.95))
        for side, there in ((0, ~st["right"]), (1, st["right"])):
            tip = 0.5 + 0.5 * (end if side else -end)            # where the beam meets this post
            pan = max(0.05, tip - 0.36)
            col = st["column"] * there
            chain = (up > pan) * (up < tip) * 0.16
            plate = np.clip(1.8 - np.abs(up - pan) * 28, 0, 1)
            above = (up - pan - 0.04) / 0.062                    # iron blocks stacked on it
            stack = (above > 0) * (above < st["load"][side]) * (above % 1 < 0.72)
            show = col * (alive * hold * (0.7 + 0.3 * busy))
            brass += show * (plate + chain)
            iron += show * stack

    # --- blocks come down ---
    if broken and ear.kick:
        st["drops"] = st["drops"][-3:] + [[0.0, 2]]
        st["heap"] = st["heap"] + 0.05 if st["heap"] < 0.62 else 0.20
    for one in st["drops"]:
        one[0] += beats
        y = 0.97 - 0.95 * one[0] ** 2 / 0.7
        if one[0] < 0.9:
            block = np.clip(2.4 - np.abs(up - y) * 26, 0, 1) * st["column"]
            if one[1] < 2:
                block = block * (st["right"] == one[1])
            hot += block * (0.35 * busy * hold)
            iron += block * (0.9 * busy * hold)
    st["drops"] = [v for v in st["drops"] if v[0] < 1]

    # --- the heap on the floor ---
    if not broken:
        st["heap"] *= np.exp(-beats / 3)
    if st["heap"] > 0.02:
        tall = st["heap"] + 0.05 * ear.thump * busy
        heap = np.clip((tall - st["pile"]) * 30, 0, 1) * st["piled"] * st["brick"]
        crest = np.clip(1 - np.abs(tall - st["pile"] - 0.05) / 0.06, 0, 1)
        iron += heap * ((0.60 + 0.35 * ear.thump) * alive * hold)
        brass += heap * crest * (0.8 * alive * hold)

    # --- claps clank the two halves of the top rail together ---
    if ear.snap and busy and st["clap"] > 0.7 and not waiting:
        st["clap"] = 0.0
    if st["clap"] < 1.5:
        inner = max(0.0, 0.85 - 3.2 * st["clap"])
        jaw = np.clip((np.abs(x) - inner) * 14, 0, 1) * np.clip((inner + 0.50 - np.abs(x)) * 14, 0, 1)
        iron += jaw * st["lid"] * (np.exp(-st["clap"] / 0.55) * busy)

    # --- one weight too many ---
    if st["slam"] < 8:
        age = st["slam"]
        ring = np.clip(2 - np.abs(np.abs(x) - 1.3 * min(1.0, age / 0.6)) * 9, 0, 1) * (np.exp(-age / 0.5) * near)
        hot += ring * 0.9
        fall = 1.05 - 1.0 * min(1.0, age / 1.1) ** 2             # both stacks slide off the end together
        slide = (up < fall) * (up > fall - 0.55) * st["column"] * st["brick"] * (age < 1.4)
        brass += slide
        spill = st["piled"] * st["brick"] * np.clip((0.62 - st["pile"]) * 30, 0, 1)
        brass += spill * (0.7 * np.exp(-age / 3.5) * min(1.0, age))

    # Everything else makes way for the riff
    layers = np.stack((np.minimum(brass, 1), np.minimum(iron, 1), hot), 1)
    layers *= (1 - 0.30 * h.shine) * s.light
    rgb += layers @ np.stack((c["brass"], c["iron"], c["hot"]))

    # --- the riff: a stamp on the front rails for each note, held as long as it is ---
    for one in st["stamps"]:
        if not (h.on and one is st["stamps"][-1]):
            one[0] += beats
        glow = float(np.exp(-one[0] / 0.35))
        if glow < 0.04:
            continue
        spot = np.clip(3 - np.abs(x - 1.24 * (one[1] - 0.5)) * 15, 0, 1) * st["rails"]
        rgb *= (1 - 0.8 * spot * glow)[:, None]
        rgb += (c["brass"] * 0.4 + c["hot"] * 0.7) * (spot * glow * alive * s.hero_light * max(hold, 0.6))[:, None]
