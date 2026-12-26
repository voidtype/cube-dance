"""Counting backwards from ten under a theatre lamp.

Ten thin mint lines lie on the frame, numbered from the feet up: four on the floor, four posts, two
overhead. The last two edges are the lamp. Every bar one line fizzles inwards and goes numb, while each
word sends a white pulse blip down the line that goes next. At nought only the lamp is left, and the
count starts again. The drop is waking mid-operation: all ten are back at once, seen double, mint with a
violet twin, slid off their own edges and bent round the wrong corners, and they lurch on the backbeat.
A single deep boom is the needle going in: the count races, and two bars later one line and a dim lamp are
all that's left until the weight lands. If it doesn't land the patient only gasps, and goes under again.
Then they drift like a conveyor. The second waking is worse: the ten lines leave the body altogether
and cut the cube as ten tilted sheets, rolling, while their twins roll the other way.
Under the lamp the bass is the patient stirring: while it's there every line stretches past its edge, even the
numb ones glow and their violet doubles start to show. When it goes, the lines draw in again, and once the needle is in they dim.
The numb ones never quite go out before that: they glow a cold blue that lifts with each kick.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Anaesthetist", "artist": "Pola & Bryson, Strategy", "bpm": 174, "seconds": 273}
SWATCHES = {"mint": "#2dffa0", "numb": "#0a3a5c", "lamp": "#fff2cf", "pulse": "#f4fff8", "double": "#a02cff"}
KNOBS = {"doubling": Knob(1.0, 0.0, 2.0), "lamp": Knob(0.8, 0.0, 1.2)}
PADS = {"wake": Pad("fire", "mint"), "under": Pad("hold", "numb")}

# Feet first. Corners are numbered x 4, y 2, z 1.
LINES = [(0, 1), (5, 4), (1, 5), (4, 0), (0, 2), (5, 7), (1, 3), (4, 6), (2, 3), (7, 6)]
LAMP = [(3, 7), (6, 2)]


def setup(cube):
    at = Place(cube)
    # Which of an edge's strands each light is on, so a line can be thin and its twin lie beside it
    strand = np.zeros(cube.n, int)
    seen = {}
    for i, part in enumerate(cube.runs):
        key = (bool(cube.corners[part.start]), int(at.near[part.start]) if cube.corners[part.start] else int(at.edge[(part.start + part.stop) // 2]))
        seen.setdefault(key, []).append(part)
    for parts in seen.values():
        for j, part in enumerate(parts):
            strand[part] = j * 4 // len(parts)
    paths = []
    for a, b in LINES:
        d = a ^ b
        turns = [t for t in (4, 2, 1) if t != d]
        i = len(paths)
        before, after = a ^ turns[i % 2], b ^ turns[(i // 2) % 2]
        idx, way = [], []
        for k, (p, q) in enumerate(((before, a), (a, b), (b, after))):
            led, along = cube.route(p, q)
            idx.append(led), way.append(along + k - 1)
        idx, way = np.concatenate(idx), np.concatenate(way).astype(np.float32)
        near = strand[idx] < 2
        paths.append((idx[near], way[near], idx[~near], way[~near]))
    lamp = [cube.route(a, b) for a, b in LAMP]
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "at": at, "paths": paths, "lamp": lamp,
            "clock": 0.0, "awake": np.ones(10), "off": np.zeros(10), "to": np.zeros(10), "pulses": [],
            "jolt": 0.0, "wake": 0.0, "roll": 0.0, "next": 0, "slide": 0.0,
            "stir": 0.0, "fast": 0.0, "slow": 0.14, "low": 0.0, "lows": 0.0, "needle": 99.0, "deep": 0.0, "age": 0.0, "since": 0.0, "up": False, "drops": 0, "storm": 0.0}


def wake(st, wave, energy, step):
    """The song sleeps at half volume and wakes at full, so listen for the weight itself.

    One boom out of a hush, then sixteen beats, then the drop: it says when to put the lines under.
    """
    loud, low = energy * 0.5, 0.0
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        loud = float(np.sqrt(np.square(mono).mean()))
        low = float(np.sqrt(np.square((total[20:] - total[:-20]) / 20).mean()))
    ease = lambda b: 1 - np.exp(-step / b)
    st["fast"] += (loud - st["fast"]) * ease(0.8)
    st["slow"] += (loud - st["slow"]) * ease(10)
    st["low"] += (low - st["low"]) * ease(0.25)
    st["age"] += step
    st["since"] += step
    st["needle"] += step
    ready = 12 < st["needle"] < 24 and st["low"] > 0.15 and st["fast"] > 0.2
    drop = not st["up"] and st["age"] > 3 and (ready or st["fast"] > 0.36)
    if drop:
        st["up"], st["since"], st["needle"] = True, 0.0, 99.0
        st["drops"] += 1
    elif st["up"] and 3 < st["since"] < 3 + 2 * step and st["fast"] < 0.32:
        st["up"] = False  # only a gasp
        st["drops"] -= 1
    elif st["up"] and st["slow"] < 0.22 and st["since"] > 24:
        st["up"] = False
    elif not st["up"] and st["age"] > 3 and st["low"] > max(0.13, 2.2 * st["lows"]) and st["needle"] > 12:
        st["needle"] = 0.0
    st["lows"] += (low - st["lows"]) * ease(8)
    st["storm"] += (st["up"] - st["storm"]) * ease(0.1 if st["up"] else 2)
    return drop


def lit(way, middle, half):
    """The part of a line that's on: a slice of its lights and how bright each one is."""
    a, b = np.searchsorted(way, (middle - half - 0.03, middle + half + 0.03))
    return slice(a, b), np.clip((half - np.abs(way[a:b] - middle)) * 40, 0, 1)


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span * (-1 if f.reverse else 0 if f.freeze else 1)
    alive = min(1.0, 0.35 + 2 * f.energy)
    if f.discontinuity:
        st["pulses"].clear()
        st.update(clock=0.0, wake=0.0, jolt=0.0, storm=0.0, up=False, age=0.0, fast=0.0, slow=0.14,
                  low=0.0, lows=0.0, needle=99.0, deep=0.0)
    beat = s.span if s.span < 0.5 else s.span / 2  # a tempo heard at half speed counts the same
    drop = wake(st, f.audio.wave, f.energy, f.dt / beat) or f.pad["wake"].pressed
    storm = max(st["storm"], min(1.0, 2 * st["wake"])) * (1 - f.pad["under"].held)
    scene = int(st["since"] // 32)
    st["clock"] = 0.0 if storm > 0.6 else st["clock"] + abs(beats)
    st["wake"] = 1.0 if drop else st["wake"] * np.exp(-abs(beats) / 2.5)
    st["jolt"] = 1.0 if s.ear.snap else st["jolt"] * np.exp(-abs(beats) / 0.5)

    # The count: one line goes every bar. At nought, two bars of nothing but the lamp.
    count = int(st["clock"] // 4) % 13
    gone = 0 if storm > 0.6 else min(count, 10)
    racing = st["needle"] < 24 and storm < 0.6
    if racing:  # the needle is in: down to the last line within a bar and a half
        gone = max(gone, min(10, int(st["needle"] * 1.7)))
        st["clock"] = max(st["clock"], 40.0)
    st["deep"] += (racing * min(1.0, st["needle"] / 6) - st["deep"]) * (1 - np.exp(-abs(beats) / 0.3))
    if drop:
        st["deep"], st["awake"][:] = 0.0, 1.0
    goal = (np.arange(10) >= gone).astype(float)
    if racing:
        goal[5] = 1.0  # the one that stays, a post at the front
    st["awake"] += (goal - st["awake"]) * (1 - np.exp(-abs(beats) / np.where(goal > st["awake"], 0.15, 0.7)))

    sheets = storm > 0.05 and (scene % 2 == 0 if st["drops"] >= 2 else scene % 4 == 3)
    drift = scene % 2 == 1
    if drop or storm > 0.3 and s.ear.beat and s.ear.beats % 2 == 0:
        st["to"] = rng.uniform(0.25, 0.85, 10) * rng.choice([-1, 1], 10)
    st["slide"] += beats * 0.11 * storm
    to = st["to"] * storm
    if drift:
        to = ((st["slide"] * (1 + 0.15 * np.arange(10) % 0.6) + 0.37 * np.arange(10)) % 1.0 * 2.4 - 1.2) * storm
    st["off"] += (to - st["off"]) * (1 - np.exp(-abs(beats) / 0.22))
    apart = f.knob["doubling"] * storm * (0.16 + 0.3 * h.level + 0.12 * np.sin(st["slide"] * 9))

    # The lamp: two flat bars overhead that sway once we're awake
    sway = 0.35 * storm * np.sin(st["slide"] * 14)
    for j, (idx, along) in enumerate(st["lamp"]):
        half = 0.30 - 0.12 * storm
        bar = np.clip((half - np.abs(along - 0.5 - sway * (1 - 2 * j))) * 30, 0, 1)
        breath = 0.8 + 0.2 * np.sin(np.pi * st["clock"] / 8)
        rgb[idx] += c["lamp"] * (bar * f.knob["lamp"] * alive * breath * (0.75 - 0.4 * storm) * (1 - 0.8 * st["deep"]))[:, None]

    # Stirring: how much bass there is while the patient sleeps
    full = float(np.clip((s.ear.rumble - 0.32) / 0.14, 0, 1) * np.clip((f.energy - 0.4) / 0.3, 0, 1))
    st["stir"] += (full - st["stir"]) * (1 - np.exp(-abs(beats) / (0.15 if full > st["stir"] else 1.5)))
    stir = st["stir"] * (1 - storm)
    asleep = (1 - st["stir"]) * (1 - storm)
    rgb *= 1 - 0.45 * asleep * st["deep"]  # once the needle is in, the lamp dims too

    if sheets:
        st["roll"] += beats * 0.045
        for way, tone, gain in ((1, "mint", 1.0), (-1, "double", 1.0)):
            p = turned(f.cube.xyz, 0.7 + way * st["roll"] * 1.3, 0.55 * way + 0.25 * np.sin(st["roll"] * 3), 0.35 * way)
            level = p[:, 1] / 0.8 + 0.5 * (way < 0) + st["off"][0] * 0.35 * way + way * st["roll"] * 2
            wide = 0.09 + 0.04 * st["jolt"] + 0.03 * st["wake"]
            line = np.clip((wide - np.abs(level % 1.0 - 0.5)) * 25, 0, 1)
            rgb += c[tone] * (line * gain * storm * min(1.0, 0.7 + 0.3 * st["jolt"] + 0.5 * st["wake"]))[:, None]
    else:
        for n, (idx, way, idx2, way2) in enumerate(st["paths"]):
            up = max(st["awake"][n], 0.5 * stir * (n % 3 == 0))
            half = (0.36 - 0.14 * storm - 0.08 * asleep) * (0.12 + 0.88 * up) + 0.2 * st["wake"] + 0.08 * stir
            here, line = lit(way, 0.5 + st["off"][n], half)
            if 0.1 < up < 0.9:
                line = line * (1 - 0.7 * (np.sin(way[here] * 170 + 40 * st["clock"]) > 0))
            glow = up * (0.55 - 0.18 * asleep * st["deep"] + 0.25 * stir + 0.4 * s.ear.rumble * storm + 0.6 * st["wake"])
            rgb[idx[here]] += c["mint"] * (line * glow * alive)[:, None]
            if up < 0.98:
                here, numb = lit(way, 0.5, 0.36)
                rgb[idx[here]] += c["numb"] * (numb * (1 - up) * (0.3 + (0.7 + 0.5 * s.ear.thump) * (1 - storm) * (1 - st["deep"])) * alive)[:, None]
            if storm > 0.02:
                here, twin = lit(way2, 0.5 + st["off"][n] + apart * (1 if n % 2 else -1), half)
                rgb[idx2[here]] += c["double"] * (twin * (0.95 + 0.3 * st["wake"]) * storm)[:, None]
            elif stir > 0.05:
                here, twin = lit(way2, 0.5 + 0.3 * stir * (1 if n % 2 else -1), half * 0.45)
                rgb[idx2[here]] += c["double"] * (twin * up * 0.7 * stir)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine * (1 - 0.5 * storm))

    # The pulse, last and brightest: a blip for every word, down the line that goes numb next
    if h.note:
        if storm > 0.5:
            st["next"] = (st["next"] + 3) % 10
            st["pulses"] += [[0.0, st["next"]], [0.0, (st["next"] + 5) % 10]]
        else:
            st["pulses"].append([0.0, 5 if racing else min(gone, 9)])
        st["pulses"] = st["pulses"][-6:]
    for p in st["pulses"]:
        p[0] += abs(beats) / 1.3
        idx, way = st["paths"][p[1]][:2]
        at = p[0] * 1.5 - 0.25
        a, b = np.searchsorted(way, (at - 0.36, at + 0.1))
        idx, behind = idx[a:b], at - way[a:b]
        head = np.clip((0.07 - np.abs(behind)) * 40, 0, 1)
        tail = np.clip(1 - behind / 0.35, 0, 1) ** 2 * (behind > 0)
        fade = np.clip((1.15 - p[0]) * 5, 0, 1) * s.hero_light * (1 - 0.6 * st["deep"])
        rgb[idx] += c["pulse"] * ((head * 1.3 + 0.6 * tail) * fade)[:, None]
    st["pulses"] = [p for p in st["pulses"] if p[0] < 1.15]
    f.light("wake", c["mint"], 0.2 + 0.8 * storm)
