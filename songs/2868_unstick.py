"""A little floatplane that can't get off the lake. Two white hulls plough along the bottom rails with teal
spray dragging behind, skipping, sticking, skipping again. Each run is longer than the last, until they climb the far
posts and slide back. The voice is the scarlet wing carried overhead: it stretches with every word.
The drop is the water letting go: the spray falls off the cube in one torn sheet and a scarlet wing banks up through the
frame from a low corner to the high one across from it, leaving thin silver wakes that close below. Then it rolls, then it flies
as a biplane. In the breakdown it glides down to its own reflection, touches, and has to start all over again.
"""

import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ready To Fly (Hardcore Mix)", "artist": "Sub Focus, Dimension", "bpm": 174, "seconds": 176}
SWATCHES = {"scarlet": "#ff1420", "spray": "#00b8a0", "hull": "#f6f8ff", "silver": "#8fb4d8"}


def hard(gap, edge=0.03):
    return np.clip(gap / edge + 0.5, 0, 1)


def setup(cube):
    at = Place(cube)
    ax, ay, az = np.abs(at.x), np.abs(at.y), np.abs(at.z)
    # The way a hull goes: along a bottom rail (0 to 2), then up the post at the end (2 to 4)
    rail = (at.y < -0.7) & (az > 0.7)
    post = (at.x > 0.7) & (az > 0.7) & ~rail
    slip = np.flatnonzero(rail | post)
    way = np.where(rail[slip], at.x[slip] + 1, at.y[slip] + 3)
    turn = np.arctan2(at.z, at.x)
    return {
        "hero": Hero("voice", 280, 1500), "score": Score(), "at": at,
        "slip": slip, "way": way, "grain": at.grain[slip],
        "wing": np.flatnonzero((at.y > 0.7) & (az > 0.7)), "lake": np.flatnonzero(rail),
        "torn": (0.16 * np.sin(3 * turn + 1) + 0.12 * np.sin(7 * turn) + 0.08 * np.sin(13 * turn + 2)
                 + 0.10 * (at.lane - 0.5)).astype(np.float32),
        "t": 0.0, "runs": 0, "at_way": 0.0, "span": 0.3, "word": 0.0, "air": False, "splash": 9.0, "fly": -1.5,
        "corner": 0, "roll": 0.6, "loop": 0.0, "high": 0.8,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v.update(t=0.0, runs=0, at_way=0.0, air=False, splash=9.0, fly=-1.5, high=0.8)
    v["word"] = 1.0 if h.note else v["word"] * float(np.exp(-beats / 0.6))
    v["span"] += (0.16 + 0.62 * h.level - v["span"]) * float(1 - np.exp(-beats / 0.25))
    v["splash"] += beats
    storm = float(np.clip((s.storm - 0.58) / 0.25, 0, 1)) if s.drops else 0.0
    if s.drop:
        v.update(air=True, fly=-1.05, corner=s.drops - 1, high=0.85, runs=4, t=0.0)
    light, voice = alive * s.light, alive * s.hero_light

    # --- on the water --------------------------------------------------------------
    if not v["air"] and storm < 1:
        v["t"] += beats
        if v["t"] >= 8:
            v["t"] = 0.0
            v["runs"] += 1
        t, reach = v["t"], 0.8 + 0.19 * min(v["runs"], 14)
        go = min(1.0, t / 5.5)
        place = reach * (1 - (1 - go) ** 1.7)
        if reach > 2 and t > 5.5:  # too steep: it slides back down to the water
            place = max(2.0, place - 0.75 * (t - 5.5) ** 2)
        v["at_way"] = place
        hop = t % 1.0  # it touches on the beat and skips off it
        wet = 1.0 if hop < 0.55 or go >= 1 else 0.0
        fade = float(np.clip((8 - t) / 0.8, 0, 1) * np.clip(t / 0.15, 0, 1))
        wash = 1.0 - storm
        slip, way = v["slip"], v["way"]
        behind = place - way
        hull = hard(0.24 - np.abs(behind))
        # Torn spray: long streaks while it's ploughing, a few drops while it's off the water
        drag = (0.35 + 0.75 * min(1.0, reach / 2)) * (0.55 + 0.45 * wet)
        far = np.clip((behind - 0.22) / drag, 0, 1)
        drops = (behind > 0.22) & (v["grain"] > 0.15 + 0.85 * far)
        rgb[slip] += c["spray"] * (drops * (1.0 - 0.6 * far) * (0.6 + 0.5 * wet) * (0.7 + 0.4 * s.ear.thump) * fade * wash * light)[:, None]
        rgb[slip] += c["hull"] * (hull * (0.65 + 0.35 * (1 - wet)) * fade * wash * light)[:, None]
        # The wing overhead is the voice
        wing = v["wing"]
        x = np.abs(g.x[wing] - min(place, 2.0) + 1)
        half = v["span"]
        bar = hard(half - x)
        rgb[wing] += c["scarlet"] * (bar * (0.36 + 0.60 * h.level) * wash * voice)[:, None]
        rgb[wing] += c["hull"] * (bar * hard(x - half + 0.09) * v["word"] * wash * voice)[:, None]

    # --- gliding down to its own reflection ------------------------------------------
    if v["air"] and storm < 1:
        drift = 1.0 - storm
        if storm < 0.3:
            v["high"] -= beats * 1.65 / 36
        bank = 0.16 * np.sin(v["loop"])
        v["loop"] += beats * np.pi / 8
        y = v["high"] + float(bank) * g.x
        rgb += c["scarlet"] * (hard(0.10 + 0.05 * h.level - np.abs(g.y - y)) * (0.45 + 0.65 * h.level) * drift * voice)[:, None]
        rgb += c["silver"] * (hard(0.035 - np.abs(g.y + 0.9 + 0.5 * (y + 0.8))) * 0.45 * drift * light)[:, None]
        if v["high"] < -0.80:
            v.update(air=False, t=0.0, runs=4, splash=0.0)
    if v["splash"] < 3:
        ring = np.abs(np.abs(g.x[v["lake"]]) - v["splash"] * 0.45)
        rgb[v["lake"]] += c["spray"] * (hard(0.12 - ring) * (1 - v["splash"] / 3) * light)[:, None]

    if storm < 0.01:
        return
    # --- off the water ------------------------------------------------------------------
    power = storm * light
    if s.since < 2.4:  # the lake lets go: one torn sheet, falling faster and faster
        edge = 1.05 - 0.55 * s.since - 0.40 * s.since**2
        gap = g.y - edge - v["torn"]
        sheet = hard(gap + 0.55) * hard(0.12 - gap)
        rgb += c["spray"] * (sheet * 1.05 * power)[:, None]
    lake = v["lake"]
    close = 1 - (s.since % 32) / 32
    rgb[lake] += c["silver"] * (hard(0.05 - np.abs(np.abs(g.x[lake]) - close)) * 0.8 * power)[:, None]

    scene = (s.scene + (1 if s.drops % 2 == 0 and s.since > 32 else 0)) % 3
    push = beats * (1 + 0.6 * (s.ear.thump - 0.35))
    half = 0.22 + 0.08 * h.level
    if scene == 0:  # a banked wing climbs from a low corner to the high one across from it
        v["fly"] += push * 2.2 / 6
        if v["fly"] > 1.15:
            v["fly"], v["corner"] = -1.05, v["corner"] + 1
        sx, sz = ((1, 1), (-1, 1), (-1, -1), (1, -1))[v["corner"] % 4]
        lean = (g.x * sx + 1.25 * g.y + g.z * sz) / 1.89
        wings = [lean - v["fly"]]
    elif scene == 1:  # a slow roll, each word throws it further round
        v["roll"] += push * np.pi / 16 + (0.22 if h.note else 0.0)
        a, b = float(np.cos(v["roll"])), float(np.sin(v["roll"]))
        wings = [a * g.y + b * g.z + 0.25 * g.x]
    else:  # a biplane: two wings, one above the other, swooping
        v["loop"] += push * np.pi / 8
        rise, bank = 0.42 * float(np.sin(v["loop"])), 0.55 * float(np.cos(v["loop"] / 2))
        lean = g.y - rise - bank * g.z
        half *= 0.7
        wings = [lean - 0.36, lean + 0.36]
    for d in wings:
        rgb += c["scarlet"] * (hard(half - np.abs(d)) * (0.90 + 0.35 * h.level) * storm * voice)[:, None]
        # Its leading edge catches the light when a word starts
        rgb += c["hull"] * (hard(0.05 - np.abs(d - half - 0.05)) * (0.40 + 0.75 * v["word"]) * storm * voice)[:, None]
        # and a thin silver trail hangs in the air behind it
        rgb += c["silver"] * (hard(0.03 - np.abs(d + half + 0.24)) * 0.55 * power)[:, None]
