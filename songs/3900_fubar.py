"""A bridge started from both banks by two crews who never spoke. A mustard deck is flung out from the left along the
top, a purple one from the right along the bottom, a clanking section at a time, very proud, and they miss each other
by the whole height of the cube. When the weight lands somebody tries to make it fit: the decks buckle round the
corners in zigzags, their ends bang, grind and overshoot, dirty white bolts spray out, and a lorry drives over it all.

The bass is the hero: it shoves the two ends through each other. Kicks jolt the whole bridge a notch sideways.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fubar", "artist": "Tsuruda", "bpm": 144.0, "seconds": 226}
SWATCHES = {"mustard": "#e8a800", "purple": "#8a14ff", "bolt": "#fff1d2", "grind": "#ff4a08", "pencil": "#9cc8ff"}


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = (xyz / 1.3).T
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    # Round the front square from the top left: 0-1 roof, 1-2 right post, 2-3 floor going back, 3-4 left post.
    # The back square is the same, and the rails between them belong to the corner they start from.
    side = np.abs(x) > np.abs(y)
    q = np.where(side, np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2), np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2))
    inner = np.where(side, np.abs(x), np.abs(y)) < 0.93
    return {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": g, "x": x, "y": y, "z": z, "xyz": xyz,
            "q": (q % 4).astype(np.float32), "inner": inner, "tie": axis == 2, "front": z > 0,
            "fast": 0.0, "slow": 0.0, "peak": 1e-3, "age": 0.0, "low": 0.0, "since": 99.0, "wreck": False, "fit": 0.0,
            "built": 0.0, "count": 0, "clank": 0.0, "shift": 0.0, "aim": 0.0, "push": 0.0, "way": 1.0, "jobs": 0,
            "bolts": [], "lorry": 0.0, "steel": 0.0}


def fresh(v):
    # Keep how heavy it was before the jump, so landing somewhere much heavier still counts
    v["bolts"].clear()
    v.update(fast=v["slow"], low=0.0, since=99.0, wreck=False, fit=0.0, built=0.0, count=0,
             clank=0.0, shift=0.0, aim=0.0, push=0.0, jobs=0, lorry=0.0)


def weigh(f, v, s, beats):
    """True when the song suddenly gets much heavier than it has been. No deck marks that moment here."""
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.bass
    v["age"] += beats
    v["fast"] += (loud - v["fast"]) * (1 - np.exp(-beats / 1.5))
    if v["age"] < 8:
        v["slow"] = max(v["slow"], v["fast"])
    v["slow"] += (v["fast"] - v["slow"]) * (1 - np.exp(-beats / 24))
    v["peak"] = max(v["fast"], v["peak"] * np.exp(-beats / 900))
    v["since"] += beats
    landed = False
    if not v["wreck"]:
        jump = v["fast"] > 1.4 * v["slow"] and v["fast"] > 0.6 * v["peak"] and v["age"] > 8
        if (jump or s.drop or s.opened > 128 and v["fast"] > 0.8 * v["peak"]) and (s.ear.kick or s.ear.beat):
            landed, v["wreck"], v["since"], v["low"] = True, True, 0.0, 0.0
            v["jobs"] += 1
    else:
        v["low"] = v["low"] + beats if v["fast"] < 0.52 * v["peak"] else 0.0
        if v["low"] > 8 and v["since"] > 24:  # they've all stopped to look at the drawings
            v.update(wreck=False, built=0.0, count=0, shift=0.0, aim=0.0)
            s.opened = 0
    return landed


def gap(a, b):
    """The shorter way round the loop, with a sign."""
    return (a - b + 2) % 4 - 2


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        fresh(v)
    alive = min(1.0, 3 * f.energy)
    landed = weigh(f, v, s, beats)
    thump, crack = ear.thump, ear.crack

    def ease(name, to, time):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / time))

    ease("fit", float(v["wreck"]), 0.12 if v["wreck"] else 1.5)
    ease("clank", 0.0, 0.7)
    m, q, inner = v["fit"], v["q"], v["inner"]
    x, y = v["x"], v["y"]

    # --- two proud crews ---
    if m < 0.99:
        if ear.beat:
            v["count"] += 1
            if v["count"] % 4 == 1:  # a section a bar, then they start on a second course
                v["built"] = v["built"] + 1 if v["built"] < 12 else 5.0
                v["clank"] = 1.0
        n = v["built"]
        plank = (x + 1) * 5  # ten sections across
        far = 10 - plank
        gone = 1 - m
        for deck, at, tone in ((y > 0.72, plank, c["mustard"]), (y < -0.72, far, c["purple"])):
            reach = min(n, 7)
            laid = deck & (at < reach) & (at % 1.0 < np.where(inner, 0.45, 0.72)) & (v["front"] | inner)
            new = deck & (at >= reach - 1) & (at < reach) & (at % 1.0 < 0.72)
            light = laid * (0.26 + 0.50 * thump) + new * (0.9 * v["clank"] + 0.25)
            rgb += tone * (light * gone * alive)[:, None]
            # the crane drops the next one on the beat
            swing = deck & (np.abs(at - reach - 0.5 - 2.2 * v["clank"]) < 0.4)
            rgb += c["bolt"] * (swing * (0.25 + 0.75 * crack) * gone * alive)[:, None]
        # Banks: each crew's own towers, cross-braced, standing up to the bass
        tall = 0.45 + 0.55 * min(1.0, n / 6)
        brace = (y * 4 + inner * 0.5 + 0.25) % 1.0 < 0.5
        left = (x < -0.72) & (y > 1 - 2 * tall) & (np.abs(y) < 0.74) & brace & v["front"]
        right = (x > 0.72) & (y < -1 + 2 * tall) & (np.abs(y) < 0.74) & brace & v["front"]
        push = (0.18 + 0.5 * ear.rumble + 0.3 * thump) * gone * alive
        rgb += c["mustard"] * (left * push)[:, None]
        rgb += c["purple"] * (right * push * 1.2)[:, None]
        if s.drive < 0.5:  # the drawings: one thin pencil line, going over and over it
            line = v["front"] & (np.abs(gap(q, 0.35 * f.t % 4)) < 0.16)
            rgb += c["pencil"] * (line * 0.7 * gone * alive)[:, None]

    # --- making it fit ---
    if m > 0.01:
        if landed:
            v["push"], v["way"] = 1.0, 1.0
        if ear.kick:
            v["way"] = -v["way"] if ear.beats % 3 else v["way"]
            v["aim"] += (0.30 + 0.25 * h.pitch) * v["way"] + 0.10
        ease("shift", v["aim"], 0.22)
        ease("push", h.level * (0.55 + 0.45 * h.pitch), 0.12)
        heavy = min(1.0, v["fast"] / v["peak"])
        flip = int(v["since"] // 32) % 2
        home = v["shift"] + 0.5 * flip
        reach_a = 0.38 + 0.50 * v["push"] * heavy + 0.10 * thump
        reach_b = 0.38 + 0.50 * (1 - v["push"]) * heavy + 0.22 * crack
        a, b = gap(q, home), gap(q, home + 2)
        # Kinked: the plates jump from the outside of the frame to the inside and back
        kink = (q * 5 + 0.5 * inner + 0.25 * v["front"]) % 1.0 < 0.52
        power = (0.50 + 0.30 * thump + 0.35 * v["push"]) * m * alive
        body = ~v["tie"] & kink
        on_a, on_b = np.abs(a) < reach_a, np.abs(b) < reach_b
        rgb += c["mustard"] * (body * on_a * power)[:, None]
        rgb += c["purple"] * (body * on_b * power * 1.35)[:, None]
        # The torn ends, grinding red hot
        ends = (np.abs(np.abs(a) - reach_a) < 0.07) | (np.abs(np.abs(b) - reach_b) < 0.07)
        rgb += c["grind"] * (ends * (0.45 + 0.8 * v["push"]) * m * alive)[:, None]
        # Ties between front and back only catch on the hits
        rgb += c["grind"] * ((v["tie"] & kink) * thump * 0.35 * m * alive)[:, None]
        # Bolts: shells of grit flung out from where the ends hit
        if ear.snap or landed:
            spot = (home + reach_a * (1 if ear.beats % 2 else -1)) % 4
            k, r = int(spot), 2 * (spot % 1.0) - 1
            px, py = ((r, 1), (1, -r), (-r, -1), (-1, r))[k]
            v["bolts"] = v["bolts"][-2:] + [[0.0, 1.3 * px, 1.3 * py]]
        for one in v["bolts"]:
            one[0] += beats
            out = np.sqrt(np.square(v["xyz"] - np.array([one[1], one[2], 1.2], np.float32)).sum(axis=1))
            shell = (np.abs(out - 2.1 * one[0]) < 0.32) & (g.grain < 0.45)
            rgb += c["bolt"] * (shell * max(0.0, 1 - one[0] / 1.5) * 1.1 * m * alive)[:, None]
        v["bolts"] = [one for one in v["bolts"] if one[0] < 1.5]
        # The lorry goes over it regardless, bucking at every bump
        v["lorry"] = (v["lorry"] + beats * (0.42 + 0.5 * thump) * (1 if v["jobs"] % 2 else -1)) % 4
        cab = gap(q, v["lorry"])
        ahead = cab if v["jobs"] % 2 else -cab
        lorry = v["front"] & ~v["tie"] & (np.abs(cab) < 0.17)
        beam = v["front"] & ~v["tie"] & (ahead > 0.17) & (ahead < 0.42) & inner
        rgb *= (1 - 0.95 * lorry * m)[:, None]
        rgb += c["bolt"] * ((lorry * 1.15 + beam * 0.4) * m * alive)[:, None]
    rgb *= s.light
