"""The chalk outline of a dog on a black floor, flat on its back: a thin wobbly line round the bottom of the cube, four
stubby legs in the air, two ears, and a police-blue beacon swinging past on one side. It should lie still, but the tail
wags on the off-beat, and every squelch of the bass makes the chalk line jump. When the track steps up a gear the dog
gets up on its hind legs: one whole side becomes its back, and its front paws rake claw marks along the top rails with
chalk dust raining down. It plays dead again, chases its own tail round the floor, and scratches with both paws."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Last Night A DJ Killed My Dog", "artist": "Mr. Oizo", "bpm": 125.03, "seconds": 268}
SWATCHES = {"chalk": "#FFFDF0", "dust": "#B8B4A4", "police": "#0A28FF", "tongue": "#FF5A78"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    outer = (np.abs(np.stack((x, y, z))) > 0.9).sum(axis=0) >= 2      # only the outside tubes: a thin line
    pillar = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    wide = np.abs(z) >= np.abs(x)
    u = np.where(wide, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)).astype(np.float32)
    low, high = y < -0.7, y > 0.7
    return {"hero": Hero("bass", 50, 420), "score": Score(fade=False), "x": x, "y": y, "z": z, "u": u,
            "outer": outer, "pillar": pillar, "low": low, "high": high, "hind": x > 0.7, "left": x < -0.7,
            "rails": high & (np.abs(z) > 0.7), "paw": np.where(z > 0, 0, 1),
            "grain": at.grain, "lane": at.lane.astype(np.float32), "roll": 0.0,
            "fast": 0.0, "slow": 0.0, "age": 0.0, "above": 0.0, "below": 0.0,
            "up": False, "steps": 0, "since": 0.0, "rise": 0.0, "now": 0.0, "side": 1, "wag": 0.0, "wagged": True,
            "jump": 0.0, "dust": 0.0, "fall": 0.0, "run": 0.0, "beacon": 0.0, "tick": 0, "stroke": [9.0, 9.0], "clock": 0.0}


def gear(v, f, s, beats):
    """Hear the track step up or down a gear. There may be no deck to ask."""
    a = f.audio
    loud = float(np.sqrt(np.square(np.asarray(a.wave)).mean())) if a.wave is not None and len(a.wave) else float(a.level)
    v["age"] += f.dt
    v["fast"] += (loud - v["fast"]) * (1 - np.exp(-f.dt / 0.45))
    v["slow"] += (loud - v["slow"]) * (1 - np.exp(-f.dt / min(8.0, 0.5 + v["age"])))
    v["above"] = v["above"] + beats if v["fast"] > 1.24 * v["slow"] else 0.0
    v["below"] = v["below"] + beats if v["fast"] < 0.72 * v["slow"] else 0.0
    ready = s.opened >= 16 and v["age"] > 8
    if not v["up"]:
        # a clear step, a drop, or a beat that has been going for a long time
        if ready and s.ear.beat and (v["above"] > 0.6 and v["since"] > 8 or v["since"] > 96 and s.drive > 0.8) or s.drop and ready:
            v.update(up=True, since=0.0, steps=v["steps"] + 1, dust=1.0)
    elif v["below"] > 3 and v["since"] > 8 or s.calm > 6:
        v.update(up=False, since=0.0)
    v["since"] += beats


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z = v["x"], v["y"], v["z"]
    if f.discontinuity:
        v.update(age=0.0, fast=0.0, slow=0.0, above=0.0, below=0.0, up=False, steps=0, since=0.0, dust=0.0, stroke=[9.0, 9.0])
    gear(v, f, s, beats)
    alive = min(1.0, 4 * f.energy)

    # what it's doing: lie, scratch, chase its tail, or scratch with both paws
    act = int(v["since"] // 32) % 4
    if not v["up"]:
        doing = "lie"
    elif v["steps"] < 2 and s.opened < 96:
        doing = ("scratch", "lie")[act % 2]          # the first time it soon drops dead again
    else:
        doing = ("scratch", "chase", "both", "chase")[act]
    up = doing in ("scratch", "both")
    v["rise"] += (float(up) - v["rise"]) * (1 - np.exp(-beats / (0.18 if up else 0.5)))
    rise = float(v["rise"])

    # --- each squelch redraws the chalk line
    if h.note:
        v["roll"] = (v["roll"] + 0.381966) % 1
        v["jump"] = 1.0
    v["jump"] = float(v["jump"] * np.exp(-beats / 0.35))
    rub = (v["grain"] + v["roll"]) % 1 < 0.80
    power = float((0.50 + 0.50 * max(v["jump"], 0.7 * h.level)) * (0.25 + 0.75 * alive))
    line = v["outer"] & rub

    # --- the beacon on the left, swinging past once every two beats
    v["beacon"] = (v["beacon"] + beats / 2) % 1
    sweep = float(1.5 * np.sin(2 * np.pi * v["beacon"]))
    if np.cos(2 * np.pi * v["beacon"]) > 0:              # it only shows on the way round, not on the way back
        lamp = v["left"] & (np.abs(z - sweep) < 0.30) & (y > -0.7)
        rgb += (lamp * (0.55 * alive * (0.6 if up else 1.0)))[:, None] * c["police"]

    # --- the tail: over to the other side on every off-beat
    v["now"] += beats
    if ear.beat:
        v["now"], v["wagged"] = 0.0, False
        v["tick"] += 1
    if v["now"] > 0.5 and not v["wagged"]:
        v["side"], v["wagged"] = -v["side"], True
    v["wag"] += (v["side"] * (0.62 if up else 0.42) - v["wag"]) * (1 - np.exp(-beats / 0.07))
    tail = float(v["wag"])

    dog = np.zeros(len(x), np.float32)
    if doing != "chase":
        lying = 1 - rise
        # on its back: the line round the floor and four legs in the air
        if lying > 0.03:
            dog += (line & v["low"]) * lying
            kick = 0.10 * v["jump"]
            leg = v["pillar"] & rub & (y < -0.38 + kick * np.sign(x * z) * v["side"])
            np.maximum(dog, leg * lying * 0.9, out=dog)
            ears = v["left"] & v["low"] & (np.abs(np.abs(z) - 0.38) < 0.10 + 0.07 * v["jump"])
            np.maximum(dog, ears * lying, out=dog)
        # up on its hind legs: its back is the whole right side, ears on top
        if rise > 0.03:
            top = -0.95 + 1.97 * rise
            body = v["hind"] & (y < top)
            shape = body & line | body & v["pillar"] & rub & (y < -0.30)
            ears = v["hind"] & v["high"] & (np.abs(np.abs(z) - 0.45) < 0.12 + 0.08 * v["jump"])
            np.maximum(dog, shape * min(1.0, rise * 1.2), out=dog)
            np.maximum(dog, ears * rise, out=dog)
            arms = v["rails"] & line & (x > 1 - 0.9 * rise)
            np.maximum(dog, arms * rise, out=dog)
        wagging = v["hind"] & v["low"] & (np.abs(z - tail) < 0.17)
        np.maximum(dog, wagging * 1.0, out=dog)
    else:
        # round and round the floor, its nose always just behind its own tail
        v["run"] = (v["run"] + 0.5 * beats) % 4
        back = (v["run"] - v["u"]) % 4                      # how far behind the nose, in edges
        trunk = line & v["low"] & (back < 2.9)
        head = v["low"] & rub & (back < 0.26 + 0.05 * v["jump"])
        legs = v["pillar"] & rub & (back > 0.1) & (back < 2.6) & (y < -0.45 + 0.25 * v["jump"])
        tip = v["low"] & (np.abs(back - 3.15 - 0.10 * tail) < 0.10)
        np.maximum(dog, np.maximum(trunk, legs) * 0.8, out=dog)
        np.maximum(dog, head * 1.0, out=dog)
        rgb += (tip * power)[:, None] * c["tongue"]
    rgb += (dog * power)[:, None] * c["chalk"]

    # --- claws. A paw rakes a rail every half beat, or both do on the beat
    v["stroke"] = [min(9.0, t + beats) for t in v["stroke"]]
    v["clock"] += beats
    if ear.beat:
        v["clock"] = 0.0
        if up and rise > 0.5:
            v["stroke"][0] = 0.0
            if doing == "both":
                v["stroke"][1] = 0.0
            v["dust"] = min(1.0, v["dust"] + 0.35)
    elif doing == "scratch" and rise > 0.5 and v["clock"] >= 0.5 > v["clock"] - beats:
        v["stroke"][1] = 0.0
    for paw, t in enumerate(v["stroke"]):
        if t < 1.6:
            reach = 1 - 1.9 * min(1.0, t / 0.28)
            # what's scratched away stays a moment as three hard dashes
            mark = v["rails"] & (v["paw"] == paw) & (x > reach) & (x < 0.62)
            gouge = mark * float(np.exp(-t / 0.45)) * ((v["lane"] * 3 + 1.4 * x) % 1 < 0.66)
            tip = v["rails"] & (v["paw"] == paw) & (np.abs(x - reach) < 0.12) & (t < 0.30)
            rgb += np.maximum(gouge * 0.85, tip)[:, None] * c["chalk"]

    # --- dust, a few specks falling down every tube
    v["dust"] = float(v["dust"] * np.exp(-beats / 3))
    if v["dust"] > 0.03:
        v["fall"] = (v["fall"] + 0.42 * beats) % 1
        speck = (v["lane"] * 7 + 1.1 * y + 0.4 * x + v["fall"]) % 1 < 0.06 * v["dust"] + 0.01
        rgb += (speck * (0.65 * v["dust"] + 0.1))[:, None] * c["dust"]
    np.clip(rgb, 0, 1, out=rgb)
