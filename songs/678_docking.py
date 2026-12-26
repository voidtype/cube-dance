"""Two spacecraft docking, for a song about finally finding the one. A champagne ring and a magenta ring,
each with its dark hull and a few lit windows behind it, drift together across the front, meet crooked, back
off and try again a little straighter. Kicks fire the engines at the far ends and the piano lights the windows.
At the drop they finally kiss and lock: white clamps snap round the join and the voice pours through the
hatch as warm light, running down both hulls with every syllable. Every eight bars they let go, swing round
and meet again another way: side by side, one above the other, or turning like a wheel.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Finally", "artist": "CeCe Peniston", "bpm": 120.12, "seconds": 249}
SWATCHES = {"champagne": "#ffd08a", "magenta": "#ff0a8a", "warm": "#ff7a10", "clamp": "#fff4e6"}
KNOBS = {"hatch": Knob(1.0, 0.3, 1.6), "windows": Knob(1.0, 0.2, 1.6)}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y, z = np.asarray(cube.xyz, np.float32).T
    return {"hero": Hero("voice", 330, 1400), "piano": Hero("stab", 400, 2000), "score": Score(), "at": at,
            "x": x, "y": y, "z": z, "strip": at.run % 2, "turn": 0.0, "goal": 0.0, "gap": 0.6, "tilt": 0.5, "try": 0.0,
            "tries": 0, "kiss": 99.0, "scene": -1, "kick": 0.0, "snap": 0.0, "keys": np.zeros(2), "chord": 0, "roll": 0.0,
            "pulses": [], "clamp": 0.0}


def render(f, rgb):
    m, c, h, p, at = f.state, f.colour, f.state["hero"], f.state["piano"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, dt, up = s.ear, f.dt, s.drive
    p.hear(f.audio, ear, dt, s.span)
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    if f.discontinuity:
        m["pulses"].clear()
        m["try"], m["tries"], m["scene"] = 0.0, 0, -1
    alive = min(1.0, 4 * f.energy)
    full = s.storm > 0.5 and s.drops > 0

    def ease(name, to, time):
        m[name] += (to - m[name]) * (1 - np.exp(-dt / (time * s.span)))
        return float(m[name])

    m["kick"] = 1.0 if ear.beat and up > 0.3 else m["kick"] * np.exp(-dt / (0.45 * s.span))
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-dt / (0.4 * s.span))
    kick, snap = float(m["kick"]), float(m["snap"])
    m["kiss"] += abs(beats)

    # --- where the two ships are ---
    if full:
        if s.drop or s.scene != m["scene"]:  # they meet on the first beat of every eight bars
            m["scene"], m["kiss"], m["clamp"] = s.scene, 0.0, 1.0
            if s.drop:
                m["goal"] = TAU * round(m["turn"] / TAU)
        way = s.scene % 4
        apart = m["kiss"] > 27.5  # undocked, and swinging round to the next way of meeting
        if apart:
            left = float(np.clip((32 - m["kiss"]) / 4.5, 0, 1))
            gap, tilt = 0.10 + 0.62 * np.sin(np.pi * left) ** 0.7, 0.35 * np.sin(np.pi * left)
            m["goal"] += beats * np.pi / 8  # a quarter turn a time
        else:
            gap, tilt = 0.10 + 0.05 * kick, 0.0
            if way == 2:
                m["goal"] += beats * np.pi / 8
            elif way == 3:
                m["goal"] += beats * np.pi / 16 * (1 if m["kiss"] % 8 < 4 else -1)
            else:
                m["goal"] += (np.pi / 2 * round(m["goal"] / (np.pi / 2)) - m["goal"]) * (1 - np.exp(-dt / s.span))
        ease("turn", m["goal"], 0.35)
        ease("gap", gap, 0.09 if m["kiss"] < 2 else 0.3)
        ease("tilt", tilt, 0.09 if m["kiss"] < 2 else 0.4)
    else:
        m["try"] += abs(beats) / 16  # four bars to an attempt
        if m["try"] >= 1:
            m["try"], m["tries"] = m["try"] % 1.0, m["tries"] + 1
        near = np.sin(np.pi * min(1.0, m["try"] * 1.25)) ** 2 if m["try"] < 0.8 else 0.0
        miss = 0.75 * 0.72 ** min(m["tries"], 5)  # each miss is smaller than the last
        gap, tilt = 0.66 - (0.66 - 0.12 - 0.16 * miss) * near, (miss + 0.10) * (1 if m["tries"] % 2 else -1)
        if s.togo < 6:
            gap = 0.80  # one long breath, far apart
        ease("gap", gap, 0.5)
        ease("tilt", tilt * (0.4 + 0.6 * near), 1.0)
        ease("turn", TAU * round(m["turn"] / TAU), 1.0)
        m["goal"] = m["turn"]
    held = full and m["kiss"] < 27.5
    turn, gap, tilt = float(m["turn"]), float(m["gap"]), float(m["tilt"])
    ct, st = float(np.cos(turn)), float(np.sin(turn))
    u = ct * m["x"] + st * m["y"]  # along the line they fly
    v = ct * m["y"] - st * m["x"]
    end = 1.3 * (abs(ct) + abs(st))
    m["roll"] += beats * (0.03 + 0.10 * full)
    tight = float(np.clip(s.togo / 8, 0.15, 1)) if s.togo < 8 else 1.0

    # --- the hulls: windows the piano lights, engines the kick fires ---
    if p.note:
        m["chord"] += 1
        m["keys"][m["chord"] % 2] = 1.0
        if full:
            m["keys"][:] = 1.0
    m["keys"] *= np.exp(-dt / (0.8 * s.span))
    ring_l, ring_r = u + gap + tilt * (0.5 * v + 0.35 * m["z"]), u - gap + tilt * (0.5 * v - 0.35 * m["z"])
    around = np.arctan2(v, m["z"]) / TAU
    swap = s.drops >= 2 and full
    for k, (ring, name) in enumerate(((-ring_l, "champagne"), (ring_r, "magenta"))):
        out = np.maximum(ring, 0)  # metres behind this ship's ring
        hull = ring > 0.24
        deck = (out * 2.6 - (0.25 * m["kiss"] if held else 0)) % 1.0
        window = hull & (deck < 0.45) & ((around * 8 + float(m["roll"]) + 0.5 * k) % 1.0 < 0.40)
        lit = (0.04 + 1.0 * float(m["keys"][k])) * f.knob["windows"] * alive * tight * (0.55 + 0.45 * up)
        colour = c[name] if not (swap and s.scene % 2) else c[("magenta", "champagne")[k]]
        rgb += colour * (window * lit)[:, None]
        # engines
        tail = np.abs(u) > end - 0.30
        jet = hull & tail & (np.abs(np.abs(v) - 0.42) < 0.06 + 0.26 * kick * up)  # two nozzles to a post
        rgb += colour * (jet * (0.30 + 0.85 * kick * up) * alive * tight)[:, None]
        # the ring: two hard rims and a dimmer collar between them
        rim = np.clip((0.15 + 0.03 * snap - np.abs(ring - 0.12)) * 25, 0, 1)
        collar = rim * (np.abs(ring - 0.12) < 0.05)
        rgb *= (1 - rim)[:, None]
        rgb += colour * ((rim - 0.65 * collar) * (0.85 + 0.35 * snap) * alive)[:, None]

    # --- locked: the clamps, and the light through the hatch ---
    if held:
        shut = float(np.clip(m["kiss"] * 5, 0, 1))
        far = np.abs(u)
        reach = 0.62 - 0.27 * shut
        claw = (far > 0.02) & (far < reach + 0.10 * snap) & (np.sin(TAU * (around * 10)) > 0.1)
        hit = np.exp(-float(m["kiss"]) / 1.5)
        rgb *= (1 - 0.8 * claw)[:, None]
        rgb += c["clamp"] * (claw * (0.35 + 0.55 * snap + 0.6 * hit))[:, None]
    rgb *= s.light

    show = float(s.hero_light) * alive
    if h.note and len(m["pulses"]) < 5:
        m["pulses"].append([0.0, 0.7 + 0.3 * h.pitch])
    wide = (0.10 + 0.34 * h.level + 0.55 * np.exp(-m["kiss"] / 2.5)) if held else 0.05 + 0.10 * h.level
    pour = np.clip((wide * f.knob["hatch"] - np.abs(u)) * 25, 0, 1)
    if held:
        rgb *= (1 - pour * show * h.shine)[:, None]
        rgb += (c["warm"] + c["clamp"] * 0.12) * (pour * (0.35 + 0.8 * h.shine) * show)[:, None]
    else:  # apart, the voice is only a warm crack of light on each ring's lips
        lips = (np.abs(ring_l) < wide) | (np.abs(ring_r) < wide)
        rgb *= (1 - lips * h.shine * show)[:, None]
        rgb += (c["warm"] + c["clamp"] * 0.12) * (lips * h.shine * 1.1 * show)[:, None]
    for one in m["pulses"]:
        one[0] += abs(beats)
        far = (0.15 + 0.85 * one[0]) if held else 0.45 * one[0]
        gone = 1 - one[0] / (2.2 if held else 1.0)
        if gone > 0:
            where = np.abs(u) - far if held else np.minimum(np.abs(ring_l + 0.12 + far), np.abs(ring_r - 0.12 - far))
            band = np.clip((0.09 - np.abs(where)) * 25, 0, 1) * (np.abs(u) < end - 0.22)
            rgb += (c["warm"] + c["clamp"] * 0.12) * (band * gone**0.6 * one[1] * show * (1.0 if held else 0.7))[:, None]
    m["pulses"] = [o for o in m["pulses"] if o[0] < (2.2 if held else 1.0)]
