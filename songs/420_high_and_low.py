"""A pair of scales. A brass pan hangs low on one side, a pan of pale ice hangs high on the other, each a
hard block riding its two posts on dotted chains. The hero is the voice and keys: every note drops a white
weight down a chain, and after a few of them the pans trade places while a counterweight rolls along the beam
on the roof. In the breakdown the scales almost balance. The drop cuts the beam: the ice crashes to the floor
and splashes across it, the brass shoots up through the roof and rings it, over and over, turning to the other
pair of sides each scene. After the second drop all four posts have a pan of their own.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "High & Low - Zero T Remix", "artist": "Lenzman/Redeyes/Zero T", "bpm": 174, "seconds": 264}
SWATCHES = {"brass": "#ff9418", "ice": "#9fdcff", "weight": "#fff6e4", "chain": "#6a4a8c"}


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("stab", 380, 1000), "score": Score(), "at": at,
            "column": np.minimum(np.abs(at.x), np.abs(at.z)) > 0.80,
            "roof": at.y > 0.86, "floor": at.y < -0.86,
            "tip": 1.0, "speed": 0.0, "goal": 1.0, "load": 0, "rest": 0.0, "sway": 0.0,
            "grains": [], "throws": [], "beats": 0, "flare": np.zeros(2), "turn": 0}


def pan(g, q, side, height, thick):
    """A block across one whole side of the cube."""
    return inside(np.abs(g.y - height) - thick, 0.025) * (q * side > 0.42)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["grains"], st["throws"] = [], []
    storm, calm = s.storm, 1 - s.drive
    st["sway"] += beats
    st["rest"] += beats
    st["flare"] *= np.exp(-beats / 0.7)
    turned = st["turn"] % 2
    q = g.z if turned else g.x
    hung = float(np.clip(1.6 - 2.4 * storm, 0, 1)) if s.since > 1 else 0.0

    # --- the scales, while the beam holds ---------------------------------------
    if h.note:
        st["load"] += 1
    if st["rest"] > 4 and st["load"] >= 5 or st["rest"] > 16 and f.energy > 0.05:
        st["goal"], st["load"], st["rest"] = -st["goal"], 0, 0.0
    level = 0.22 * np.sin(st["sway"] * np.pi / 8) if calm > 0.6 and s.drops else st["goal"]
    step = min(beats, 0.2)
    st["speed"] += step * (2.2 * (level - st["tip"]) - 1.9 * st["speed"])
    st["tip"] += step * st["speed"]
    tip = float(np.clip(st["tip"], -1, 1))
    if hung > 0:
        thump = 0.14 + 0.06 * s.ear.thump
        dim = 0.75 - 0.35 * h.shine
        for side, tint, j in ((1, "ice", 0), (-1, "brass", 1)):
            y = 0.92 * tip * side
            glow = hung * (dim + 0.6 * st["flare"][j])
            rgb += (pan(g, q, side, y, thump) * glow)[:, None] * c[tint]
            links = (q * side > 0.74) & st["column"] & (g.y > y + thump) & ((g.y - y) * 5 % 1 < 0.42)
            rgb += (links * 0.20 * hung)[:, None] * c["chain"]
        # The counterweight rolls to the low side of the beam
        roll = np.abs(q + 0.62 * tip) - 0.13
        beam = st["roof"] & (np.abs(q) < 0.74) & (np.abs(g.x if turned else g.z) > 0.8)
        rgb += (beam * (0.05 + 0.65 * inside(roll, 0.02)) * hung * 1.3)[:, None] * c["chain"]

    # --- the beam is cut ----------------------------------------------------------
    if s.drop:
        st["throws"] = [[0.0, 1 if tip >= 0 else -1, turned, 1.0]]
        st["beats"] = 0
    elif s.ear.beat and storm > 0.5:
        st["beats"] += 1
        if st["beats"] % 2 == 0:
            side = 1 if st["beats"] % 4 else -1
            st["throws"] = st["throws"][-2:] + [[0.0, side, turned, 0.85]]
    if storm > 0.5 and s.scene % 2 != turned and s.since > 8:
        st["turn"] += 1
    if storm < 0.3 and s.since > 8:
        st["turn"] = 0
    split = s.drops >= 2 and s.scene % 2 == 1  # a pan for every post
    for throw in st["throws"]:
        age, side, way, power = throw
        throw[0] += beats
        a, b = (g.z, g.x) if way else (g.x, g.z)
        if split:
            a = np.where(b > 0, a, -a)
        go = min(1.0, age / 0.7)
        land = max(0.0, age - 0.7)
        power = power * float(np.exp(-max(0, age - 2.0) / 0.7)) * storm
        near, far = a * side > 0.42, a * side < -0.42
        # Ice: down like a dropped plate, then broken across the floor
        y = 0.95 - 1.9 * go * go
        body = inside(np.abs(g.y - y) - 0.24, 0.02)
        tail = np.clip(1 - (g.y - y) / 0.7, 0, 1) ** 2 * (g.y > y) * (0.45 * np.exp(-land / 0.3))
        rgb += (near * np.maximum(body * np.exp(-land / 2.0), tail) * power)[:, None] * c["ice"]
        # Brass: up, faster and faster, and gone
        y = -0.95 + 2.1 * go * go + 1.2 * land
        body = inside(np.abs(g.y - y) - 0.26, 0.02)
        tail = np.clip(1 - (y - g.y) / 1.1, 0, 1) ** 2 * (g.y < y) * 0.6
        rgb += (far * np.maximum(body, tail) * power)[:, None] * c["brass"]
        if land > 0:
            front = 2.6 * (1 - np.exp(-land / 0.7))
            crumbs = 0.35 + 0.65 * (g.lane > 0.45)
            for where, way_in, tint in ((st["floor"], 1 - a * side, "ice"), (st["roof"], 1 + a * side, "brass")):
                band = inside(np.abs(way_in - front + 0.5) - 0.5, 0.03)
                rgb += (where * band * crumbs * power * 0.95)[:, None] * c[tint]
    st["throws"] = [t for t in st["throws"] if t[0] < 4]
    rgb *= s.light

    # --- the hero: a weight for every note, down onto the high pan ------------------
    if h.note:
        loose = hung < 0.5
        up = loose and h.pitch > 0.5
        st["grains"] = st["grains"][-4:] + [[0.0, 1 if tip > 0 else -1, st["load"] % 2 * 2 - 1, up, loose]]
    for grain in st["grains"]:
        age, side, other, up, loose = grain
        grain[0] += beats
        if loose:
            side = side if up else -side
            y = (-1.1 + 2.2 * age / 1.2) * (1 if up else -1)
            stop = 1.2
        else:
            rest = 0.92 * tip * side
            stop = 1.0
            y = max(rest, 1.05 - (1.05 - rest) * age * age)
            if age >= stop - beats and age < stop:
                st["flare"][0 if side > 0 else 1] = 1.0
        b = g.x if turned else g.z
        there = st["column"] & (q * side > 0) & (b * other > 0)
        d = g.y - y
        streak = np.clip(1 - np.abs(d) / 0.7, 0, 1) ** 3 * ((d < 0) if up else (d > 0)) * 0.5
        shape = np.maximum(inside(np.abs(d) - 0.13, 0.02), streak)
        fade = np.clip((stop + 0.6 - age) / 0.6, 0, 1)
        light = (there * shape * fade * s.hero_light)[:, None]
        rgb *= 1 - 0.8 * light
        rgb += light * c["weight"]
    st["grains"] = [x for x in st["grains"] if x[0] < 1.8]
