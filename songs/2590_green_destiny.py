"""A stolen sword that won't hold still.

One long blade of celadon lies slantwise through black, hilt low on one front post and tip high on the other. Each
note flicks it: a shiver runs from hilt to tip, it bows into an S and sings itself straight, while dark ink figures
step along the flat and hardly bend it. Snares send a glint racing up both sides of the frame to the tip.
Before the drop it turns edge-on, down to a hair. Then it's drawn right across the cube: one slice at an angle, and
the ink-blue top of the frame slides a hand's width off the green bottom. Every snare is a new cut at a new
angle; later two cuts at once push the middle out, and the second time round the sword itself whirls through.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Green Destiny", "artist": "Fred V & Grafix", "bpm": 174, "seconds": 313}
SWATCHES = {"celadon": "#86d943", "jade": "#1f7a12", "ink": "#2b35e8", "steel": "#f3ffcf"}
CUTS = (0.42, -0.30, 0.80, -0.68, 0.12)  # the angles it's cut at, in turn


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "at": Place(cube), "x": x, "y": y,
            "depth": np.where(z > 0.95, 1.0, np.where(z < -0.95, 0.30, 0.10)).astype(np.float32),
            "age": np.array([9.0, 9.0]), "sign": np.array([1.0, -1.0]), "flick": 0, "glint": 9.0, "walk": 0.0, "sway": 0.0,
            "cut": 0, "stroke": 9.0, "slid": 1.0, "step": 0.0, "step_to": 0.0, "whirl": 0.0, "steps": 0.0}


def render(f, rgb):
    st, c, hero = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, x, y, depth = s.ear, f.dt / s.span, st["x"], st["y"], st["depth"]
    if f.discontinuity:
        st["age"][:] = 9.0
        st["glint"] = st["stroke"] = 9.0
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1))
    brace = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0
    act = s.scene % 4
    st["age"] += beats
    st["glint"] += beats
    st["stroke"] += beats
    st["sway"] += beats
    if hero.note and st["age"].min() > 0.4:
        k = st["flick"] % 2
        st["age"][k], st["sign"][k] = 0.0, -st["sign"][1 - k]
        st["flick"] += 1
    if ear.kick:
        st["steps"] += 1.0  # the ink figures take a step
    st["walk"] += (st["steps"] - st["walk"]) * (1 - np.exp(-beats / 0.12))
    if ear.snap:
        st["glint"] = 0.0

    def bow(l):
        """How far the blade is bent out of true at each place along it, in metres."""
        out = np.zeros_like(l)
        for age, sign in zip(st["age"], st["sign"]):
            if age < 5:
                packet = np.exp(-np.square((l + 1.9 - 3.4 * age) / 0.55)) * 0.42
                ring = 0.34 * np.sin(1.75 * l) * np.exp(-age / 1.5) * np.cos(2 * np.pi * 0.9 * age)
                out += sign * (packet * np.sin(4.5 * l) + ring * min(1.0, 2 * age))
        return out

    sword = 1 - storm
    whirling = storm > 0.02 and act == (2 if s.drops < 2 else 0)
    if sword > 0.02 or whirling:
        # --- the blade ------------------------------------------------------------------------------------
        st["whirl"] += beats * (0.55 + 0.8 * ear.thump) if whirling else 0.0
        a = 0.785 + 0.34 * np.sin(st["sway"] * 0.20 + 0.5 * np.sin(st["walk"] * 0.8)) * (1 - brace) + (st["whirl"] if whirling else 0.0)
        ca, sa = np.cos(a), np.sin(a)
        l = x * ca + y * sa
        n = y * ca - x * sa - bow(l) * (1 - 0.8 * brace)
        half = (0.36 + 0.10 * ear.thump * s.drive) * (1 - 0.88 * brace)
        flat = (np.abs(n) < half).astype(np.float32)
        edge = (np.abs(np.abs(n) - half) < 0.045).astype(np.float32)
        figures = (np.sin((l - 0.32 * st["walk"]) * 6.0) > 0.45) * (n > -0.6 * half) * (1 - brace)
        shine = max(sword, float(whirling) * storm)
        body = flat * (1 - 0.94 * figures) * (0.42 + 0.40 * hero.level + 0.15 * ear.voice)
        rgb += np.outer(body * depth * shine * alive, c["celadon"])
        rgb += np.outer(edge * depth * shine * alive * (0.35 + 0.65 * hero.shine), c["steel"])
        # the shadow it throws: the same blade the other way up, moving against it
        if not whirling:
            m = y * ca + x * sa + 0.6 * bow(-l)
            shade = (np.abs(m) < 0.24 + 0.14 * ear.thump) * (1 - flat) * (0.25 + 0.75 * s.drive) * (1 - brace)
            rgb += np.outer(shade * depth * sword * alive * (0.40 + 0.45 * ear.rumble), c["jade"])
        else:  # in the storm a second blade whirls crosswise to it
            cross = (np.abs(l - 0.5 * bow(n)) < half) * (1 - flat)
            rgb += np.outer(cross * depth * storm * alive * (0.60 + 0.40 * ear.thump), c["ink"])
        # --- the glint, racing up both sides of the frame to the tip ---------------------------------------
        if st["glint"] < 1.2 and not whirling:
            head = -1.95 + 3.9 * st["glint"]
            gl = np.clip(1 - (head - l) / 0.75, 0, 1) * (l < head)
            rgb += np.outer(gl * (depth > 0.5) * sword * alive * (0.25 + 0.75 * s.drive) * (1 - brace), c["steel"])

    if storm > 0.02 and not whirling:
        # --- the cut ---------------------------------------------------------------------------------------
        if s.drop or ear.snap and st["stroke"] > 0.8:
            st["cut"] = 0 if s.drop else st["cut"] + 1
            st["stroke"], st["slid"] = 0.0, 0.0
        if ear.kick:
            st["step_to"] += 0.36
        st["step"] += (st["step_to"] - st["step"]) * (1 - np.exp(-beats / 0.10))
        st["slid"] += (1 - st["slid"]) * (1 - np.exp(-beats / 0.30)) if st["stroke"] > 0.12 else 0.0
        a = CUTS[st["cut"] % 5]
        ca, sa = np.cos(a), np.sin(a)
        l = x * ca + y * sa
        n = y * ca - x * sa - 0.45 * bow(l)
        two = act in (1, 3)
        way = 1 if st["cut"] % 2 else -1
        slip = 0.62 * st["slid"]
        if two:  # the middle is pushed out between two cuts
            top = (np.abs(n) < 0.62).astype(np.float32)
            gap = np.abs(np.abs(n) - 0.62)
        else:
            top = (n > 0).astype(np.float32)
            gap = np.abs(n)
        open_ = 0.03 + 0.09 * st["slid"]
        solid = (gap > open_).astype(np.float32)
        # the grain of the thing being cut runs aslant, so you can see how far the halves have slipped
        grain = l + 0.5 * n + way * (slip * top) + 0.5 * st["step"]
        bars = (np.mod(grain, 1.24) < 0.62 + 0.16 * hero.level).astype(np.float32)
        light = solid * bars * depth * storm * alive * (0.62 + 0.38 * ear.thump)
        rgb += np.outer(light * (1 - top), c["celadon"])
        rgb += np.outer(light * top, c["ink"])
        # the stroke itself: a white-hot line that runs along the cut, then hangs on both lips
        run = np.clip((-2.0 + 13.0 * st["stroke"] - l * way) * 6, 0, 1)
        lip = (np.abs(gap - open_ - 0.05) < 0.06) * run
        rgb += np.outer(lip * depth * storm * alive * (0.35 + 0.65 * np.exp(-st["stroke"] / 0.5)), c["steel"])
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
