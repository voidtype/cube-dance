"""Polarised light going through sugar. One upright white blade enters at the back of the cube and
crosses a tube of syrup to the crowd, slice by slice. Sugar turns light, and turns each colour by
a different amount, so by the front the white has fanned out into straw, amber, violet and sea blue.

More bass is thicker syrup and a wider fan. Kicks run down the tube as a bulge, the snare makes the
fan shiver, and each lead note is a thin white needle across the front at its own angle. Before a
drop the fan shuts to one blade. On it the mirror-image sugar goes in: every slice swings back
through white and winds the other way, too far, then shivers into place.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Spiralled (Original Mix)", "artist": "Mohican Sun", "bpm": 174.0, "seconds": 239}
SWATCHES = {"straw": "#ffc52e", "amber": "#ff5a08", "violet": "#8a1cff", "sea": "#0060ff", "white": "#f2f6ff"}
SLICES = 11
TURNS = (("straw", 0.45), ("amber", 0.80), ("violet", 1.20), ("sea", 1.65))  # how far sugar turns each


def setup(cube):
    g = Place(cube)
    deep = np.clip((g.z + 1) / 2, 0, 1)
    return {"hero": Hero("lead", 280, 800), "score": Score(), "at": g,
            "slice": np.minimum((deep * SLICES).astype(int), SLICES - 1),
            "far": (np.arange(SLICES) / (SLICES - 1)).astype(np.float32),
            "x": g.x.astype(np.float32), "y": g.y.astype(np.float32), "front": g.z > 0.70,
            "twist": 0.3, "speed": 0.0, "chain": np.full(SLICES, 0.3), "hand": 1.0, "scene": -1,
            "syrup": 0.0, "bulges": [], "shake": 0.0, "clock": 0.0, "spin": 0.0, "needle": 0.0, "shown": 0.0,
            "fall": 0.0, "wide": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["bulges"].clear()
        st.update(twist=0.3, speed=0.0, scene=-1, shake=0.0, spin=0.0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["clock"] += way * beats
    drive = s.drive

    # --- the sugar ------------------------------------------------------------------
    if s.drop or (s.scene != st["scene"] and drive > 0.5):  # the other hand is poured in
        if st["scene"] >= 0 or s.drop:
            st["hand"] = -st["hand"]
            st["speed"] += 0.5 * st["hand"]
        st["scene"] = s.scene
    poured = 1.0 if s.drops else 0.35 + 0.65 * min(1.0, s.opened / 72)  # the tube fills through the intro
    st["syrup"] += (drive * poured * (0.55 + 0.45 * ear.rumble) - st["syrup"]) * (1 - np.exp(-beats / 0.7))
    thick = st["syrup"]
    closing = float(np.clip((s.togo - 0.5) / 15, 0, 1)) if s.togo < 15.5 else 1.0  # shuts over the last four bars
    fresh = np.exp(-s.since / 28)
    slow = 0.18 * np.sin(st["clock"] * 2 * np.pi / 16)
    goal = st["hand"] * (0.42 + 0.95 * thick + slow * (0.4 + thick) + 0.25 * fresh) * closing
    if h.note:
        st["speed"] += 0.10 * st["hand"]
        st["needle"] = np.pi * (h.pitch - 0.5)
    for _ in range(2):  # a stiff spring, so it overshoots
        step = min(beats, 0.5) / 2
        st["speed"] += (5.0 * (goal - st["twist"]) - 1.1 * st["speed"]) * step
        st["twist"] += st["speed"] * step
    chain = st["chain"]
    chain[0] = st["twist"]
    follow = 1 - np.exp(-beats / 0.09)
    for i in range(1, SLICES):  # each slice takes its turn from the one behind
        chain[i] += (chain[i - 1] - chain[i]) * follow
    if ear.snap:
        st["shake"] = 1.0
    st["shake"] *= np.exp(-beats / 0.45)
    shiver = 0.13 * st["shake"] * np.sin(st["clock"] * 2 * np.pi * 2.5) * drive

    # From the third scene the light going in turns as well
    turning = drive > 0.5 and s.scene % 4 >= 2
    if turning:
        st["spin"] += st["hand"] * way * beats * np.pi / 16
    else:
        st["spin"] -= np.sin(2 * st["spin"]) * 0.5 * (1 - np.exp(-beats / 2))  # settles upright

    # --- kicks run down the tube -----------------------------------------------------------
    if ear.kick:
        st["bulges"] = st["bulges"][-3:] + [-0.05]
    swell = np.zeros(SLICES, np.float32)
    for i, at in enumerate(st["bulges"]):
        st["bulges"][i] = at + beats / 0.9
        swell += np.clip(1.6 - np.abs(st["far"] - at) * 6, 0, 1)
    swell = np.minimum(swell, 1) * (0.3 + 0.7 * drive)

    # --- the blades ------------------------------------------------------------------------
    st["wide"] += (0.055 + 0.115 * thick + 0.09 * fresh - st["wide"]) * (1 - np.exp(-beats / 0.6))
    half = (st["wide"] * (0.45 + 0.55 * closing) + 0.07 * swell).astype(np.float32) * f.size
    level = ((0.55 + 0.25 * drive + 0.35 * swell) * alive).astype(np.float32)
    level *= 0.55 + 0.45 * st["far"]  # nearest the crowd is clearest
    where, x, y = st["slice"], st["x"], st["y"]
    both = drive > 0.5 and s.scene % 4 == 3  # left and right sugar at once
    for name, much in TURNS:
        lean = st["spin"] + chain * much * st["far"] + shiver * st["far"] * much
        gap = np.abs(x * np.cos(lean).astype(np.float32)[where] - y * np.sin(lean).astype(np.float32)[where])
        if both:
            lean = st["spin"] - chain * much * st["far"]
            gap = np.minimum(gap, 0.025 + np.abs(x * np.cos(lean).astype(np.float32)[where]
                                              - y * np.sin(lean).astype(np.float32)[where]))
        lit = np.clip((half[where] - gap) * 40, 0, 1) * level[where]
        rgb += c[name] * lit[:, None]
    # Undissolved sugar, sinking while it's quiet
    st["fall"] += way * beats * 0.05
    quiet = 1 - drive
    if quiet > 0.05:
        speck = ((g.y * 0.5 + st["fall"] + g.lane) % 0.5 < 0.018) * (g.lane < 0.6)
        rgb += c["straw"] * (speck * 0.55 * quiet * alive * (0.5 + 0.5 * ear.air))[:, None]
    rgb *= s.light

    # --- the needle ----------------------------------------------------------------------------
    st["shown"] += (h.on - st["shown"]) * (1 - np.exp(-beats / (0.08 if h.on else 0.7)))
    if st["shown"] > 0.03:
        n = st["needle"]
        gap = np.abs(x * np.float32(np.cos(n)) - y * np.float32(np.sin(n)))
        rgb *= 1 - 0.25 * st["shown"]
        rgb += c["white"] * (np.clip((0.045 - gap) * 60, 0, 1) * st["front"]
                             * (1.1 * st["shown"] * alive * s.hero_light))[:, None]
