"""The smallest thing there is: one closed loop of thread, no ends, humming on the front of the
frame. A low note bends it into two bumps, then three, five and seven as the tune climbs, going
from plum to jade with the count. The drop pulls back: every edge is a string of its own on its
own note, sliding about, and each kick snaps them all to one shape. The snare plucks the big loop
at the top and the pluck runs down both sides to meet at the bottom.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "String Theory", "artist": "Apex", "bpm": 175.0, "seconds": 333}
SWATCHES = {"two": "#a0148c", "three": "#6a2cff", "five": "#1482ff", "seven": "#00e08a", "pluck": "#f2ffe0"}
KNOBS = {"hum": Knob(1.0, 0.2, 2), "thread": Knob(1.0, 0.5, 1.5)}
COUNTS = np.array([2, 3, 5, 7])
FRONT = [0, 1, 2, 10]


def setup(cube):
    g = Place(cube)
    where = np.stack((g.x, g.y, g.z), 1)
    along = where[np.arange(cube.n), np.abs(where).argmin(axis=1)]
    weight = np.full(12, 0.75)
    weight[FRONT] = 1.0
    weight[[4, 5, 6, 8]] = 0.30
    return {"hero": Hero("lead", 290, 1000), "score": Score(), "at": g, "along": along,
            "loop": np.arctan2(g.y, g.x), "down": np.abs(np.arctan2(g.x, g.y)) / np.pi,
            "front": g.z > 0.72, "weight": weight[g.edge], "own": cube.rng.integers(0, 4, 12),
            "phase": cube.rng.random(12) * TAU, "sign": np.where(np.arange(12) % 2, 1.0, -1.0),
            "count": 2.0, "want": 0, "clock": 0.0, "spin": 0.0, "lock": 0.0, "step": 0, "plucks": [], "flare": 0.0}


def render(f, rgb):
    st, g, h = f.state, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["plucks"].clear()
        st.update(lock=0.0, flare=0.0)
    shades = np.stack([f.colour[k] for k in ("two", "three", "five", "seven")])
    pluck = f.colour["pluck"]
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm * s.drive - 0.4) / 0.4, 0, 1))  # an intro never gets there
    soon = float(np.clip(1 - s.togo / 8, 0, 1))
    scene = s.scene % 4 if s.drops else 0
    if s.drops >= 2:
        scene = (scene + 2) % 4

    # The tune chooses how many bumps the loop has
    if h.note:
        st["want"] = int(np.clip(h.pitch * 4.4, 0, 3))
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.8)
    st["count"] += (COUNTS[st["want"]] - st["count"]) * (1 - np.exp(-beats / 0.25))
    if ear.beat:
        st["lock"] = 1.0
        st["step"] += 1
        if st["step"] % 4 == 0:  # the edges are retuned once a bar
            st["own"] = np.roll(st["own"], 1)
    st["lock"] *= np.exp(-beats / 0.55)
    st["clock"] += beats * f.knob["hum"]
    st["spin"] += beats * f.knob["hum"] * (0.10 + 0.32 * storm + 0.25 * ear.rumble * s.drive)
    st["phase"] += beats * st["sign"] * (0.9 + 1.3 * ear.rumble) * (1 - st["lock"])
    lock = st["lock"] * s.drive

    # --- the big loop: hard arcs with the hum trembling at their tips ---
    def arcs(angle, count, wide):
        return np.clip((np.abs(np.cos(0.5 * angle * count)) - 1 + wide) * 9, 0, 1)

    count = st["count"]
    near = int(np.clip(np.searchsorted(COUNTS, count), 1, 3))
    mix = np.clip((count - COUNTS[near - 1]) / (COUNTS[near] - COUNTS[near - 1]), 0, 1)
    tone = shades[near - 1] * (1 - mix) + shades[near] * mix
    wide = (0.42 + 0.16 * h.level + 0.10 * np.sin(TAU * st["clock"] / 4)) * f.knob["thread"] * (1 - 0.7 * soon)
    whole = round(count)  # a loop has no ends, so only whole numbers fit round it
    big = arcs(st["loop"] - st["spin"], whole, wide)
    calm = 1 - storm
    rgb += tone * (big * st["front"] * (0.50 + 0.25 * ear.thump * s.drive) * (0.10 + 0.90 * calm) * alive)[:, None]
    # and its echoes further back, each a little behind, one bump different
    for k, (z, dim) in enumerate(((0.10, 0.45),)):
        ring = np.abs(g.z - z) < 0.20 + 0.10 * ear.rumble
        echo = arcs(st["loop"] + (k + 1) * 0.5 * st["spin"], int(COUNTS[(st["want"] + k + 1) % 4]), 0.6)
        rgb += shades[(st["want"] + k + 1) % 4] * (ring * echo * dim * calm * alive * (1 - soon))[:, None]

    # --- pulled back: every edge is a string ---
    if storm > 0.02:
        common = int(COUNTS[(st["step"] // 4) % 4])
        own = COUNTS[st["own"]]
        bumps = own + (common - own) * lock
        angle = 0.5 * np.pi * st["along"] * bumps[g.edge] + (st["phase"] * (1 - lock))[g.edge]
        duty = (0.19 + 0.10 * ear.rumble + 0.12 * lock) * f.knob["thread"]
        thread = np.clip((np.abs(np.cos(angle)) - 1 + duty) * 9, 0, 1)
        show = st["weight"]
        if scene == 1:  # four strings answer the other eight
            odd = (g.edge + st["step"]) % 3 == 0
            show = show * np.where(odd | st["front"], 1.15, 0.05)
        elif scene == 2:  # three great loops, one behind another, turning against each other
            layer = np.where(g.z > 0.72, 0, np.where(g.z < -0.72, 2, 1))
            turn = st["loop"] + np.array([-3.0, 2.0, -1.0])[layer] * st["spin"]
            thread = np.clip((np.abs(np.cos(0.5 * turn * np.array([common, 5, 3])[layer])) - 1 + duty + 0.1) * 9, 0, 1)
            show = np.where(layer == 1, 0.55, show)
        colours = shades[st["own"]] * (1 - lock) + shades[(st["step"] // 4) % 4] * lock
        lit = thread * show * (0.42 + 0.60 * lock) * storm * (1 - 0.8 * soon)
        rgb += colours[g.edge] * lit[:, None]
        if scene == 3:  # the crossings hum too
            rgb += tone * (g.corner * (g.z > 0) * (0.25 + 0.6 * ear.crack) * storm)[:, None]

    # --- the pluck ---
    if ear.snap and s.drive > 0.3 or s.drop:
        st["plucks"] = st["plucks"][-2:] + [0.0]
    for i, gone in enumerate(st["plucks"]):
        st["plucks"][i] = gone = gone + beats / 1.3
        if gone < 1.15:
            wave = np.clip(2 - np.abs(st["down"] - gone) / 0.032, 0, 1) * (g.z > 0.6)
            rgb += pluck * (wave * s.drive * np.clip((1.15 - gone) * 4, 0, 1))[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the note: the tips of the big loop go white-hot ---
    tips = arcs(st["loop"] - st["spin"], whole, 0.07 + 0.16 * st["flare"]) * (g.z > 0.6)
    hot = tone * 1.0 + pluck * 0.22
    rgb += hot * (tips * (0.25 + 1.0 * st["flare"]) * max(h.shine, 0.4 * calm) * alive * s.hero_light)[:, None]
