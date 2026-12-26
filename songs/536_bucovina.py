"""Romanian cross-stitch. A needle of white light sews a red and linen border round the front of the
cube, stitch by stitch, and its thread stays in the cloth behind it. While the drums play the border is
a chart of stepped diamonds that opens one stitch on every kick, and the offbeat fills in the linen half.
The drop yanks the thread: every stitch is dragged into one front corner, squeezed small and bright there,
with a few taut white threads left across the bare frame. Each kick pulls again. Every eight bars the
pucker moves to another front corner, and from the second drop two corners pull against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bucovina", "artist": "Drop Department/SuitStatic", "bpm": 125.0, "seconds": 214}
SWATCHES = {"red": "#f00018", "linen": "#fff0d8", "needle": "#ffffff"}
KNOBS = {"thread": Knob(1.0, 0.3, 1.5), "pull": Knob(1.0, 0.0, 2.0)}
PADS = {"yank": Pad("fire", "linen")}
CELL = 0.15  # metres in one stitch


def setup(cube):
    g = Place(cube)
    q = np.abs(np.floor(cube.xyz / CELL + 0.5)).astype(np.int16)
    # Each stitch is a small x: the place inside its cell, along the edge and across it
    part = cube.xyz / CELL + 0.5
    part = np.abs(part - np.floor(part) - 0.5)
    order = np.sort(part, axis=1)
    cross = np.clip(1.25 - 5.0 * np.abs(order[:, 2] - order[:, 1]), 0.12, 1).astype(np.float32)
    # Once round the frame as seen from the front, 0 to 4, a corner at each whole number
    x, y = g.x, g.y
    m = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    u, v = x / m, y / m
    lap = np.where(v >= 0.9999, (u + 1) / 2, np.where(u >= 0.9999, 1 + (1 - v) / 2,
                   np.where(v <= -0.9999, 2 + (1 - u) / 2, 3 + (v + 1) / 2))) % 4
    front = g.z > 0.7
    return {
        "hero": Hero("lead", 380, 1000), "score": Score(), "at": g,
        "chart": (q[:, 0] + q[:, 1] + q[:, 2]).astype(np.int16), "cross": cross,
        "lap": lap.astype(np.float32), "front": front,
        "weight": np.where(front, 1.0, 0.4).astype(np.float32),
        "taut": (g.run % 5 == 0).astype(np.float32),  # a few whole strips, the threads left tight
        "gaps": g.gaps[:, [7, 1, 3, 5]].astype(np.float32),  # the four front corners
        "sewn": np.zeros(cube.n, np.float32), "needle": 0.0, "goal": 0.0, "step": 0,
        "tug": 0.0, "slide": 0.0, "fill": 0.0, "shine": 0.0,
    }


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["sewn"][:] = 0
        st["tug"] = st["fill"] = 0.0
    if s.drop or f.pad["yank"].pressed:
        st["tug"] = 1.6
        st["sewn"][:] = 0
    if ear.beat:
        st["step"] += 1
        st["tug"] = max(st["tug"], 1.0)
        st["goal"] += 0.25
    if ear.snap:
        st["fill"] = 1.0
    st["tug"] *= np.exp(-beats / 0.55)
    st["fill"] *= np.exp(-beats / 0.45)
    drive, storm, tug = s.drive, s.storm, st["tug"]
    weight, cross = st["weight"], st["cross"]
    build = 0.30 + 0.70 * min(1.0, s.togo / 12) ** 1.3 if s.togo < 12 else 1.0

    # --- the needle walks on and jumps ahead on each note, sewing as it goes
    if h.note:
        st["goal"] += 0.34
        st["shine"] = 1.0
    st["shine"] *= np.exp(-beats / 0.7)
    st["goal"] += 0.16 * beats
    was = st["needle"]
    st["needle"] += (st["goal"] - was) * (1 - np.exp(-dt / 0.06))
    went = st["needle"] - was
    st["sewn"] *= np.exp(-beats / 14)
    behind = (st["needle"] - st["lap"]) % 4  # edges since the needle passed here
    other = (behind + 2) % 4                 # a second needle, always across the face
    st["sewn"][(behind < went + 0.05) | (other < went + 0.05)] = 1.0

    # --- the cloth: a stepped diamond chart that opens one stitch a kick
    cloth = (1 - storm) * alive * build
    if cloth > 0.01:
        row = (st["chart"] - st["step"]) % 6
        red, pale = row < 2, row == 3
        seam = st["sewn"] * (0.4 + 0.4 * (1 - drive)) + drive * (0.45 + 0.9 * ear.thump)
        rgb += c["red"] * (red * cross * weight * seam * cloth * k["thread"])[:, None]
        rgb += c["linen"] * (pale * cross * weight * cloth * k["thread"]
                             * (0.30 * st["sewn"] + 0.85 * drive * st["fill"]))[:, None]

    # --- the pucker: all of it is dragged into a front corner
    if storm > 0.01:
        one = s.scene % 4
        d = st["gaps"][:, one]
        if s.drops >= 2:
            d = np.minimum(d, st["gaps"][:, one ^ 1])  # across the front from it
        st["slide"] += beats * 1.0 + (2.2 * beats * tug * k["pull"])
        # stitches are small near the corner and long far away, and every pull squeezes them
        squeeze = np.sqrt(d) * (15.0 + 3.0 * tug * k["pull"])
        row = np.floor(squeeze + st["slide"]).astype(np.int32) % 4
        reach = 0.72 + 0.50 * tug + 0.12 * ear.rumble
        body = np.clip((reach - d) * 6, 0, 1)
        knot = np.clip(1.25 - d / 0.34, 0, 1)
        amp = storm * alive * k["thread"] * (0.62 + 0.38 * ear.thump)
        rgb += c["red"] * ((row < 2) * body * np.maximum(cross, 0.45) * amp * 1.15)[:, None]
        rgb += c["linen"] * ((row == 2) * body * cross * amp * (0.35 + 0.85 * st["fill"]))[:, None]
        rgb += c["linen"] * (knot * (row != 3) * storm * alive * (0.35 + 0.65 * min(1.0, tug)))[:, None]
        # the taut threads hum with the bass across what was left bare
        rgb += c["linen"] * (st["taut"] * (1 - body) * weight * storm * alive
                             * (0.10 + 0.5 * min(1.0, tug)))[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- last, the needle and its thread, always on the front
    thread = 0.55 + 0.9 * (1 - drive)
    for gap, size in ((behind, 1.0), (other, 0.8 if drive > 0.5 or storm > 0.3 else 0.0)):
        if not size:
            continue
        tail = np.clip(1 - gap / thread, 0, 1)
        point = np.maximum(gap < 0.10, gap > 3.94)
        on = st["front"] * size * alive * s.hero_light
        rgb += c["red"] * (tail * on * (0.45 + 0.35 * st["shine"]) * (1 - 0.5 * storm))[:, None]
        rgb += c["needle"] * (point * on * (0.75 + 0.6 * st["shine"]))[:, None]
        rgb += c["needle"] * ((gap < 0.42) * on * st["shine"] * 0.75)[:, None]
    f.light("yank", c["linen"], 0.2 + 0.8 * min(1.0, tug))
