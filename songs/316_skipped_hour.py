"""A sundial. One solid patch of gold sun lies on the near corner of the frame, the whole post and the rails either side,
and a wide hard-edged blade of night-blue shadow stands in it. The shadow creeps along the near face, too slowly to
catch moving. The voice and keys are the hour marks: every note strikes one short white tick on a clock face drawn round
the front of the cube, hour by hour.

At the drop the shadow skips: in one beat it jumps a whole side round the cube, and the face it was hiding is left
blazing apricot for eight bars. Then it ticks back and starts to creep again, a third of a side at a time. Every drop the
light has aged a shade, apricot, orange, then red, and from the third the sun has two shadows in it.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "02. Lenzman - Ever so Slightly", "artist": "", "bpm": 172, "seconds": 362}
SWATCHES = {"sun": "#ffae2e", "apricot": "#ff6a16", "red": "#ff2410", "white": "#fff6e6", "night": "#1622b8"}
HALF = 0.20  # half the shadow's width, in sides of the cube
START, STEP = -0.80, 0.30  # where on the near face it starts from, counted from the near post, and how far it ticks
MARKS = (0, 1, 2, 4, 5, 7, 8, 10, 11, 0, 9, 3)  # the order the hours are struck in
HOLD = 32  # beats a blaze lasts


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T
    # The way round the cube from the near front post: -1 to 0 is the near face, 0 to 1 the right side
    way = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                    [(x - 1) / 2, (1 - z) / 2, 1 + (1 - x) / 2], -2 + (z + 1) / 2)
    front = np.flatnonzero(z > 0.70)
    hour = np.arctan2(x[front], y[front]) / (2 * np.pi) * 12 % 12
    reach = np.hypot(x[front], y[front])
    ticks = []
    for k in range(12):
        aside = np.abs((hour - k + 6) % 12 - 6) * reach * 0.52
        ticks.append(front[aside < (0.10 if k % 3 else 0.14)])
    return {"hero": Hero("voice", 280, 900), "score": Score(), "way": way.astype(np.float32), "y": y.astype(np.float32),
            "near": np.where(z > 0.70, 1.0, 0.0).astype(np.float32), "ticks": ticks,
            "stone": (0.80 + 0.20 * cube.rng.random(cube.n)).astype(np.float32),
            "at": START, "shown": START, "blaze": 99.0, "side": 1, "shake": 0.0, "wide": 0.55, "lean": 0.10,
            "scene": 0, "kick": 0.0, "marks": [], "n": 0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    if f.discontinuity:
        s["marks"].clear()
        s.update(at=START, shown=START, blaze=99.0, scene=0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, length):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / length))

    # --- the shadow. It creeps, ticks on every eight bars, and at a drop it skips a whole side
    s["blaze"] += beats
    tick = q.scene != s["scene"]
    s["scene"] = q.scene
    again = tick and q.storm > 0.85 and q.scene % 3 == 2  # a long chorus skips again
    if q.drop or again:
        s["side"] = 1 if q.drops % 2 else -1
        s["at"], s["blaze"], s["shake"] = min(-0.35, max(-0.65, s["shown"])) + s["side"], 0.0, 1.0
    elif s["blaze"] - beats < HOLD <= s["blaze"]:  # back on the near face
        s["at"], s["shake"] = START, 0.6
    elif s["blaze"] > HOLD:
        s["at"] += 0.004 * beats
        if tick:
            s["at"], s["shake"] = s["at"] + STEP, 0.6
        if s["at"] > -0.15:
            s["at"] = START
    ease("shown", s["at"], 0.32)
    s["shake"] *= np.exp(-beats / 0.9)
    s["kick"] = 1.0 if ear.kick else s["kick"] * np.exp(-beats / 0.8)
    ease("lean", (0.10, -0.10, 0.16, -0.16)[(q.scene + q.drops) % 4], 6)
    blazing = s["blaze"] < HOLD
    calm = q.drive < 0.5
    hush = 0.45 if q.togo < 4 else 1.0  # the light goes thin in the last bar

    way, near = s["way"], s["near"]
    lean = np.float32(s["lean"] + 0.05 * s["shake"] * np.sin(4 * np.pi * min(q.since, 99.0)))
    line = way + lean * s["y"]
    gap = np.abs((line - np.float32(s["shown"]) + 2) % 4 - 2)
    if q.drops >= 3 and not blazing:  # and the other one, round the corner
        gap = np.minimum(gap, np.abs((line + np.float32(s["shown"]) + 2) % 4 - 2))
    shade = gap < HALF

    # --- the patch of sun: the near post and the rails either side, a little wider every eight bars
    ease("wide", 0.60 if calm else 0.68 + 0.28 * min(1.0, q.opened / 96), 3)
    off = np.abs(way)
    sun = (off < s["wide"]) & ((way < 0) | (off < 0.24))
    if blazing:  # the sun goes where the shadow went
        sun = np.abs((way - 0.5 * (s["side"] * 2 - 1) + 2) % 4 - 2) < 0.5
    level = (0.46 + 0.16 * s["kick"] * q.drive) * alive * hush
    rgb += c["sun"] * (sun * ~shade * s["stone"] * np.float32(level))[:, None]
    rgb += c["night"] * (sun * shade * (gap < HALF - 0.03) * np.float32(0.34 * alive * hush))[:, None]

    # --- the face the shadow has just left
    if blazing:
        old = min(1.0, (q.drops - 1) / 3) if q.drops else 0.0
        hot = c["apricot"] * (1 - old) + c["red"] * old
        t = s["blaze"]
        first = np.exp(-t / 1.2)
        # It's uncovered as the shadow goes over it, and goes on breathing with the kick
        bare = near * ~shade
        breath = (0.86 + 0.14 * s["kick"]) * (1 - 0.25 * t / HOLD) * alive
        rgb *= (1 - bare)[:, None]
        rgb += (hot + c["sun"] * (0.22 * first)) * (bare * s["stone"] * np.float32(1.12 * breath))[:, None]
        # and a paler hour goes slowly across it, where the blade used to creep
        ghost = np.abs(line - np.float32(-1.1 + 1.2 * (t % 16) / 16)) < 0.07
        rgb += c["sun"] * (ghost * bare * np.float32(0.40 * alive))[:, None]
    rgb *= q.light

    # --- the hours, one short white tick for every note
    if h.note:
        s["n"] += 1
        s["marks"] = s["marks"][-2:] + [[0.0, MARKS[s["n"] % len(MARKS)]]]
    for i, one in enumerate(s["marks"]):
        one[0] += beats * (0.3 if i == len(s["marks"]) - 1 and h.on else 1.0)
        glow = np.exp(-one[0] / 1.5)
        if glow > 0.05:
            k = s["ticks"][one[1]]
            rgb[k] = rgb[k] * (1 - glow) + c["white"] * (1.1 * glow * alive * q.hero_light)
