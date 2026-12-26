"""A dinner plate sent out of orbit: one silver disc with a lime lip tumbles end over end through the empty
cube, lit only where the frame cuts it, and throws a long violet shadow behind it. When the beat drops away
gravity turns to syrup: the plate goes gold, sags, nearly stops, and every word of the sample runs down a post
like honey. The breakbeat smashes it into six wedges that spin on their own, and later the pieces glue
themselves back together, or fly as a stack of three broken saucers.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5727783_Out_Of_Space_Original_Mix", "artist": "", "bpm": 147.08, "seconds": 301}
SWATCHES = {"silver": "#dfe6f2", "lime": "#9dff00", "gold": "#ffa310", "honey": "#ff6a00", "shadow": "#4a12c8"}
KNOBS = {"tumble": Knob(1.0, 0.2, 2.0), "thickness": Knob(1.0, 0.5, 2.0)}
PADS = {"smash": Pad("fire", "lime"), "syrup": Pad("hold", "gold")}
TAU = 2 * np.pi
SIX = np.arange(6) * TAU / 6
WAY = np.array([1, -1, 1, 1, -1, -1.0])  # which way each wedge spins
PACE = np.array([1.0, 0.7, 1.3, 0.8, 1.15, 0.6])


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": g,
            "p": np.array(cube.xyz, np.float32), "pt": np.ascontiguousarray(cube.xyz.T, np.float32),
            "posts": [np.flatnonzero((g.quarter == q) & (np.minimum(np.abs(g.x), np.abs(g.z)) > 0.8)) for q in range(4)],
            "row": np.arange(cube.n), "turn": 0.6, "yaw": 0.4, "own": 0.0, "spin": np.zeros(6), "broken": 0.0, "apart": 0.0, "stack": 0.0,
            "lamp": 0.85, "syrup": 0.0, "shown": 0.0, "hit": 0.0, "drips": np.full(4, 9.0), "size": np.ones(4), "next": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    if f.discontinuity:
        st["drips"][:] = 9.0
        st["hit"] = 0.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-dt / s.span / (up if to > st[name] else down or up)))
        return st[name]

    alive = min(1.0, 4 * f.energy)
    going = s.drive > 0.5
    begun = s.opened >= 8 or s.drops > 0
    syrup = ease("syrup", 1.0 if f.pad["syrup"].held or begun and s.calm > 2 else 0.0, 2.0, 0.4)
    shown = ease("shown", 1.0 if s.drops else min(1.0, s.opened / 32), 4.0)
    if s.drop or f.pad["smash"].pressed:
        st["hit"] = 1.0
    st["hit"] *= np.exp(-dt / s.span / 1.2)
    # In the thick of it: smashed, glued, a stack of saucers, smashed the other way
    act = (s.scene + max(0, s.drops - 1)) % 4 if s.drops else -1
    loose = going and act in (0, 3) or st["hit"] > 0.1
    broken = ease("broken", 1.0 if loose else 0.0, 0.15, 1.0)
    ease("apart", (0.42 if act == 0 else 0.15) if loose else 0.0, 0.2, 1.0)
    stack = ease("stack", 1.0 if going and act == 2 else 0.0, 0.5)

    # --- the tumble: a shove from every kick, hardly any of it in syrup
    slow = 1 - 0.86 * syrup
    st["turn"] += beats * f.knob["tumble"] * slow * TAU * (0.075 + 0.085 * ear.thump * going)
    st["yaw"] += beats * slow * 0.09
    st["own"] += beats * slow * (0.12 + 0.35 * (act == 1))
    st["spin"] += beats * WAY * PACE * TAU * (0.07 + 0.30 * ear.crack) * broken
    if not loose:  # a glued plate is flat again: unwind to the nearest half turn
        st["spin"] += (np.round(st["spin"] / np.pi) * np.pi - st["spin"]) * (1 - np.exp(-dt / s.span / 0.5))
    a, th = st["yaw"], st["turn"]
    A = np.array([np.cos(a), 0, np.sin(a)])
    B = np.cos(th) * np.array([-np.sin(a), 0, np.cos(a)]) + np.array([0, np.sin(th), 0])
    N = np.cross(A, B)
    centre = np.array([0.35 * np.sin(th * 0.31), 0.25 * np.sin(th * 0.23) - 0.45 * syrup, 0.35 * np.cos(th * 0.27)])

    # --- the six wedges. Whole, they are the plate
    phi = SIX + st["own"]
    R = np.outer(np.cos(phi), A) + np.outer(np.sin(phi), B)
    T = np.outer(-np.sin(phi), A) + np.outer(np.cos(phi), B)
    cs, sn = np.cos(st["spin"])[:, None], np.sin(st["spin"])[:, None]
    side, face = T * cs + N * sn, N * cs - T * sn
    move = centre + st["apart"] * R + stack * 0.75 * ((np.arange(6) % 3) - 1)[:, None] * N
    axes = np.concatenate((R, side, face)).astype(np.float32)
    q = axes @ st["pt"] - (axes * np.tile(move, (3, 1))).sum(axis=1).astype(np.float32)[:, None]
    out, across, flat = q[:6], np.abs(q[6:12]), q[12:]
    if syrup > 0.02:  # it sags at the rim
        flat = flat + np.float32(0.10 * syrup) * out * out * np.float32(np.sign(N[1]) or 1)
    half = f.knob["thickness"] * f.size * (0.13 + 0.07 * going + 0.06 * ear.thump * going + 0.10 * broken + 0.30 * st["hit"])
    # Hard sides. A smashed wedge is narrower, so there is dark between the pieces
    d = np.maximum(np.abs(flat) - np.float32(half), across - np.float32(0.60 - 0.07 * broken) * out - np.float32(0.02))
    piece = np.clip(0.5 - d * np.float32(25), 0, 1)
    if act == 1 and going:  # glued: every other wedge is polished, and they swap on the beat
        piece = piece * np.where((np.arange(6) + ear.beats) % 2, 1.0, 0.25).astype(np.float32)[:, None]
    best = piece.argmax(axis=0)
    row = st["row"]
    bright, reach = piece[best, row], out[best, row]
    lip = np.clip((reach - 1.98) / 0.05, 0, 1)
    if broken > 0.5:  # broken pieces: lime edges on some, silver on others
        lip = np.maximum(lip, np.array([1, 0, 0, 1, 0, 0], np.float32)[best])

    # --- the shadow, thrown away from a lamp that circles once in 64 beats
    st["lamp"] += beats * slow * TAU / 64
    lamp = np.array([0.78 * np.cos(st["lamp"]), -0.62, 0.78 * np.sin(st["lamp"])])
    lean = float(lamp @ N)
    lean = np.sign(lean or 1) * max(0.18, abs(lean))
    p = st["p"] - centre.astype(np.float32)
    far = (p @ N.astype(np.float32)) / np.float32(lean)
    foot = p - far[:, None] * lamp.astype(np.float32)
    near = np.square(foot).sum(axis=1)
    shade = np.clip((0.80 - near) / 0.06, 0, 1) * (far > 0.35)
    rgb += (shade * (0.45 * shown * alive * (1 - 0.4 * broken)))[:, None].astype(np.float32) * c["shadow"]

    metal = c["silver"] * (1 - syrup) + c["gold"] * syrup
    rim = c["lime"] * (1 - 0.75 * syrup) + c["gold"] * 0.75 * syrup
    body = bright * (1 - lip) * (0.15 + 0.85 * shown)
    power = alive * (0.72 + 0.28 * max(ear.thump, st["hit"])) * (1 - 0.35 * syrup)
    rgb += (body * power)[:, None].astype(np.float32) * metal
    rgb += (bright * lip * power)[:, None].astype(np.float32) * rim
    rgb *= s.light

    # --- the sample, running down the posts
    st["drips"] += abs(beats) * 0.16 * (1 + 4 * (1 - syrup))
    if h.note and syrup > 0.3:
        k = st["next"]
        if st["drips"][k] > 0.35:
            st["drips"][k], st["size"][k] = 0.0, 0.6 + 0.4 * h.level
        st["next"] = (k + (1 if st["next"] % 2 else 3)) % 4 if s.scene % 2 else (k + 1) % 4
    if syrup > 0.05:
        for k, there in enumerate(st["posts"]):
            head = st["drips"][k]
            if head > 1.6:
                continue
            below = 1.05 - g.up[there] - head * 1.05  # above the bead is positive once it has passed
            up = -below
            bead = np.clip((0.075 * st["size"][k] - np.abs(up)) / 0.015, 0, 1)
            string = np.clip(1 - up / 0.45, 0, 1) * (up > 0) * 0.45
            glow = syrup * s.hero_light * (0.65 + 0.35 * h.level)
            rgb[there] += (bead * glow)[:, None].astype(np.float32) * c["gold"]
            rgb[there] += (string * glow)[:, None].astype(np.float32) * c["honey"]
