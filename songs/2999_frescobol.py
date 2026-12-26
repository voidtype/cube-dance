"""Frescobol on the wet sand at Ipanema. Two pale wooden bats, one at waist height on each front post, keep
one tangerine ball up between them: it flies round the front of the frame and lands on the beat, a lob over the
top, then a low one under. Every clipped guitar chord stamps a mark where the ball is, so the tune is left hanging
in the air. When the drums roll in the rally doubles, two balls crossing with longer and longer tails, kicks throw
up sand along the front, snares swing the bats the whole height of the posts, and the green sea runs up the sides
with the bass. Every so often the players change ends and rally from floor to roof. At the drop the ball is too
fast to see: it's a solid orange wire strung round the front, humming in lobes that each chord retunes.
For DJ Marky and XRS, "LK (Carolina Carol Bela)"."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Lk (Carolina Carol Bela)", "artist": "Dj Marky & Xrs Featuring Stamina Mc", "bpm": 172.49, "seconds": 133}
SWATCHES = {"ball": "#ff6a00", "wood": "#ffe0a8", "sand": "#d99a3a", "sea": "#00c878"}
KNOBS = {"tail": Knob(1.0, 0.3, 2), "tide": Knob(1.0, 0, 1.5)}
PADS = {"smash": Pad("fire", "wood"), "wire": Pad("hold", "ball")}
M = 1.16
WAY = 4 * M                     # metres from bat to bat, half way round the front
LOBES = (3, 5, 4, 7, 6, 9)


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    front = np.flatnonzero(z > 0.95)
    fx, fy = np.clip(x[front], -M, M), np.clip(y[front], -M, M)
    post = np.abs(x[front]) > 0.95
    # how far round from the left bat to the right one, over the top or along the sand
    ends = np.where(post & (np.abs(y[front]) < 0.95), np.where(fx < 0, np.abs(fy), WAY - np.abs(fy)), 2 * M + fx)
    # the same with the players at the middle of the roof and the middle of the floor
    tall = np.where(np.abs(y[front]) > 0.95, np.where(fy > 0, np.abs(fx), WAY - np.abs(fx)), 2 * M - fy)
    side = np.flatnonzero((np.abs(z) <= 0.95) & (np.abs(x) > 0.95))
    wet = np.flatnonzero((y < -0.95) & (z <= 0.95) | (z < -0.95) & (y < 0.6))
    # the tide comes in from the back: how much sea it takes to reach each light
    reach = np.where(z[wet] < -0.95, 0.25 + 0.5 * (y[wet] + 1.3), 0.25 + 0.75 * (z[wet] + 1.3) / 2.25)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    rough = cube.rng.random(len(cube.runs))[run].astype(np.float32)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "front": front, "x": x[front], "y": y[front],
            "ways": (ends.astype(np.float32), tall.astype(np.float32)), "sides": (y[front] >= 0, x[front] >= 0),
            "floor": np.flatnonzero(y[front] < -0.95), "side": side, "sz": z[side], "stop": y[side] > 0.95,
            "wet": wet, "reach": reach.astype(np.float32), "rough": rough,
            "marks": np.zeros(len(front), np.float32), "v": 0.0, "dir": 1, "over": True, "count": 0, "hits": 9.0,
            "sand": [], "smash": [], "wire": 0.0, "tide": 0.2, "n": 0, "rung": 9.0, "clock": 0.0, "played": 0.0, "end": 0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    move = 0.0 if f.freeze else beats
    alive = min(1.0, 3 * f.energy)
    drive = float(np.clip(s.drive, 0, 1))
    if f.discontinuity:
        st["marks"][:] = 0
        st["sand"].clear()
        st["smash"].clear()
        st["played"] = 0.0
    st["clock"] += move
    st["played"] = st["played"] + beats if drive > 0.5 else st["played"] * np.exp(-beats / 4)
    double = drive > 0.5

    # --- the rally: the ball reaches a bat on the beat ------------------------------------
    st["v"] += move / (1 if double else 2)
    st["count"] += ear.beat
    struck = ear.beat and (double or st["count"] % 2 == 0) or st["v"] > 1.7 or s.drop
    if struck:
        st["dir"], st["v"], st["hits"] = -st["dir"], 0.0, 0.0
        if st["dir"] > 0:
            st["over"] = not st["over"]
        st["end"] = (s.scene // 2) % 2
    st["hits"] += beats
    st["rung"] += beats
    q, upper = st["ways"][st["end"]], st["sides"][st["end"]]
    at = min(st["v"], 1.0) * WAY
    tail = (0.55 + 1.5 * min(1.0, st["played"] / 96)) * k["tail"]
    mine = upper == st["over"]

    wired = f.pad["wire"].held or s.drops > 0 and (s.since < 32 or s.storm > 0.6)
    st["wire"] += (wired - st["wire"]) * (1 - np.exp(-beats / (0.15 if wired else 1.5)))
    wire = st["wire"]

    # --- the sea ----------------------------------------------------------------------------
    calm_tide = 0.42 + 0.14 * np.sin(TAU * st["clock"] / 32)
    goal = (calm_tide * (1 - drive) + (0.35 + 0.75 * ear.rumble) * drive) * k["tide"]
    st["tide"] += (goal - st["tide"]) * (1 - np.exp(-beats / 0.35))
    wet, reach = st["wet"], st["reach"]
    under = st["tide"] - reach - 0.05 * st["rough"][wet]
    shine = (reach * 9 + st["rough"][wet] * 3 - 0.8 * st["clock"]) % 1.0 < 0.34
    rgb[wet] += c["sea"] * ((under > 0) * np.where(shine, 0.75, 0.0) * alive)[:, None]
    rgb[wet] += np.array([0.75, 1.0, 0.9], np.float32) * ((np.abs(under) < 0.045) * alive * 0.9)[:, None]

    # --- the front, painted by itself ----------------------------------------------------------
    front = st["front"]
    x, y = st["x"], st["y"]
    look = np.zeros((len(front), 3), np.float32)
    if ear.kick and drive > 0.3:
        st["sand"].append(0.0)
    st["sand"] = [v + beats for v in st["sand"][-3:] if v < 1.2]
    floor = st["floor"]
    fx = np.abs(x[floor])
    for v in st["sand"]:                       # a kick: sand flying out both ways from the middle
        spray = (fx < 0.18 + 1.5 * v) & (fx > 1.7 * v - 0.25)
        look[floor] += c["sand"] * (spray * (1 - v / 1.2))[:, None]
    # what each chord stamped in the air
    st["marks"] *= np.exp(-beats / 1.6)
    if h.note:
        st["marks"][mine & (np.abs(q - (at if st["dir"] > 0 else WAY - at)) < 0.16)] = 1.0
        if double:
            st["marks"][~mine & (np.abs(q - (WAY - at if st["dir"] > 0 else at)) < 0.16)] = 1.0
        if st["rung"] > 0.9:
            st["n"], st["rung"] = st["n"] + 1, 0.0
    look += c["ball"] * np.where(st["marks"] > 0.15, 0.75 * st["marks"], 0)[:, None] * (1 - wire)
    # the bats
    if ear.snap and drive > 0.3 or f.pad["smash"].pressed:
        st["smash"].append(0.0)
    st["smash"] = [v + beats for v in st["smash"][-3:] if v < 1.0]
    swing = np.exp(-st["hits"] / 0.25)
    away = np.minimum(q, WAY - q)              # from the nearer bat
    here = (q < WAY / 2) == (st["dir"] > 0)    # the one that just hit
    bat = away < 0.24 + 0.22 * swing * here
    hot = np.where(here, 0.55 + 0.45 * swing, 0.55)
    for v in st["smash"]:                      # a snare: both bats swung right through
        blade = np.abs(away - 1.25 * v) < 0.15
        look = np.where(blade[:, None], c["wood"] * (1 - 0.7 * v), look)
    look *= s.light
    # the ball, and the second one when the drums are in
    if wire < 0.9:
        for own, way in ((mine, st["dir"]),) + (((~mine, -st["dir"]),) if double else ()):
            behind = at - (q if way > 0 else WAY - q)
            trail = own & (behind > 0) & (behind < tail)
            glow = np.where(np.abs(behind) < 0.13, 1.0, 0.75 * (1 - behind / tail)) * (1 - wire)
            ball = own & (np.abs(behind) < 0.13)
            look = np.where((trail | ball)[:, None], c["ball"] * glow[:, None], look)
    # --- or, once it's too fast to see, the wire -----------------------------------------------
    if wire > 0.02:
        n = LOBES[(st["n"] + s.drops) % len(LOBES)]
        lobe = np.sin(np.pi * n * q / WAY + 0.35 * np.sin(TAU * st["clock"] / 4))
        lobe = np.where(upper, lobe, -lobe)
        swinging = lobe * (1 if int(st["clock"] * 2) % 2 else -1)
        string = np.where(np.abs(lobe) < 0.30 - 0.15 * ear.thump, 0.0, np.where(swinging > 0, 1.0, 0.32))
        pluck = np.exp(-st["rung"] / 0.3)
        tone = c["ball"] + np.array([0.0, 0.35, 0.25], np.float32) * pluck
        on = (string > 0) & (np.abs(q - WAY / 2) < WAY / 2 * min(1.0, 1.05 * wire))
        look = np.where(on[:, None], tone * (string * wire)[:, None], look)
    look = np.where(bat[:, None], c["wood"] * hot[:, None], look)
    rgb[front] = look * (alive * s.hero_light)

    # --- the players behind, rallying down both sides ---------------------------------------------
    if double or wire > 0.5:
        side, z = st["side"], st["sz"]
        phase = (st["count"] % 2 + min(st["v"], 1.0)) / 2
        to = 1.0 - 2.0 * abs(2 * phase - 1)
        ball = st["stop"] & (np.abs(z - to) < 0.16 + 0.5 * wire)
        rgb[side] += c["ball"] * (ball * 0.85 * alive * s.light * drive)[:, None]
    f.light("smash", c["wood"], 0.3 + 0.7 * ear.crack)
