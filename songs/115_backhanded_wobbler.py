"""A lime jelly on a plate, backhanded from behind. The bass is the wobble: each growl enters at the
back square and is carried forwards through the block by a delay, so the jelly's domed slices fatten, bunch
up and lean from back to front, the top swaying further than the bottom because it's stuck to a plate.

The hand: a white-hot bar swipes across the back square on each snare and leaves a raspberry print.
Intro: one edge of jelly, then a diagonal pair, twitching when poked. Breakdown: the jelly comes off
its plate and floats as one soft bubble, only its skin showing where it cuts the frame. Drop: the slap
lands on the back, and the jelly appears behind the shock as it crosses, squashed up against the
front, then springs back. The scenes swap between slices, a bubble squashing flat and fat, and two
opposite edges in antiphase. From the second drop it has been slapped in half: a lime half and a
raspberry half that wobble against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Backhanded Wobbler", "artist": "Waeys", "bpm": 174, "seconds": 237}
SWATCHES = {"lime": "#76ff00", "deep": "#00a81c", "print": "#ff0848", "hand": "#fff0d8", "cold": "#2a22ff"}
KEEP = 160  # frames of wobble remembered


def setup(cube):
    p = Place(cube)
    x, y, z = p.x, p.y, p.z
    rail = (np.abs(x) > 0.82) & (np.abs(y) > 0.82)  # the four edges that run from back to front
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": p, "xyz": cube.xyz.astype(np.float32),
            "d": (z + 1) / 2, "sway": 0.25 + 0.75 * p.up, "back": z < -0.82, "rail": rail,
            "pair": rail & (x * y > 0), "one": rail & (x > 0) & (y > 0),
            "clock": 0.0, "pos": 0.0, "vel": 0.0, "when": np.arange(-KEEP, 0) * 0.05,
            "wob": np.zeros(KEEP), "loud": np.zeros(KEEP), "open": np.zeros(KEEP),
            "swipe": 9.0, "way": 1, "mark": 0.0, "float": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["wob"][:] = q["loud"][:] = 0
        q["pos"] = q["vel"] = q["mark"] = 0.0
        q["swipe"] = 9.0
    alive = min(1.0, 7 * f.energy)
    x, y, d = g.x, g.y, q["d"]

    # --- the wobble: a spring at the back, shoved by the bass, remembered for the rest of the block
    if h.note:
        q["vel"] += 3.2
    if s.drop:
        q["vel"] += 7.0
    steps = max(1, int(np.ceil(beats / 0.03)))
    for _ in range(steps):
        push = 14 * (h.level - 0.45) * alive
        q["vel"] += (push - 26 * q["pos"] - 2.4 * q["vel"]) * beats / steps
        q["pos"] += q["vel"] * beats / steps
    q["pos"] = float(np.clip(q["pos"], -1.2, 1.2))
    q["clock"] += beats
    if beats > 0:
        for name, v in (("when", q["clock"]), ("wob", q["pos"]), ("loud", h.level * alive), ("open", h.pitch)):
            q[name][:-1] = q[name][1:]
            q[name][-1] = v

    halves = s.drops >= 2
    late = 1.4 * d + 0.15 * g.up
    if halves:
        late = late + 0.5 * (x > 0)  # the right half gets it half a beat later
    then = q["clock"] - late
    wob = np.interp(then, q["when"], q["wob"])
    loud = np.interp(then, q["when"], q["loud"])
    opened = np.interp(then, q["when"], q["open"])
    if halves:
        wob = np.where(x > 0, -wob, wob)

    scene = int(s.scene) % 4 if s.storm > 0.3 else 0
    if halves:
        scene = ((0, 2, 1, 0) if s.drops % 2 == 0 else (1, 0, 2, 0))[scene]
    else:
        scene = (0, 1, 0, 2)[scene]
    calm = float(np.clip((0.55 - s.drive) * 3, 0, 1)) if s.opened >= 8 else 0.0
    playing = 1 - calm

    # --- the jelly
    slam = np.exp(-s.since / 2.5) * np.cos(np.pi * s.since / 2) if s.since < 16 else 0.0
    act = 3 if s.drops or s.storm > 0.6 else min(3, s.opened // 32)
    body = np.zeros(f.cube.n, np.float32)
    if playing > 0.01:
        if scene == 1:  # a bubble that squashes flat and swells sideways, keeping its volume
            flat = np.exp(-0.42 * wob - 0.5 * slam)
            r = 1.72
            gap = np.sqrt((q["xyz"][:, 0]**2 + q["xyz"][:, 1]**2) * flat + (q["xyz"][:, 2] - 0.25 * q["pos"])**2 / flat**2) - r
            body = skin(gap, 0.05 + 0.09 * loud)
        else:
            count, throw = (3, 0.30) if scene == 2 else (4, 0.24)
            place = d - throw * wob * q["sway"] - (0.20 + 0.16 * wob) * (2 - x * x - y * y) - 0.55 * slam * d * q["sway"]
            tooth = np.abs((place * count) % 1.0 - 0.5) * 2 / count  # 0 in the middle of a slice
            body = inside(tooth - (0.020 + 0.055 * loud) * (4 / count), 0.02)
            if scene == 2:
                body = body * q["pair"]
        if act < 3:
            body = body * (q["one"] if act == 0 else q["pair"] if act == 1 else q["rail"])
        if s.since < 1.6:  # nothing in front of the shock yet
            body = body * (d < s.since / 1.4)
    bare = 0.45 if act < 3 else 0.10  # a lone edge is lit even between pokes
    heat = np.clip(loud * (0.35 + 0.9 * opened), 0, 1)
    light = body * playing * alive * (bare + 0.95 * loud)
    tone = c["deep"] + (c["lime"] - c["deep"]) * np.clip(1.6 * heat, 0, 1)[:, None]
    if halves:
        tone = np.where((x > 0)[:, None], c["print"], tone)
    rgb += tone * light[:, None]

    # --- the floating bubble of the breakdown, skin only
    q["float"] += beats
    if calm > 0.01:
        t = q["float"]
        drift = np.array([0.45 * np.sin(t / 7), 0.35 * np.sin(t / 5), 0.45 * np.cos(t / 9)], np.float32)
        soft = 1 + 0.10 * np.sin(t / 2.5) + 0.12 * q["pos"]
        o = q["xyz"] - drift
        gap = np.sqrt((o[:, 0]**2 + o[:, 1]**2) / soft + o[:, 2]**2 * soft**2) - 1.75
        rgb += c["cold"] * (skin(gap, 0.13) * calm * alive * 0.75)[:, None]
        rgb += c["lime"] * (skin(gap - 0.10, 0.06) * calm * alive * (0.35 + 0.5 * h.level))[:, None]
        # the hand draws itself on the back as the build rises
        rgb += c["print"] * (q["back"] * (np.abs(x) > 1 - ear.lift) * ear.lift * calm * alive * 0.8)[:, None]
    rgb *= s.light

    # --- the hand
    if ear.snap and q["swipe"] > 0.7 and s.drive > 0.4 or s.drop:
        q["swipe"], q["way"], q["mark"] = 0.0, -q["way"], 1.0
    q["swipe"] += beats
    q["mark"] *= np.exp(-beats / 0.55)
    if q["swipe"] < 3:
        reach = -1.25 + 2.5 * q["swipe"] / 0.45  # crosses in under half a beat
        lane = x * q["way"] + 0.25 * y
        palm = q["back"] * (np.abs(lane - reach) < 0.20)
        stung = q["back"] * (lane < reach) * q["mark"]
        rgb *= (1 - 0.8 * q["back"] * q["mark"])[:, None]
        rgb += (c["print"] * (0.75 * stung)[:, None] + c["hand"] * (1.0 * palm)[:, None]) * (alive * s.hero_light)
    if s.since < 1.6:  # the shock of the slap runs forwards
        front = np.abs(d - s.since / 1.4) < 0.055
        rgb += c["hand"] * (front * alive)[:, None]
