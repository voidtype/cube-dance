"""Six days adrift. The cube is a boat's frame and the sea is one flat sheet cutting through it:
you only see its hard waterline, tipping from side to side as each kick leans on the hull.

Four ideas. THE SUN: a pale ball that climbs one post, crosses the top and drowns on the far side,
one day every eight bars, from a new side each day, and then it's night. THE TALLY: rust notches
on one post, one more for each day survived, up to six. THE GULLS (the hero): each sung or played
note opens a white pair of wings from a corner, out along the two edges that meet there, and folds
them again. THE WEATHER: slanting rain on the hats, a lighthouse beam at night.

Intro: a thin waterline, sun, first notch, and the swell only slowly wakes. Breakdown: a flat calm, the water sinks low, stars and gulls.
Drop: the boat capsizes. A wall of white foam with one hard side, everything else black, then the sea rolls right over, a full turn in eight beats with everything on
one side of it flooded green, dragging the sun round with it. After that the storm days: heavy
swell, a cross sea (two sheets, lit where they fight), then a maelstrom. When the
sixth day is done all six suns come up at once, strung across the sky, and the tally starts again.
Between choruses the boat drifts by lighthouse: one hard beam turns through the frame and burns orange
where it goes under water. Late in the song a second beam comes the other way. A second drop
rolls the other way as two seas at once, foam where only one of them reaches, and keeps the six suns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "01 - Six Days", "artist": "", "bpm": 175, "seconds": 155}
SWATCHES = {"sun": "#ffd98a", "low": "#ff5a1c", "sea": "#008f78", "foam": "#8dffe0",
            "night": "#1a2a9c", "gull": "#f2f6ff", "rust": "#ff3a0a"}
KNOBS = {"gulls": Knob(1.0, 0, 1.4), "swell": Knob(1.0, 0.2, 2.0), "rain": Knob(0.8, 0, 1.4)}
PADS = {"capsize": Pad("fire", "foam"), "lighthouse": Pad("hold", "sun")}
DAY = 32.0  # beats


def setup(cube):
    at = Place(cube)
    corner = np.asarray(cube.corner_xyz)
    wings = []
    for c in range(8):  # a gull: the two level edges that leave this corner
        idx, along = [], []
        for turn in (4, 1):
            i, a = cube.route(c, c ^ turn)
            idx.append(i), along.append(a)
        wings.append((np.concatenate(idx), np.concatenate(along).astype(np.float32)))
    post = at.post & (at.quarter == 0)
    notch = np.full(cube.n, -1)
    step = (at.up - 0.16) / 0.68 * 6
    ok = post & (step >= 0) & (step < 6) & (step % 1 < 0.6)
    notch[ok] = step[ok].astype(int)
    return {"hero": Hero("lead", 320, 1000), "score": Score(), "at": at, "wings": wings, "notch": notch, "stars": np.flatnonzero(at.grain > 0.975),
            "tops": [c for c in range(8) if corner[c, 1] > 0], "lows": [c for c in range(8) if corner[c, 1] < 0],
            "xyz": cube.xyz.astype(np.float32), "gulls": [], "n": 0, "clock": 0.0, "days": 0,
            "tilt": 0.0, "push": 0.0, "lean": 1.0, "level": -0.35, "roll": 99.0, "way": 1.0,
            "rain": 0.0, "wet": 0.0, "beam": 0.0, "adrift": 0.0, "spray": 9.0, "thump": 0.0, "whirl": 0.0}


def sun_at(phase, side):
    """Up one post, over the top, down the opposite one, in metres. Below the frame at the ends."""
    angle = np.pi * (1.12 - 1.24 * phase)
    c, s = np.cos(angle), np.sin(angle)
    grow = 1.25 / max(abs(c), abs(s), 0.3)  # squared off, so it stays on the frame
    a, y, b = c * grow, s * grow * 1.75 - 0.95, 1.25
    a, b = ((a, b), (b, -a), (-a, -b), (-b, a))[side % 4]
    return a, min(y, 1.25), b


def render(f, rgb):
    st, k, c, g = f.state, f.knob, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    if f.discontinuity:
        st["gulls"].clear()
        st.update(clock=0.0, days=0, roll=99.0, push=0.0, spray=9.0)
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    # Before the first capsize the sea is still asleep and wakes a little with every bar
    drive, storm = s.drive, s.storm * (1.0 if s.drops else float(np.clip((s.opened - 24) / 120, 0, 0.5)))

    # --- time at sea -------------------------------------------------------------
    st["clock"] += beats * (alive > 0.1)
    if s.drop or f.pad["capsize"].pressed:
        st.update(roll=0.0, clock=6.0, days=st["days"] + 1, way=-st["way"])
    if st["clock"] >= DAY:
        st["clock"] -= DAY
        st["days"] += 1
    phase, day = st["clock"] / DAY, st["days"]
    dark = float(np.clip((phase - 0.72) * 12, 0, 1) * np.clip((1.0 - phase) * 12, 0, 1))
    st["roll"] += beats
    st["spray"] += beats
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.45)
    if ear.beat:
        st["lean"] = -st["lean"]
    if ear.snap and drive > 0.4:
        st["spray"] = min(st["spray"], 0.0) if st["spray"] > 0.8 else st["spray"]

    # --- the sea: one tipping sheet ------------------------------------------------
    turning = st["roll"] < 8
    scene = s.scene % 4 if s.drops else -1
    # Between choruses, and every fourth scene of a long one, the water drops and the lighthouse takes over
    away = float(not turning and s.drops > 0 and drive > 0.3 and (storm < 0.72 or scene == 3))
    st["adrift"] += (away - st["adrift"]) * (1 - np.exp(-beats / 1.5))
    adrift = st["adrift"]
    st["push"] += (st["lean"] * (0.12 + 0.62 * storm) * drive - st["push"]) * (1 - np.exp(-beats / 0.5))
    st["tilt"] += beats * 0.19
    goal = (-0.75 if drive < 0.4 else -0.35 + 0.4 * storm - 0.4 * adrift)
    st["level"] += (goal - st["level"]) * (1 - np.exp(-beats / 5))
    roll = (st["push"] + 0.10 * np.sin(st["tilt"])) * k["swell"]
    if turning:
        u = st["roll"] / 8
        roll += st["way"] * 0.5 * (1 - u)  # already heeled over as it hits
        roll += st["way"] * 2 * np.pi * (1 - (1 - u) ** 1.25)  # over fast, then slow to settle
    yaw = 0.35 + day * np.pi / 2
    level = st["level"] * (min(1.0, st["roll"] / 8))
    sea = turned(xyz, yaw=yaw, pitch=0.12 * np.sin(0.7 * st["tilt"]), roll=roll, at=(0, level, 0))
    swell = 0.07 * np.sin(3.2 * sea[:, 0] + 2 * st["tilt"]) * (0.4 + storm)
    sea[:, 1] -= swell
    line = inside(slab(sea, 0.05 + 0.05 * st["thump"] * drive))
    depth = -sea[:, 1]
    # Under the water: only thin glints that slide, except in the capsize
    glint = np.clip(8 * (np.sin(9 * depth + 2.2 * sea[:, 0] - 3 * st["tilt"]) - 0.80), 0, 1)
    under = glint * (depth > 0.1) * np.clip(1 - depth / 1.5, 0, 1) * (0.22 + 0.3 * ear.rumble)
    if turning:
        flood = inside(np.abs(depth - 0.55) - 0.55) * np.clip((8 - st["roll"]) / 2, 0, 1)
        under = np.maximum(under, flood * (0.6 + 0.4 * st["thump"]))
        # The first beats: a wall of foam with one hard side. Later drops: two seas, foam where they disagree
        wall = inside(-depth)
        if s.drops >= 2:
            cross = turned(xyz, yaw=yaw + np.pi / 2, roll=-0.6 * roll, at=(0, level, 0))
            wall = np.abs(wall - inside(cross[:, 1]))
        crash = float(np.clip(1.6 - st["roll"] / 2.5, 0, 1))
        under *= 1 - crash
        rgb += (c["foam"] * 0.75 + c["gull"] * 0.25) * (wall * crash * alive)[:, None]
    elif storm > 0.1:  # in the storm each kick shoves a solid band of water under the line
        deep = 0.2 + 0.16 * storm
        band = inside(np.abs(depth - deep) - deep) * storm * (1 - 0.85 * adrift)
        under = np.maximum(under, band * (0.14 + 0.86 * st["thump"]))
    calm = 1 - 0.45 * dark
    rgb += c["sea"] * (under * alive * calm)[:, None]
    rgb += c["foam"] * (line * alive * calm * (0.65 + 0.35 * st["thump"] * drive))[:, None]
    if scene in (1, 3) and storm > 0.1 and not turning:  # a sea from the other side
        spin = 0.0
        if scene == 3:
            st["whirl"] += beats * np.pi / 8
            spin = st["whirl"]
        other = turned(xyz, yaw=yaw + np.pi / 2 + spin, roll=0.75 if scene == 3 else -1.6 * roll, at=(0, 0.1, 0))
        second = inside(slab(other, 0.05))
        rgb += c["night"] * (second * storm * 1.1)[:, None]
        # between the two sheets the water is squeezed
        pinch = inside(np.maximum(-sea[:, 1], other[:, 1])) * (sea[:, 1] > 0)
        rgb += c["sea"] * (pinch * storm * (0.12 + 0.55 * st["thump"]))[:, None]
    # The snare throws spray up off the waterline
    up = st["spray"]
    if up < 1.2:
        drops = (sea[:, 1] > 0) * np.exp(-np.square((sea[:, 1] - 0.8 * up) / 0.09)) * (g.lane > 0.45)
        rgb += c["foam"] * (drops * (1.2 - up) * drive)[:, None]

    # --- the sun -------------------------------------------------------------------------
    suns = [(phase / 0.74, 1.0)]
    if s.drops and storm > 0.2 and not turning and (s.drops >= 2 or s.scene >= 5 or day % 6 == 0):
        suns = [((phase / 0.74 + j / 6) % 1.0, 0.62) for j in range(6)]  # every day at once
    clear = 1.0 if turning else (sea[:, 1] > 0).astype(np.float32)
    for where, size in suns:
        if where >= 1:
            continue
        spot = np.array(sun_at(where, day), np.float32)
        if turning:  # dragged round with the water
            a = st["way"] * 2 * np.pi * (1 - (1 - st["roll"] / 8) ** 1.25)
            y, x = spot[1], spot[0]
            spot[0], spot[1] = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
            spot = spot * (1.25 / max(np.abs(spot).max(), 0.3))
        gap = ball(xyz - spot, (0.52 + 0.06 * st["thump"] * drive) * size * f.size)
        height = np.clip((spot[1] + 0.6) / 1.5, 0, 1)
        tone = c["low"] + (c["sun"] - c["low"]) * height
        rgb += tone * (inside(gap) * clear * alive * 0.85)[:, None]
        if len(suns) > 1:
            continue
        rgb += c["low"] * (skin(gap - 0.20, 0.035) * clear * alive * 0.5 * size)[:, None]
        wet = np.flatnonzero(line)  # its glitter on the water
        path = line[wet] * np.clip(1 - np.hypot(xyz[wet, 0] - spot[0], xyz[wet, 2] - spot[2]) / 0.8, 0, 1)
        rgb[wet] += tone * (path * alive * 0.8)[:, None]

    # --- night: a few stars and the lighthouse -----------------------------------------------
    night = max(dark, 1 - min(1.0, drive * 2)) * alive
    if night > 0.02:
        few = st["stars"]
        star = (sea[few, 1] > 0.25) * np.square(np.sin(2.1 * st["tilt"] + 60 * g.grain[few]))
        rgb[few] += c["gull"] * (star * night * 0.7)[:, None]
    lamp = max(dark * alive * (day % 2 == 0 or storm > 0.4), adrift * alive, float(f.pad["lighthouse"].held))
    if lamp > 0.02:
        st["beam"] += beats * np.pi / 8 * (-1 if f.reverse else 1)
        a, x, z = st["beam"], xyz[:, 0], xyz[:, 2]  # an upright blade of light from the middle outwards
        shaft = inside(np.abs(np.cos(a) * z - np.sin(a) * x) - 0.32 * (np.cos(a) * x + np.sin(a) * z))
        if adrift > 0.3 and s.scene >= 5:  # a second light answers from the other way round
            a = 2.4 - a
            shaft = np.maximum(shaft, inside(np.abs(np.cos(a) * z - np.sin(a) * x) - 0.22 * (np.cos(a) * x + np.sin(a) * z)))
        sunk = inside(sea[:, 1])  # the beam burns where it goes under
        rgb += c["sun"] * (shaft * (1 - sunk) * lamp * 0.8)[:, None]
        rgb += c["low"] * (shaft * sunk * lamp)[:, None]

    # --- rain, driven sideways, on the hats --------------------------------------------------------
    st["rain"] += beats * 0.55
    st["wet"] += (ear.air * drive * (0.35 + 0.65 * storm) - st["wet"]) * (1 - np.exp(-beats / 0.3))
    if st["wet"] > 0.03 and day % 2 == 1:
        fall = (g.up * 1.3 + 0.35 * g.x + st["rain"] * (0.8 + 0.5 * g.lane) + g.lane * 7) % 1.0
        streak = (fall < 0.09) * (g.lane < 0.6) * (sea[:, 1] > 0)
        rgb += (c["night"] * 0.6 + c["gull"] * 0.4) * (streak * st["wet"] * k["rain"])[:, None]

    # --- the tally ------------------------------------------------------------------------------------
    cut = st["notch"]
    count = day % 6
    marks = (cut >= 0) & (cut <= count)
    rgb[cut >= 0] *= 0.15
    rgb += c["rust"] * (marks * alive * np.where(cut == count, 0.55 + 0.45 * st["thump"], 0.5 if s.drops else 0.22) * (1 - 0.7 * (st["roll"] < 3)))[:, None]

    rgb *= (1 - 0.45 * h.shine) * s.light

    # --- the gulls: each note opens a pair of wings ---------------------------------------------------------
    if h.note:
        st["n"] += 1
        flock = st["lows"] if h.pitch < 0.25 else st["tops"]
        st["gulls"] = st["gulls"][-3:] + [[0.0, flock[(st["n"] * 3) % 4], 0.45 + 0.5 * h.pitch]]
    for i, gull in enumerate(st["gulls"]):
        gull[0] += beats * (0.35 if h.on and i == len(st["gulls"]) - 1 else 1.0)
        age = gull[0]
        if age > 1.8:
            continue
        idx, along = st["wings"][gull[1]]
        reach = gull[2] * np.sin(np.pi * min(1.0, 0.2 + age / 2.2))
        wing = np.clip((reach - along) * 25, 0, 1) * np.clip((along - reach + 0.42) * 12, 0, 1)
        body = np.clip(1 - along / 0.05, 0, 1)
        glow = np.exp(-max(0.0, age - 0.4) / 0.5) * k["gulls"] * alive * s.hero_light
        light = (np.maximum(wing, body) * glow)[:, None]
        rgb[idx] = rgb[idx] * (1 - np.clip(light, 0, 1)) + c["gull"] * light
    st["gulls"] = [x for x in st["gulls"] if x[0] <= 1.8]
    f.light("capsize", c["foam"], 0.3 + 0.7 * st["thump"])
