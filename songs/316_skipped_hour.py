"""A sundial. The frame is warm cream stone, mostly in darkness, with one patch of low sun on it and a soft-edged
blade of shadow down the middle of that patch. Both creep round the dial, too slowly to catch moving. The voice and
keys are the hour marks on the dark side of the dial: every note lights one gold tablet there, hour by hour.

In a drop the kick lights the hour either side of the shadow and the snare the hour beyond. When the drop lands the
shadow skips a whole hour in one tick, trembles, and the hour it leaves behind burns apricot. Every drop the light has
aged one more shade, and from the third the sun comes from both sides, two shadows pointing across the dial.
The dial itself leans over a little more every eight bars, so the hours cut the frame at a new slant.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "02. Lenzman - Ever so Slightly", "artist": "", "bpm": 172, "seconds": 362}
SWATCHES = {"cream": "#ffc474", "apricot": "#ff7420", "rose": "#ff4a34", "ember": "#e0341c",
            "gold": "#ffe9b8", "dusk": "#3a2a78"}
HOUR = np.pi / 6
MARKS = (3, -3, 4, -4, 5, -5, 6, 5, -4, 4, -5, 3)  # where the next note is written, in hours from the shadow
LEANS = (0.55, 1.05, 0.25, 1.40)


def setup(cube):
    return {"hero": Hero("voice", 280, 900), "score": Score(), "xyz": cube.xyz,
            "stone": (0.72 + 0.28 * cube.rng.random(cube.n)).astype(np.float32),
            "time": 0.55, "shown": 0.55, "shake": 0.0, "left": 0.0, "burn": 0.0, "lean": 0.55, "wide": 0.3,
            "scene": 0, "kick": 0.0, "snap": 0.0, "marks": [], "n": 0, "calm": 0.0, "two": 0.0}


def wrap(a):
    return a - 2 * np.pi * np.rint(a / (2 * np.pi))


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, f.dt / q.span
    if f.discontinuity:
        s["marks"].clear()
        s["burn"] = 0.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, length):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / length))

    # The shadow. It creeps, and once in a while it skips an hour.
    s["time"] += 0.010 * beats
    skip = q.drop or (q.drops and q.scene != s["scene"] and q.storm > 0.5)
    s["scene"] = q.scene
    if skip:
        s["left"] = s["time"]
        s["time"] += HOUR
        if q.drop:
            s["calm"], s["wide"] = 0.0, 2 * HOUR + 0.12
        s["burn"], s["shake"] = (1.0 if q.drop else 0.7), 1.0
    ease("shown", s["time"], 0.10)
    s["shake"] *= np.exp(-beats / 0.9)
    s["burn"] *= np.exp(-beats / (7 if q.storm > 0.5 else 3))
    at = s["shown"] + 0.05 * s["shake"] * np.sin(4 * np.pi * min(q.since, 99.0))
    ease("lean", LEANS[(q.scene + q.drops) % 4] if q.drops else 0.55, 10)
    ease("calm", 1.0 - q.drive, 2.0)
    ease("two", 1.0 if q.drops >= 3 else 0.0, 1.0)
    s["kick"] = 1.0 if ear.kick else s["kick"] * np.exp(-beats / 0.8)
    s["snap"] = 1.0 if ear.snap else s["snap"] * np.exp(-beats / 0.8)

    p = turned(s["xyz"], 0.35, s["lean"], 0.0)
    r = np.hypot(p[:, 0], p[:, 2])
    angle = np.arctan2(p[:, 2], p[:, 0])
    off = wrap(angle - at)
    side = np.abs(off)

    # Sunlight: a patch either side of the shadow, cut into hours by hairlines
    storm = q.storm * (1 - s["calm"])
    opened = min(1.0, q.opened / 64)
    ease("wide", 0.30 + 0.75 * opened * (1 - 0.65 * s["calm"]) if storm < 0.5 else 2 * HOUR + 0.12, 1.5)
    folded = np.where(side > np.pi / 2, np.pi - side, side) if s["two"] > 0.5 else side
    wide = s["wide"] * (1 - 0.40 * s["two"])
    sun = np.clip((wide - folded) / 0.05, 0, 1)
    blade = np.clip((np.sin(np.minimum(folded, 1.57)) * r - 0.13) / 0.13, 0, 1)  # soft edges, and straight sides
    near = folded < 0.12 + HOUR * (1 - 0.40 * s["two"])
    line = np.abs(folded - 0.12 - HOUR * (1 - 0.40 * s["two"])) * r > 0.05
    beat = np.where(near, s["kick"], s["snap"])
    still = 0.55 * (1 - 0.35 * s["calm"]) * (0.75 + 0.4 * ear.voice)
    level = still * (1 - storm) + storm * (0.10 + 0.80 * beat)
    old = np.clip(q.drops / 4, 0, 1)
    shade = c["cream"] * (1 - old) + c["apricot"] * old
    far = c["apricot"] * (1 - old) + c["rose"] * old
    lit = sun * blade * line * s["stone"] * (level * alive)
    rgb += np.where(near[:, None], shade, far) * lit[:, None]

    # In a breakdown the other side of the dial has the faintest dusk on its shoulders
    if s["calm"] > 0.05 and q.drops:
        dusk = np.clip((side - 2.2) / 0.5, 0, 1) * (p[:, 1] > 0.6)
        rgb += c["dusk"] * (dusk * 0.30 * s["calm"] * alive)[:, None]

    # The hour the shadow has just left
    if s["burn"] > 0.02:
        gone = wrap(angle - s["left"] - HOUR / 2 + 0.12)
        slab = np.clip((HOUR / 2 - np.abs(gone)) / 0.04, 0, 1)
        if s["two"] > 0.5:
            slab = np.maximum(slab, np.clip((HOUR / 2 - np.abs(wrap(gone + np.pi))) / 0.04, 0, 1))
        hot = c["apricot"] * (1 - 0.6 * old) + c["ember"] * (0.6 * old)
        first = np.exp(-min(q.since, 99.0) / 0.8)
        rgb *= (1 - 0.8 * slab * min(1.0, 2 * s["burn"]))[:, None]
        rgb += (hot + c["gold"] * (0.35 * first)) * (slab * s["burn"] * (1.0 + 0.4 * first) * alive)[:, None]

    rgb *= q.light * (1 - 0.35 * h.shine)

    # --- the hours, one for every note ----------------------------------------------
    if h.note:
        s["n"] += 1
        s["marks"] = s["marks"][-2:] + [[0.0, MARKS[s["n"] % len(MARKS)] * HOUR]]
    for i, one in enumerate(s["marks"]):
        newest = i == len(s["marks"]) - 1
        one[0] += beats * (0.25 if newest and h.on else 1.0)
        glow = np.exp(-one[0] / 1.7)
        if glow < 0.04:
            continue
        way = at + one[1]
        ahead = p[:, 0] * np.float32(np.cos(way)) + p[:, 2] * np.float32(np.sin(way))
        aside = p[:, 2] * np.float32(np.cos(way)) - p[:, 0] * np.float32(np.sin(way))
        k = np.flatnonzero((np.abs(aside) < 0.17 * f.size) & (ahead > 0.3))
        tone = c["gold"] * glow + c["apricot"] * (0.6 * (1 - glow))
        rgb[k] += tone * (1.05 * glow * alive * q.hero_light)
