"""A lift from a manta. One lemon dot of a hitchhiker swims hard along the floor of a dark sea and gets nowhere.
Then a vast black diamond slides over from behind: you see it as a hole in the blue, with a hard white belly
underneath, and its wingtips curl up and down the two front posts. The dot clamps on under one wing and from then
on goes wherever that wing goes. Every kick is a stroke of water pushed down off the belly, every clap is light
breaking on the surface above, and at each new part the whole animal rolls right over, dot and all.
When the bass stops it sinks out of sight at once and leaves the dot in a dim sea. On the very kick that brings
the bass back it's there again, belly wide open, and the whole sea tears past while it rolls.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Take Me", "artist": "R蹻躍", "bpm": 124.0, "seconds": 241}
SWATCHES = {"deep": "#02206e", "sea": "#0560c8", "foam": "#28d2ff", "belly": "#f2f6ff", "lemon": "#ffe600"}


def setup(cube):
    g = Place(cube)
    return {
        "call": Hero("stab", 300, 1500), "score": Score(), "at": g,
        "front": np.flatnonzero(g.z > 0.72), "roof": g.y > 0.72,
        "reach": np.where(g.z > 0.72, 1.0, np.where(g.z > 0, 0.6, 0.22)),
        "flap": 0.0, "stream": 0.0, "here": 0.0, "roll": 0.0, "rolling": 0.0, "scene": 0, "push": [], "swim": 0.0,
        "clap": 0.0, "ride": 0.0, "spot": np.array([0.0, -0.93]), "wake": [], "bank": 0.0,
        "mean": 0.0, "now": 0.0, "full": 0.02, "since": 999.0, "burst": 0.0, "hush": 0.0, "gone": False, "way": 1,
    }


def wing(across, flap, size):
    """Height of the wing this far out from the spine. The tips lag behind the shoulders."""
    out = np.abs(across)
    return size * np.sin(flap - 1.25 * out) * out ** 1.4


def bass_back(f, m, beats):
    """True on the first heavy kick after the bass has been away. Needs no steady beat first."""
    dt, wave = f.dt, f.audio.wave
    low = f.audio.bass * 0.3
    if wave is not None and len(wave) >= 32:
        c = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
        low = float(np.sqrt(np.square((c[12:] - c[:-12]) / 12).mean()))
    m["since"] += beats
    # Far above the last seconds, and as heavy as the beat before. The song's first beat isn't a return.
    hit = m["since"] > 20 and low > 6 * max(m["mean"], 0.03) and 1.2 * m["full"] < low < 5 * m["full"]
    m["mean"] += (low - m["mean"]) * (1 - np.exp(-dt / 1.6))
    m["now"] += (low - m["now"]) * (1 - np.exp(-dt / 0.35))
    m["full"] = max(m["mean"], m["full"] * np.exp(-dt / 300), 0.02)
    gone = m["gone"] = m["now"] < (0.62 if m["gone"] else 0.38) * m["full"]
    m["hush"] += (gone - m["hush"]) * (1 - np.exp(-beats / (0.7 if gone else 0.15)))
    m["burst"] *= np.exp(-beats / 7)
    if hit:
        m["since"], m["burst"], m["hush"], m["now"], m["gone"] = 0.0, 1.0, 0.0, m["full"], False
    return hit


def render(f, rgb):
    m, c = f.state, f.colour
    g, call = m["at"], m["call"]
    s = m["score"].follow(f, call)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["push"].clear(), m["wake"].clear()
        m.update(rolling=0.0, mean=0.0, now=0.0, full=0.02, since=999.0, burst=0.0, hush=0.0, gone=False)
    alive = min(1.0, 3.5 * f.energy)
    back = bass_back(f, m, beats)
    late = s.drop and m["since"] < 20 and not back     # the same drop, noticed again
    s.drop = back or s.drop and not late
    if s.drop and not back:
        m["since"], m["burst"] = 0.0, 1.0
    burst, hush = m["burst"], m["hush"]
    drive = s.drive
    if m["since"] < 16:
        drive = max(drive, min(1.0, 2 * m["now"] / m["full"]))

    # The manta comes when the beat does, and glides off again without it
    goal = float(np.clip((drive - 0.25) / 0.35, 0, 1)) * (hush < 0.5)
    m["here"] += (goal - m["here"]) * (1 - np.exp(-beats / (2.5 if goal > m["here"] else 6.0 - 4.8 * hush)))
    if s.drop:
        m["here"] = 1.0
    here = m["here"]
    if s.drop or s.scene != m["scene"] and here > 0.5 and not late and m["since"] > 8:
        m["rolling"] = 1.0
        m["way"] = 1 if s.scene % 2 == 0 else -1
    m["scene"] = s.scene
    part = s.scene % 4
    m["flap"] += 2 * np.pi * beats / (4.0 - 1.6 * drive)
    if m["rolling"] > 0:                      # once right over, in two bars
        m["rolling"] = max(0.0, m["rolling"] - beats / 8)
        v = 1 - m["rolling"]
        m["roll"] = m["way"] * 2 * np.pi * v * v * (3 - 2 * v)
    else:
        m["roll"] = 0.0
    lean = (0.55 if part in (1, 3) else 0.18) * np.sin(m["flap"] / 4)
    m["bank"] += (lean - m["bank"]) * (1 - np.exp(-beats / 1.0))
    turn = m["roll"] + m["bank"]

    # --- the sea: broken light sliding back past us -------------------------------
    m["stream"] += beats * (0.05 + 0.30 * drive + 0.35 * (m["rolling"] > 0) + 0.5 * burst)
    st = 2 * np.pi * m["stream"]
    ripple = np.sin(3.1 * g.z + 2.3 * g.x + st) + np.sin(4.3 * g.y - 2.7 * g.x + 1.3 * st) + np.sin(3.7 * g.x + 2.1 * g.z - 0.6 * st)
    net = np.clip((0.75 + 0.55 * burst - np.abs(ripple)) / 0.12, 0, 1) * m["reach"]
    sea = net * (0.24 + 0.26 * ear.rumble) * (0.45 + 0.55 * drive) * (1 + 0.7 * burst) * (1 - 0.35 * hush) * alive
    rgb += c["sea"] * sea[:, None]
    rgb += c["deep"] * (alive * 0.10 * (g.y < 0.2))[:, None]
    m["clap"] = 1.0 if ear.snap else m["clap"] * np.exp(-beats / 0.40)
    spark = m["roof"] * np.clip(1 - np.abs(ripple - 0.4) / 1.1, 0, 1) * m["clap"] * (0.25 + 0.65 * drive)
    rgb += c["foam"] * (spark * alive)[:, None]

    # --- the manta ------------------------------------------------------------------
    size = 0.62 + 0.18 * drive
    if here > 0.02:
        cs, sn = np.cos(turn), np.sin(turn)
        across, over = g.x * cs + g.y * sn, g.y * cs - g.x * sn
        nose = -2.6 + 3.25 * here                      # slides in from the back
        body = np.clip((1.06 - np.abs(across) / 1.75 - np.abs(g.z - nose) / 1.75) / 0.05, 0, 1)
        under = over - wing(across, m["flap"], size) - 0.08      # above the skin is positive
        thick = 0.50 + 0.30 * ear.rumble + 0.55 * burst
        rgb *= (1 - 0.97 * body * (under > 0) * (under < 0.75))[:, None]
        white = body * (under <= 0) * np.clip((thick + under) / 0.10, 0, 1) * (1 + 0.45 * np.maximum(under, -1) / thick)
        rgb *= (1 - 0.9 * np.minimum(1, 1.5 * white))[:, None]
        rgb += c["belly"] * (white * (0.72 + 0.38 * ear.thump) * here * alive)[:, None]
        if ear.beat and drive > 0.4:
            m["push"] = m["push"][-2:] + [0.0]
        for i, age in enumerate(m["push"]):           # water off the wing
            m["push"][i] = age = age + beats
            bar = np.clip(1 - np.abs(under + 0.60 + 0.85 * age) / (0.18 + 0.14 * burst), 0, 1) * np.exp(-age / 1.1)
            rgb += c["foam"] * (bar * here * alive * (0.35 + 0.65 * (g.z > 0)))[:, None]
        m["push"] = [age for age in m["push"] if age < 2.5]

    rgb *= s.light

    # --- the hitchhiker ----------------------------------------------------------------
    m["swim"] += beats
    alone = np.array([0.42 * np.sin(m["swim"] / 5.0) + 0.10 * np.sin(np.pi * m["swim"]), -0.93])
    out = turn + np.arctan2(float(wing(np.array(1.0), m["flap"], size)) - 0.16, 1.0)
    ray = np.array([np.cos(out), np.sin(out)])
    held = ray / np.abs(ray).max() * 0.93
    m["ride"] += (float(here > 0.7) - m["ride"]) * (1 - np.exp(-beats / 0.5))
    spot = alone + (held - alone) * m["ride"]
    m["spot"] = spot if f.dt <= 0 else m["spot"] + (spot - m["spot"]) * (1 - np.exp(-beats / 0.12))
    m["wake"] = [w for w in m["wake"] if w[0] < 0.75]
    for w in m["wake"]:
        w[0] += beats
    if not m["wake"] or m["wake"][-1][0] > 0.16:
        m["wake"].append([0.0, m["spot"].copy()])
    idx = m["front"]
    x, y = g.x[idx], g.y[idx]
    shine = np.zeros(len(idx), np.float32)
    for age, at in m["wake"]:
        gap = (x - at[0]) ** 2 + (y - at[1]) ** 2
        r = 0.20 * (1 - age / 2.2)
        shine = np.maximum(shine, (gap < r * r) * 0.55 * np.exp(-age / 0.35))
    r = (0.21 + 0.07 * call.level) * f.size
    gap = np.sqrt((x - m["spot"][0]) ** 2 + (y - m["spot"][1]) ** 2)
    shine = np.maximum(shine, np.clip((r - gap) / 0.03, 0, 1) * (0.9 + 0.3 * call.level))
    rgb[idx] *= (1 - np.minimum(shine, 1))[:, None]
    rgb[idx] += c["lemon"] * (shine * alive * s.hero_light)[:, None]
