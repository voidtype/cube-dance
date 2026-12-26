"""A gold cup with a green serpent round its stem. The rim is the top ring, breathing faintly, and
the bowl hangs from it down the posts; the emerald coil climbs a turn at a time from the floor and
squeezes on every kick, with the bass swelling its body and fangs striking down the front on the snare.

On the drop the head comes over the front rim to drink: the cup goes out, and its gold runs down
the whole length of the snake in gulps. On the second drop a gold snake winds the other way and they
cross on the front posts. On the third the cup is swallowed: thicker, faster, gold with a green belly.
Before a drop the coil pulls itself thin and tight and the cup gutters.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Serpent Grail", "artist": "Ekcle", "bpm": 118.0, "seconds": 319}
SWATCHES = {"gold": "#ffa510", "emerald": "#00d050", "lime": "#a8ff20", "fang": "#fff2cc"}


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    m = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-3)
    # Once round the cube is 0 to 1, from the middle of the front, to the right
    a = np.where(z >= m - 1e-4, x / m / 8, np.where(x >= m - 1e-4, 0.25 - z / m / 8,
                 np.where(z <= -m + 1e-4, 0.5 - x / m / 8, 0.75 + z / m / 8))) % 1.0
    front = z > 0.8
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": at, "a": a.astype(np.float32),
            "y": at.up.astype(np.float32), "front": front, "rim": at.up > 0.9, "rim32": (at.up > 0.9).astype(np.float32),
            "lip": front & (at.up > 0.9), "bowl": at.post & (at.up <= 0.9) & (at.up > 0.6), "x": x.astype(np.float32),
            "scales": ((at.up * 13 + a * 26) % 1.0 < 0.60).astype(np.float32) * 0.35 + 0.65,
            "frontpost": front & (np.abs(x) > 0.8),
            "climb": 0.0, "step": 0.0, "grown": 0.15, "swell": 0.0, "gulps": [], "strike": 9.0,
            "beats": 0.0, "head": 0.0, "headto": 0.5, "side": 1, "way": 1.0, "wide": 0.3, "drink": 0.0}


def coil(y, a, turns, phase, width):
    """A band wound round the cube. Gives its brightness, hard-sided, and how near the spine."""
    off = np.abs((y * turns - a + phase) % 1.0 - 0.5)
    return np.clip((width / 2 - off) / 0.018 + 0.5, 0, 1), 1 - np.clip(off / (width / 2 + 1e-3), 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, y, a = st["hero"], st["y"], st["a"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["gulps"], st["grown"], st["strike"], st["step"] = [], 0.15, 9.0, 0.0
    alive = min(1.0, 3 * f.energy)
    st["beats"] += beats
    storm, drive = float(s.storm), float(s.drive)
    # 0 while it climbs, then one look per drop. Mixed in late, the deck says which one it is.
    past = f.track.elapsed / max(f.track.duration, 1) if f.track and f.track.elapsed and f.track.duration else 0.0
    act = min(max(s.drops, 1 + (past > 0.5) + (past > 0.7)), 3) if s.drops and s.since < 90 else 0
    act = act if storm > 0.4 else 0
    st["drink"] += ((act > 0) - st["drink"]) * (1 - np.exp(-beats / (0.15 if act else 2.0)))
    drink = float(st["drink"])
    tight = float(np.clip((9 - s.togo) / 7, 0, 1)) if s.since > 4 else 0.0

    # --- the coil moves: a slow crawl, and a hard squeeze on every kick
    if s.drop:
        st["gulps"], st["way"], st["grown"] = [0.0], -st["way"], 1.0
    if ear.kick or ear.beat and drive > 0.5:
        st["step"] += 0.17 + 0.10 * drink
        st["side"] = -st["side"]
        st["headto"] = 0.55 * st["side"]
        if act:
            st["gulps"] = st["gulps"][-4:] + [0.0]
    if ear.snap and drive > 0.35:
        st["strike"] = 0.0
    go = st["step"] * (1 - np.exp(-beats / 0.16))
    st["step"] -= go
    crawl = 0.03 + 0.05 * drive + 0.05 * drink
    st["climb"] = (st["climb"] + (go + crawl * beats) * (-1 if s.scene % 2 else 1) * st["way"]) % 1.0
    full = 1.0 if drive > 0.5 else 0.78
    st["grown"] += np.clip(full - st["grown"], -0.05 * beats, 0.022 * beats if drive < 0.5 else 0.12 * beats)
    st["swell"] += ((h.level if h.on else 0.25 * h.level) - st["swell"]) * (1 - np.exp(-beats / 0.12))
    swell = float(st["swell"])
    st["strike"] += beats
    st["gulps"] = [g + 0.42 * beats for g in st["gulps"] if g < 1.3]
    st["head"] += (st["headto"] - st["head"]) * (1 - np.exp(-beats / 0.2))

    # --- the serpent. Each colour gets one layer of brightness, mixed at the end
    ink = {k: np.zeros(len(y), np.float32) for k in ("gold", "emerald", "lime", "fang")}
    turns = (2.0, 2.4, 1.6, 2.8)[act]
    goal = 0.15 + 0.06 * drive + 0.08 * swell + (0.0, 0.19, 0.03, 0.24)[act]
    goal = goal * (1 - 0.62 * tight)
    st["wide"] += (goal - st["wide"]) * (1 - np.exp(-beats / 0.12))
    wide = float(st["wide"])
    body, spine = coil(y, a, turns, float(st["climb"]), wide)
    scales = st["scales"]
    body *= np.clip((float(st["grown"]) - y) / 0.02 + 0.5, 0, 1) * scales
    power = float((0.5 + 0.25 * drive + 0.35 * swell) * alive * (1 - 0.35 * tight))
    main, belly = ("gold", "emerald") if act == 3 else ("emerald", "lime")
    ridge = body * (spine > 0.6)
    ink[main] += body * power
    ink[main] -= ridge * (0.6 * power)
    ink[belly] += ridge * float((0.45 * power + 0.5 * ear.thump * drive) * (1 - tight))
    ink[main] += ridge * float(0.6 * power * tight)
    if act == 2:  # the second snake, gold, winds against the first
        other, _ = coil(y, -a, turns, 0.25 - float(st["climb"]), wide)
        other *= scales
        ink["gold"] += other * (1 - body) * power
        ink["fang"] += other * body * float(0.3 + 0.6 * ear.thump)

    # --- the gold runs down inside it, one gulp a beat
    if drink > 0.05:
        gulp = np.zeros_like(y)
        for g in st["gulps"]:
            np.maximum(gulp, np.clip(1.4 - np.abs(y - (1.05 - g)) / 0.09, 0, 1), out=gulp)
        gulp *= body * drink
        for k in ("emerald", "lime", "gold"):
            ink[k] *= 1 - gulp
        ink["emerald" if act == 3 else "gold"] += gulp

    # --- the cup: two arcs of light swim round its rim, over a bowl that sinks with the bass
    cup = float((1 - drink) * alive * (1 - 0.8 * tight))
    if cup > 0.02:
        breath = 0.5 + 0.5 * np.sin(st["beats"] * np.pi / 8)
        arc = st["rim"] & ((2 * a + float(st["beats"]) / 32) % 1.0 < 0.36 + 0.10 * swell)
        keep = 1 - st["rim32"] * (1 - drink)
        ink["emerald"] *= keep
        ink["lime"] *= keep
        ink["gold"] += arc * float(cup * (0.35 + 0.15 * breath + 0.4 * ear.thump * drive))
        bowl = st["bowl"] & (y > 0.88 - (0.04 + 0.16 * swell) * (0.3 + 0.7 * drive))
        ink["gold"] += bowl * float(cup * 0.7)

    # --- the head on the front rim, swaying to each kick, jaws parting as the bass opens
    if drink > 0.05:
        far = np.abs(st["x"] - float(st["head"]))
        head = st["lip"] & (far < 0.42 + 0.15 * swell)
        mouth = far < 0.05 + 0.16 * swell
        keep = 1 - st["lip"].astype(np.float32) * (0.95 * drink)
        for k in ink:
            ink[k] *= keep
        ink["gold" if act == 3 else "lime"] += (head & ~mouth) * drink
        ink["fang"] += (head & mouth) * float(drink * 0.8 * (0.3 + 0.7 * ear.crack))
    # --- fangs strike down both front posts on the snare, over the coil
    if st["strike"] < 1.0:
        tip = 1.0 - 0.75 * min(1.0, st["strike"] / 0.28)
        fang = (st["frontpost"] & (y > tip) & (y < tip + 0.30)).astype(np.float32)
        hit = float((1 - st["strike"]) * (0.55 + 0.45 * drink) * (1 - tight))
        keep = 1 - fang * hit
        for k in ink:
            ink[k] *= keep
        ink["fang"] += fang * hit
    rgb += np.stack(list(ink.values()), 1) @ np.stack([c[k] for k in ink]) * np.float32(s.light)
