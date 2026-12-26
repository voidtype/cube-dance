"""A shrine at the top of a hill, at the end of a day. Mist lies in thin sheets that slide away downhill
and leave one quiet horizon: bars of peach stacked above it and bars of slate blue mirrored under it, a
little lower with each phrase. The singer is the sun, a disc that swells on the horizon with the voice and
is cut dead flat by it. At the drop the horizon tips like a boat's and slowly swings, and flocks of tiny
white wishes lift off it, climb the posts and stay as stars in the top of the frame. The second time there
are two horizons, the view and its reflection, rocking against each other."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The View (feat LSB & Tyler Daley)", "artist": "DRS feat LSB/TYLER DALEY/ENEI", "bpm": 174, "seconds": 395}
SWATCHES = {"peach": "#ff8a4c", "rose": "#ff4a5a", "slate": "#2c5cc8", "mist": "#5a7690", "wish": "#fff8ee"}
SLOTS = 4  # wishes in flight on each strip


def setup(cube):
    g = Place(cube)
    n = len(cube.runs)
    climbs = np.zeros(n, bool)
    turn = np.zeros(n)
    for i, part in enumerate(cube.runs):
        y = cube.xyz[part, 1]
        climbs[i] = np.ptp(y) > 1.0
        mid = cube.xyz[part].mean(axis=0)
        turn[i] = np.arctan2(mid[2], mid[0])
    stars = (g.y > 0.72) & (g.grain > 0.93)
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "at": g, "xyz": cube.xyz.astype(np.float32),
            "climbs": climbs, "turn": turn, "wish": np.full((SLOTS, n), 9.0), "pace": np.ones((SLOTS, n)), "slot": 0,
            "stars": np.flatnonzero(stars), "night": 0.0, "height": 1.12, "tip": 0.0, "clock": 0.0, "sun": 0.0,
            "goal": 0.0, "bearing": 0.8, "two": 0.0, "flock": 0.0, "mist": 1.0, "gleam": 0.0}


def bar(d, low, high, edge=0.012):
    """Hard-sided stripe between two heights."""
    return np.clip((d - low) / edge, 0, 1) * np.clip((high - d) / edge, 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = -1 if f.reverse else 1
    x, y, z = st["xyz"].T
    if f.discontinuity:
        st["wish"][:] = 9.0
    st["clock"] += way * beats
    ease = lambda now, goal, slow: now + (goal - now) * (1 - np.exp(-beats / slow))
    out = s.since < 900 and s.drive > 0.5 and s.storm > 0.45  # the drop's part of the song
    acts = s.opened // 32
    if s.drop:
        st["two_on"] = s.drops % 2 == 0
        st["bearing"] += TAU / 4

    # --- the horizon ---------------------------------------------------------------------
    down = 0.95 - 0.30 * (acts % 6) if not s.drops else 0.55 - 0.35 * (s.scene % 4 if s.since < 900 else 0)
    st["height"] = ease(st["height"], down if not out else (0.0, -0.35, 0.20, -0.15)[s.scene % 4], 7.0 if s.since > 8 else 2.0)
    st["tip"] = ease(st["tip"], (0.70 if out else 0.05), 4.0)
    st["two"] = ease(st["two"], float(out and st.get("two_on", False)), 3.0)
    st["mist"] = ease(st["mist"], 0.15 if out else 1.0, 6.0)
    swing = st["clock"] * TAU / 64
    rock = st["tip"] * (0.75 + 0.25 * np.sin(st["clock"] * TAU / 16))
    lean = np.cos(swing) * x + np.sin(swing) * z
    level = st["height"] + 0.05 * np.sin(st["clock"] * TAU / 24)
    d = y - level - rock * lean
    awake = min(1.0, 0.35 + 1.5 * f.energy)
    st["gleam"] = max(st["gleam"] * np.exp(-beats / 0.6), ear.thump * out)
    # before a drop the day holds its breath: only a thread of the horizon is left
    hush = np.clip((s.togo - 0.5) / 7, 0.0, 1) if s.togo < 8 else 1.0
    st["hush"] = ease(st.get("hush", 1.0), hush, 0.15 if s.since < 2 else 0.6)
    burst = np.exp(-s.since / 3.0)
    wide = (1 + 0.35 * st["gleam"] + 0.7 * out + 1.3 * burst) * (0.35 + 0.65 * st["hush"])
    awake *= 0.45 + 0.55 * st["hush"]
    if st["two"] < 0.98:
        a = 1 - st["two"]
        warm = bar(d, 0.0, 0.17 * wide) + 0.60 * bar(d, 0.17 * wide + 0.08, 0.17 * wide + 0.17) + 0.35 * bar(d, 0.17 * wide + 0.26, 0.17 * wide + 0.31)
        cool = bar(d, -0.15 * wide, -0.03) + 0.55 * bar(d, -0.15 * wide - 0.17, -0.15 * wide - 0.08) + 0.35 * bar(d, -0.15 * wide - 0.31, -0.15 * wide - 0.26)
        rgb += c["peach"] * (warm * awake * a * (0.62 + 0.5 * st["gleam"]))[:, None]
        rgb += c["slate"] * (cool * awake * a * (0.75 + 0.35 * st["gleam"]))[:, None]
    if st["two"] > 0.02:  # the view and its reflection, each with its own colour
        a = st["two"]
        apart = 0.42 + 0.12 * np.sin(st["clock"] * TAU / 32)
        up, under = d - apart, y + apart - level + rock * lean
        rgb += c["peach"] * ((bar(up, 0, 0.20 * wide) + 0.5 * bar(up, 0.20 * wide + 0.09, 0.20 * wide + 0.17)) * a * awake * (0.65 + 0.5 * st["gleam"]))[:, None]
        rgb += c["slate"] * ((bar(under, -0.20 * wide, 0) + 0.5 * bar(under, -0.20 * wide - 0.17, -0.20 * wide - 0.09)) * a * awake * (0.85 + 0.4 * st["gleam"]))[:, None]

    # --- mist sliding off the hill ----------------------------------------------------------
    if st["mist"] > 0.2:
        sheets = np.zeros(len(y), np.float32)
        for k in range(3):
            go = (st["clock"] / 24 + k / 3) % 1.0
            at = 1.35 - 2.7 * go**1.3 + 0.12 * np.sin(TAU * g.around + 2 * k)
            sheets += bar(y - at, -0.07, 0.07, 0.04) * np.sin(np.pi * go)
        rgb += c["mist"] * (0.42 * st["mist"] * awake * sheets)[:, None]

    # --- the wishes ---------------------------------------------------------------------------
    wish = st["wish"]
    st["flock"] -= beats
    if out and (s.drop or (ear.snap or ear.beat) and st["flock"] <= 0):
        st["flock"] = 1.9
        st["slot"] = k = (st["slot"] + 1) % SLOTS
        n = wish.shape[1]
        head = f.cube.rng.random() * TAU  # the flock leaves from one side and the rest follow
        late = (1 - np.cos(st["turn"] - head)) * 0.5
        wish[k] = -late * 2.2 - f.cube.rng.random(n) * 0.8
        if not s.drop:
            wish[k][f.cube.rng.random(n) > 0.7] = 9.0
        st["pace"][k] = 0.75 + 0.5 * f.cube.rng.random(n)
        if s.drop:  # every strip sends up a string of them
            wish[:] = -0.55 * np.arange(SLOTS)[:, None] - 0.5 * f.cube.rng.random((SLOTS, n))
            st["pace"][:] = 1.0 + 0.4 * f.cube.rng.random(n)
    wish += beats
    flying = (wish > 0) & (wish < 6)
    if flying.any():
        for k in range(SLOTS):
            if not flying[k].any():
                continue
            t = wish[k][g.run]
            gone = np.where((t > 0) & (t < 6) & st["climbs"][g.run], t * st["pace"][k][g.run] * 0.52, 99.0)
            e = d - gone
            dot = bar(e, -0.07, 0.07) + 0.30 * bar(e, -0.36, -0.07) * np.clip(1 + (e + 0.07) / 0.29, 0, 1)
            rgb += c["wish"] * (1.25 * dot)[:, None]
    st["night"] = ease(st["night"], float(out), 14.0) if out else ease(st["night"], 0.35 * (s.drops > 0), 10.0)
    if st["night"] > 0.03:
        idx = st["stars"]
        blink = 0.5 + 0.5 * np.sin(TAU * (st["clock"] / 8 + 7 * g.lane[idx] + 13 * g.grain[idx]))
        rgb[idx] += c["wish"] * (0.9 * st["night"] * blink**3)[:, None]

    # --- the sun is the singer ------------------------------------------------------------------
    if h.note:
        st["goal"] = 1.0
    st["goal"] *= np.exp(-beats / 3.0)
    st["sun"] = ease(st["sun"], max(h.shine * (0.45 + 0.55 * h.level), 0.5 * st["goal"]), 0.5)
    if ear.beats % 64 == 63 and ear.beat:
        st["bearing"] += TAU / 4  # it goes down by another post
    st["at_"] = ease(st.get("at_", st["bearing"]), st["bearing"], 6.0)
    sx, sz = 1.62 * np.cos(st["at_"]), 1.62 * np.sin(st["at_"])
    sy = level + rock * (np.cos(swing) * sx + np.sin(swing) * sz) + 0.05
    r = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + (z - sz) ** 2)
    size = 0.25 + 0.85 * st["sun"]
    disc = np.clip((size - r) / 0.02, 0, 1) * np.clip(d / 0.012, 0, 1)
    ripples = np.clip((size - r) / 0.02, 0, 1) * (d < 0) * bar((-d + st["clock"] * 0.08) % 0.19, 0.0, 0.07)
    shine = st["sun"] * min(1.0, 0.35 + 1.5 * f.energy) * (0.25 + 0.75 * st["hush"]) * s.hero_light
    rgb *= (1 - 0.9 * disc * min(1.0, 2 * shine))[:, None]
    core = np.clip(1.4 - r / max(size, 0.1), 0, 1)[:, None]
    rgb += (c["rose"] * (1 - core) + (0.85 * c["peach"] + 0.15 * c["wish"]) * core) * (1.45 * disc * shine)[:, None]
    rgb += c["rose"] * (0.75 * ripples * shine)[:, None]
