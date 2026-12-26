"""A goldbeater at his block. One fat nugget sits on the floor at the front and glows with the voice.
On the claps a cold steel hammer drops down the posts and lands on it, and each blow spreads it:
coin, saucer, tray, each one wider and paler, with a buttery ripple running out over the frame.
When it can't go any wider it's cut and stacked back into a nugget. In the build the hammer hangs
still at the top and the sheet on the floor only shivers.

The drop holds the leaf up to the lamp. It stands upright in the whole front face, crinkled and full
of pinholes, gold on this side and sea-green on the other, turning over on every bar. Each clap
sends a fold running up it from the foot, and the
light that gets through it falls on the back of the cube in the other colour. Every second chorus
it's been cut in four, and the quarters turn over one at a time, a beat each.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "24K Magic", "artist": "Bruno Mars", "bpm": 107, "seconds": 226}
SWATCHES = {"gold": "#ffa800", "pale": "#ffe496", "sea": "#00b482", "steel": "#8ea4ff"}
KNOBS = {"gold": Knob(1.0, 0.2, 1.5), "hammer": Knob(1.0, 0, 1.5), "crinkle": Knob(1.0, 0, 2)}
PADS = {"strike": Pad("fire", "steel"), "hold up": Pad("hold", "sea")}
WIDTHS = (0.34, 0.5, 0.72, 1.0, 1.35, 1.8, 2.3, 2.9)  # nugget to sheet, in metres


def ease(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = np.flatnonzero(z > 0.93)
    floor = np.flatnonzero(y < -0.93)
    back = np.flatnonzero(z < 0.93)
    fx, fy = x[front], y[front]
    # Creases: a few crossing folds, the same leaf all night
    folds = np.sin(5.1 * fx + 2.3 * fy) + np.sin(-3.4 * fx + 6.2 * fy + 1.0) + 0.8 * np.sin(8.3 * fx - 4.7 * fy + 2.0)
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "at": Place(cube), "y": y, "front": front, "fx": fx, "fy": fy,
            "folds": folds.astype(np.float32), "quarter": (fx > 0) * 1 + (fy > 0) * 2, "floor": floor, "back": back,
            "bx": x[back] + 0.6 * y[back], "bz": z[back], "away": np.hypot(x[floor], z[floor] - 1.15).astype(np.float32),
            "far": np.sqrt(x**2 + (y + 1.15) ** 2 + (z - 1.15) ** 2).astype(np.float32), "rail": z > 0.93,
            "tall": np.flatnonzero((np.abs(x) > 0.93) & (np.abs(z) > 0.93) | (y > 0.93) & (z > 0.93)),
            "reach": np.hypot(fx, fy + 1.3).astype(np.float32), "shakes": [], "size": 0, "wide": 0.34, "hot": 0.0, "ripples": [], "odd": 0, "block": 1.2, "up": 0.0, "crease": 0.0, "wind": 0.0}


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    h = v["hero"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["ripples"], v["shakes"], v["size"], v["up"], v["hot"] = [], [], 0, 0.0, 0.0
    awake = min(1.0, 0.3 + 2.5 * f.energy)
    v["wind"] += beats
    phase = f.audio.beat % 1.0
    held = s.since < 24 or s.drops > 0 and s.storm > 0.62 or f.pad["hold up"].held
    v["up"] += (held - v["up"]) * (1 - np.exp(-beats / (0.06 if held else 0.8)))
    up = v["up"]
    waiting = s.togo < 8 and not held
    working = s.drive > 0.4 and not held and not waiting

    # --- the hammer: two beats a stroke, landing where the clap has been
    if ear.snap and phase < 0.35:
        v["odd"] = ear.beats % 2
    elif ear.snap and phase > 0.8:
        v["odd"] = (ear.beats + 1) % 2
    stroke = ((ear.beats - v["odd"]) % 2 + phase) / 2
    goal = 1.15
    if working:
        goal = -1.1 + 2.25 * ease(stroke / 0.45) if stroke < 0.55 else 1.15 - 2.25 * ((stroke - 0.55) / 0.45) ** 2.2
    v["block"] += (goal - v["block"]) * (1 - np.exp(-beats / 0.05))
    blow = working and ear.beat and ear.beats % 2 == v["odd"] or f.pad["strike"].pressed
    if blow:
        v["size"] = (v["size"] + 1) % len(WIDTHS)
        v["hot"] = 1.0
        v["ripples"] = v["ripples"][-2:] + [0.0]
    elif ear.kick and working:
        v["hot"] = max(v["hot"], 0.6)
    if s.drop:
        v["size"], v["ripples"] = 0, []
    v["hot"] *= np.exp(-beats / 0.6)

    # --- the gold on the block
    target = WIDTHS[7] if waiting else WIDTHS[v["size"]]
    v["wide"] += (target + 0.35 * h.level * (s.calm > 2) - v["wide"]) * (1 - np.exp(-beats / 0.12))
    thin = min(1.0, v["wide"] / 2.9)
    tone = c["gold"] + (c["pale"] - c["gold"]) * 0.75 * thin
    away = v["away"]
    disc = away < v["wide"]
    lit = disc * (0.95 - 0.45 * thin + 0.35 * v["hot"] + 0.2 * h.level)
    lit = np.where(disc & (away > v["wide"] - 0.14), 1.1, lit)
    if waiting:  # so thin it shivers
        lit = lit * (0.35 + 0.35 * (np.sin(away * 11 - v["wind"] * TAU * 0.75) > 0.1))
    rgb[v["floor"]] += tone * (lit * awake * (1 - up) * k["gold"])[:, None]
    for i, age in enumerate(v["ripples"]):
        near = np.flatnonzero(np.abs(v["far"] - (v["wide"] * 0.6 + 2.0 * age)) < 0.17)
        rgb[near] += c["gold"] * (0.85 * max(0.0, 1 - age / 1.9) * awake * (1 - up) * k["gold"])
        v["ripples"][i] = age + beats
    v["ripples"] = [age for age in v["ripples"] if age < 1.9]

    # --- the steel, a solid block with a bright lower lip
    if up < 0.9 and s.opened > 0:
        idx = v["tall"]
        gap = v["y"][idx] - v["block"]
        steel = ((gap > -0.05) & (gap < 0.42)) * 0.5 + (np.abs(gap) < 0.07) * 0.6
        steel = steel * np.where(v["rail"][idx], 1.0, 0.5)
        rgb[idx] += c["steel"] * (steel * (0.35 if waiting else 0.9) * (1 - up) * awake * k["hammer"])[:, None]
    # --- the leaf held up at the front
    if up > 0.02:
        clock = s.since if s.since < 900 else ear.beats + phase
        fx = v["fx"]
        if s.drops % 2 or not s.drops:
            bar = np.floor(clock / 4)
            turn = np.cos(np.pi * (bar + ease((clock % 4 - 3.2) / 0.8)))
            leaf, side = np.abs(fx) < 1.36 * abs(turn), np.full(len(fx), turn > 0)
        else:
            n, own = np.floor(clock), np.array([0, 1, 3, 2])  # round the square
            done = np.floor((n - own) / 4) + ease(np.where(n % 4 == own, (clock - n) / 0.6, 1))
            turn = np.cos(np.pi * done)[v["quarter"]]
            leaf, side = np.abs(np.abs(fx) - 0.67) < 0.64 * np.abs(turn), turn > 0
        if ear.snap or h.note:
            v["crease"] += 0.5
        drift = v["folds"] + 0.6 * k["crinkle"] * np.sin(v["crease"] + 2 * v["fy"] + v["wind"] * 0.4)
        shade = np.where(drift > 0.95, 1.15, np.where(drift > -1.0, 0.62, 0.04))  # crest, leaf, pinhole
        shade = shade * (0.72 + 0.28 * ear.thump + 0.25 * h.level)
        if ear.snap or s.drop:
            v["shakes"] = v["shakes"][-1:] + [0.0]
        for i, age in enumerate(v["shakes"]):  # a clap shakes it: a fold runs out from the foot to the far corners
            fold = np.abs(v["reach"] - 2.6 * age) < 0.24
            shade = np.where(fold, 1.0 + 0.5 * max(0.0, 1 - age / 1.4), shade)
            v["shakes"][i] = age + beats
        v["shakes"] = [age for age in v["shakes"] if age < 1.4]
        both = np.where(side[:, None], c["gold"], c["sea"])
        crest = (drift > 0.95) * leaf * 0.35 * side
        power = up * awake * s.hero_light * k["gold"]
        rgb[v["front"]] += both * (shade * leaf * power)[:, None] + c["pale"] * (crest * power)[:, None]
        # what gets through, on the back, in the other colour
        rays = np.sin(4.2 * v["bx"] + v["wind"] * TAU / 16) > 0.45
        other = c["sea"] if np.mean(side) > 0.5 else c["gold"]
        rgb[v["back"]] += other * (rays * (0.32 + 0.35 * ear.crack) * (0.7 + 0.3 * v["bz"]) * up * awake * abs(float(np.mean(turn)) if s.drops % 2 else 1.0))[:, None]
    rgb *= max(s.light, s.hero_light * 0.6) if waiting else s.light
    f.light("hold up", c["sea"], 0.3 + 0.7 * up)
