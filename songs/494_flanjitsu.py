"""Two combs of jade lines are the two fighters. They come in from opposite sides, slide through each
other a tooth at a time on every bass note, and wherever their teeth line up a bright band swims
through the frame like a flanger. The drop is a judo throw: one comb goes up one side, over the top
of the cube and down the other, and lands flat on the floor on the next beat with a white slap. It
lies there and taps the floor on the snares while the winner stands over it, then gets up for the
next bout, thrown the other way, wearing red.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Flanjitsu", "artist": "Opiuo", "bpm": 111.0, "seconds": 300}
SWATCHES = {"jade": "#0be08a", "deep": "#046b5c", "pale": "#bdffe0", "white": "#fff8ec", "red": "#ff2416"}
TEETH = 6


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    one = 0.42 * x + 0.80 * y + 0.42 * z    # two families of sheets, leaning a little apart
    two = 0.30 * x + 0.80 * y - 0.52 * z
    low = y < -0.95
    high = np.flatnonzero(~low)
    floor = np.flatnonzero(low)
    # how far over the top each light is, for a throw along x and one along z: 0 is the floor on
    # one side, 1 the floor on the other
    over = [1 - np.arctan2(y[high] + 1.25, side[high]) / np.pi for side in (x, z)]
    return {"bass": Hero("bass", 45, 260), "lead": Hero("lead", 320, 1400), "score": Score(), "at": Place(cube),
            "one": one, "two": two, "x": x, "y": y, "low": low, "high": high, "floor": floor,
            "over": over, "mat": (x[floor], z[floor]), "a": 0.0, "b": 0.0, "to_a": 0.0, "to_b": 0.0, "turn": 0,
            "close": 0.2, "open": 0.0, "throw": 99.0, "way": 0, "bouts": 0, "scene": 0, "tap": 0.0, "picks": [],
            "grip": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    bass, lead = s["bass"], s["lead"]
    m = s["score"].follow(f, bass)
    ear, storm = m.ear, m.storm
    lead.hear(f.audio, ear, dt, m.span)
    beats = dt / m.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["picks"].clear()
        s.update(throw=99.0, close=0.2)

    def ease(name, to, time):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / time))

    # --- the bout ---------------------------------------------------------------------------------
    if m.drop or (m.scene != s["scene"] and storm > 0.6 and m.since > 8):
        s["throw"] = 0.0
        s["bouts"] = 1 if m.drop and m.drops == 1 else s["bouts"] + 1
        s["way"] = (s["bouts"] - 1) % 4
    s["scene"] = m.scene
    s["throw"] += beats
    t = s["throw"]
    down = t < 40 and storm > 0.3
    rise = np.clip((t - 12) / 10, 0, 1) if down else 1.0  # he gets up again after three bars
    if m.calm > 6:
        ease("close", 0.25 + 0.75 * min(1.0, m.calm / 40), 3)
    else:
        ease("close", 1.0, 20)

    # --- sliding: a tooth for every bass note, each comb in turn -------------------------------------
    s["to_a"] += 0.07 * beats
    s["to_b"] -= 0.10 * beats
    if bass.note:
        s["turn"] ^= 1
        s["to_a" if s["turn"] else "to_b"] += 0.5 if s["turn"] else -0.5
        s["grip"] = 1.0
    s["grip"] *= np.exp(-beats / 0.4)
    ease("a", s["to_a"], 0.14)
    ease("b", s["to_b"], 0.14)
    ease("open", bass.pitch, 0.25)

    # --- two combs, and the bands where they cross ----------------------------------------------------
    red = s["bouts"] % 2 == 0 and s["bouts"] > 0
    other = c["red"] if red else c["pale"]
    pa, pb = s["one"] / 0.36 - s["a"], s["two"] / 0.42 - s["b"]
    ta, tb = pa % 1.0 < 0.34, pb % 1.0 < 0.34
    ta &= s["x"] < -1.4 + 2.9 * s["close"]
    tb &= s["x"] > 1.4 - 2.9 * s["close"]
    if down:
        tb &= s["y"] < -1.4 + 2.9 * rise
        off = s["low"] & (rise < 1)
        ta &= ~off
        tb &= ~off
    band = 0.5 + 0.5 * np.cos(TAU * (pa - pb))
    sharp = np.clip((band - (0.80 - 0.42 * s["open"])) * 5, 0, 1)
    push = 0.45 + 0.35 * storm + 0.35 * s["grip"]
    alone = 1.0 if not down else 1 - rise  # the winner by himself has no bands: he just stands there
    rgb += c["jade"] * (ta * (0.07 + push * np.maximum(sharp, 0.62 * alone * storm)) * alive)[:, None]
    rgb += (other * 0.8) * (tb * (0.05 + push * sharp * 0.8) * alive)[:, None]

    # --- notes above the bass pick out one long line ------------------------------------------------------
    if lead.note:
        s["picks"] = s["picks"][-2:] + [[0.0, (lead.pitch - 0.5) * 2.6]]
    for pick in s["picks"]:
        pick[0] += beats
        rgb += c["pale"] * ((np.abs(s["two"] - pick[1]) < 0.075) * np.exp(-pick[0] / 0.4) * 0.75 * (1 - 0.6 * storm) * alive)[:, None]
    s["picks"] = [p for p in s["picks"] if p[0] < 1.6]
    rgb *= m.light

    # --- the throw: over the top of the cube in one beat ----------------------------------------------------
    high, floor = s["high"], s["floor"]
    axis, back = s["way"] % 2, s["way"] // 2
    if t < 1.25:
        rgb *= 0.25
        over = s["over"][axis]
        over = 1 - over if back else over
        head = 1.30 * min(t, 1.2) ** 1.6
        fan = np.zeros(len(high), np.float32)
        for k in range(TEETH):
            fan = np.maximum(fan, (np.abs(over - (head - 0.065 * k)) < 0.021) * (1.25 - 0.13 * k))
        rgb[high] += (other * 0.45 + c["white"] * 0.55) * fan[:, None]
    # --- flat on the mat ------------------------------------------------------------------------------------------
    if down and t > 0.92 and rise < 1:
        if ear.snap:
            s["tap"] = 1.0
        s["tap"] *= np.exp(-beats / 0.3)
        mat = s["mat"][axis] * (-1 if back else 1)
        lying = (mat / 0.40 + 0.25) % 1.0 < 0.45
        fell = t - 0.92
        slap = np.exp(-fell / 0.7) * (np.abs(mat - 1.2) < 0.5 + 5 * fell)
        still = (0.24 + 0.60 * s["tap"]) * (1 - rise)
        rgb[floor] += other * (lying * still * alive)[:, None]
        rgb[floor] += c["white"] * (1.2 * slap)[:, None]
        # the slap jumps a little way up the legs
        hop = -0.95 + 0.7 * np.sin(np.pi * min(1.0, fell / 0.9))
        if fell < 0.9:
            rgb[high] += c["white"] * (0.8 * (np.abs(s["y"][high] - hop) < 0.06))[:, None]
