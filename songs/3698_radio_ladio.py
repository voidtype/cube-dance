"""The sliver of quartz that keeps a radio on its station. A thin lemon-clear blade stands up one
post, held at its foot by a brass finger, and every synth stab bends it left, then right: the top
slides off along the frame and even droops down the next post, far too bendy for stone. Each knock
turns the steady mint line behind it to fuzz until the blade is still again. The drop finds the
note: the blade shivers into a fat lemon fan, and five square mint blocks, one for each letter of
radio, snap up the other posts beat by beat. Later scenes tune about: a fan at the front and one at
the back, the blade let go and sweeping right round the dial, then the fan hung upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Radio Ladio", "artist": "Metronomy", "bpm": 124.2, "seconds": 213}
SWATCHES = {"lemon": "#ffe020", "glass": "#fffbd8", "mint": "#1fe89a", "brass": "#c86a10"}
KNOBS = {"bend": Knob(1.0, 0.2, 1.5), "fuzz": Knob(1.0, 0, 1.5)}
PADS = {"flick": Pad("fire", "lemon"), "on air": Pad("hold", "mint")}
STATIONS = (0, 1, 0, -1)
LETTERS = np.array([0.18, 0.34, 0.50, 0.66, 0.82], np.float32)


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    big = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-6)
    x, z = x / big, z / big
    # How far round the frame, with a post at each whole number and the front one at 2
    dial = np.select([x <= -0.9999, z >= 0.9999, x >= 0.9999], [(z + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - z) / 2],
                     3 + (1 - x) / 2).astype(np.float32) % 4
    up = at.up.astype(np.float32)
    slot = np.abs(up[:, None] - LETTERS)
    which = slot.argmin(axis=1)
    upright = np.abs((dial + 0.5) % 1.0 - 0.5) < 0.16
    return {"hero": Hero("stab", 350, 1900), "score": Score(), "dial": dial, "up": up,
            "rail": ((up > 0.93) | (up < 0.05)) & ~at.post, "post_no": np.round(dial).astype(int) % 4,
            "letter": np.where(upright & (slot.min(axis=1) < 0.055), which, 9), "tall": up ** 1.5, "hang": (1 - up) ** 1.5,
            "grain": at.grain, "corner": at.corner, "bow": 0.0, "speed": 0.0, "side": 1.0, "home": 2.0, "clock": 0.0,
            "fuzz": 0.0, "fan": 0.0, "on": False, "whirl": 0.0, "pop": 9.0, "beat0": 0, "tease": -1, "teased": 0.0}


def apart(a, b):
    """The short way round the dial from b to a, -2 to 2."""
    return (a - b + 2) % 4 - 2


def bar(d, half):
    return np.clip((half - np.abs(d)) * 30, 0, 1)


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, dial, up, beats = s.ear, m["dial"], m["up"], f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["bow"] = m["speed"] = m["fuzz"] = m["fan"] = 0.0
    m["clock"] += beats
    if ear.beat:
        m["clock"] += 0.5 * (round(m["clock"]) - m["clock"])
    m["on"] = s.storm > (0.3 if m["on"] else 0.6)
    on = m["on"] or f.pad["on air"].held
    if s.drop or f.pad["on air"].pressed:
        m["fan"], m["beat0"], m["pop"] = 1.0, ear.beats, 0.0
    m["fan"] += (on - m["fan"]) * (1 - np.exp(-beats / (0.2 if on else 1.5)))
    fan, act = float(m["fan"]), s.opened // 32
    scene = (max(0, s.scene) + max(0, s.drops - 1)) % 4 if on else 0

    # --- the spring: every stab flicks the blade to its other side ---------------------
    if h.note or f.pad["flick"].pressed:
        m["side"] = -m["side"]
        m["speed"] = m["side"] * (4.6 + 1.6 * h.level) * f.knob["bend"]
        m["fuzz"] = 1.0
        m["tease"], m["teased"] = (m["tease"] + 1) % 5, 1.0
    for _ in range(4):
        step = min(beats, 0.25) / 4
        m["speed"] += (-9.9 * m["bow"] - 1.1 * m["speed"]) * step
        m["bow"] = float(np.clip(m["bow"] + m["speed"] * step, -1.7, 1.7))
    m["fuzz"] *= np.exp(-beats / 1.1)
    m["teased"] *= np.exp(-beats / 0.8)
    # Every 16 bars it is tuned to another post, sliding there along the frame
    goal = 2.0 + STATIONS[(s.opened // 64) % 4]
    m["home"] += (goal - m["home"]) * (1 - np.exp(-beats / 1.0))
    home = float(m["home"])
    m["whirl"] = m["whirl"] + beats * 0.5 * (-1 if f.reverse else 1) if scene == 2 else 0.0
    bow = m["bow"] + (0.22 * np.sin(np.pi / 4 * m["clock"]) if s.drive < 0.5 else 0.0)
    bow, light, thump = float(bow), float(s.light), float(ear.thump)
    away = apart(dial, home)
    span = np.abs(away)

    # --- the station's mint line, behind --------------------------------------------------
    fuzz = float(min(1.0, m["fuzz"] * f.knob["fuzz"]) * (1 - fan))
    back = span > 1.15
    steady = (m["rail"] & back).astype(np.float32)
    mint = steady * ((1 - fuzz) * (0.75 + 0.25 * min(1, act)) * (1 - 0.5 * fan))
    if fuzz > 0.03:
        k = np.flatnonzero(back & (up > 0.97 - 0.42 * fuzz))
        noise = (m["grain"][k] * 7.13 + int(m["clock"] * 4) * 0.618) % 1.0
        mint[k[noise > 0.72]] += 0.75 * fuzz
    if act >= 2 and fan < 0.5:  # it nearly spells its name: one letter for each stab
        mint[(m["letter"] == m["tease"]) & back] += 0.9 * float(m["teased"])
    mint *= float(alive) * light

    # --- five letters, a beat each -----------------------------------------------------------
    glass = 0.0
    if fan > 0.05:
        n = (ear.beats - m["beat0"]) % 8
        m["pop"] = 0.0 if ear.beat and n < 5 else m["pop"] + beats
        shown = m["letter"] <= min(n, 4) if n < 7 else np.zeros(f.cube.n, bool)
        if scene == 3:
            shown = (m["letter"] >= 4 - min(n, 4)) & (m["letter"] < 9) if n < 7 else shown
        clear = span > 0.7
        if scene == 1:
            clear = clear & (span < 1.3)
        shown = shown & clear
        new = m["letter"] == ((4 - n) if scene == 3 else n)
        mint[shown] += fan * (0.80 + 0.2 * thump)
        glass = (shown & new).astype(np.float32) * float(fan * np.exp(-m["pop"] / 0.25))

    # --- the brass finger at its foot ------------------------------------------------------------
    foot = m["corner"] & ((up > 0.8) if scene == 3 else (up < 0.2)) & (span < 0.3)
    brass = foot.astype(np.float32) * float(alive * (0.35 + 0.6 * thump * s.drive) * light)

    # --- the blade, last -----------------------------------------------------------------------------
    half = 0.115 * f.size
    show = float(alive * s.hero_light)
    lemon = 0.0
    if fan < 0.95:
        one = bar(away - bow * m["tall"], half)
        glass = glass + one * ((1 - fan) * show * float(0.55 + 0.45 * h.shine))
        lemon = lemon + one * ((1 - fan) * show * 0.5)
        if act >= 1:  # its reflection on the far post bends the other way
            lemon = lemon + bar(apart(dial, home + 2) + bow * m["tall"], half * 0.8) * (0.35 * (1 - fan) * show)
    if fan > 0.05:
        if scene == 2:  # let go: it sweeps round the dial, its tip trailing
            lag = apart(dial, home + float(m["whirl"]) - 0.35 * m["tall"])
            glass = glass + bar(lag, half) * fan
            lemon = lemon + np.clip(1 + lag / 0.9, 0, 1) * (lag < 0) * (0.75 * fan)
        else:
            wide = float((0.42 + 0.45 * h.level) * f.knob["bend"] * (0.65 if scene == 1 else 1.0))
            reach = half + wide * (m["hang"] if scene == 3 else m["tall"])
            for middle in ((home, home + 2) if scene == 1 else (home,)):
                d = np.abs(apart(dial, middle))
                inside = np.clip((reach - d) * 30, 0, 1)
                ribs = np.where((3.2 * d - float(m["clock"] % 1)) % 1.0 < 0.5, np.float32(1), np.float32(0.35))
                lemon = lemon + inside * ribs * (fan * (0.75 + 0.25 * thump))
                glass = glass + inside * (d > reach - 0.09) * (0.55 * fan)
    for j in range(3):
        rgb[:, j] += c["mint"][j] * mint + c["brass"][j] * brass + c["lemon"][j] * lemon + c["glass"][j] * glass
    f.light("flick", c["lemon"], 0.3 + 0.7 * h.shine)
