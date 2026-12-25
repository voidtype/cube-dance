"""A crate digger's night in. The cube is a record crate seen from the side: sleeves are hinged sheets
standing on its floor, leaning back or forward in faded print colours, and each kick flicks one over.
Every eighth sleeve glows gold, the one worth pulling.

Four ideas. The CRATE: a fan of stiff sleeves, only their cut edges showing on the frame. The NEEDLE:
one white dot dragging round the rim with dust popping, alone in the intro. The HORN: this song's hero,
a brass bell flaring out of one corner, three arms as long as the note is loud, with a white lip.
The RECORD: when the hook lands the pulled sleeve splits open and a two-colour label turns in its place,
snapped backwards by each snare like a hand on the platter. The first record stands up, the next is
two decks turning against each other, the third lies flat, each with its own label colours, and a long
hook changes the record every eight bars.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Sumthin'", "artist": "Gramatik", "bpm": 191.16, "seconds": 200}
SWATCHES = {"brass": "#ff9a14", "lip": "#fff0cc", "brick": "#d8260c", "teal": "#008c86",
            "plum": "#6a1450", "olive": "#6c7a08", "kraft": "#a8571c", "dust": "#ffd9a0"}
KNOBS = {"horn": Knob(1.0, 0, 1.4), "crackle": Knob(0.7, 0, 1.5), "scratch": Knob(1.0, 0, 2)}
PADS = {"flick": Pad("fire", "teal"), "scratch": Pad("fire", "brick"), "horn": Pad("fire", "brass")}
PRINTS = ("teal", "brick", "olive", "plum", "kraft", "teal", "brick", "brass")  # the eighth is the find
LABELS = (("brick", "teal"), ("brass", "plum"), ("teal", "kraft"), ("plum", "olive"))
CORNERS = (6, 1, 3, 4, 7, 0, 2, 5)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {"hero": Hero("lead", 300, 1100), "score": Score(fade=False), "at": Place(cube),
            "x": x, "h": y + 1.3, "z": z,
            "facing": np.arctan2(y, x) / (2 * np.pi), "flat": np.arctan2(z, x) / (2 * np.pi),
            "rim": np.abs(y) > 1.12, "sheet": 0.0, "goal": 0, "turn": 0.0, "push": 0.0, "grab": 0.0, "needle": 0.0,
            "bells": [], "blown": 0, "kick": 0.0, "speck": np.zeros(cube.n, np.float32), "last": 9.0,
            "scene": -1, "landed": 99.0, "disc": -1, "togo": 99.0}


def sleeves(s, c, rgb, amount, only=False, reach=3.6):
    """The fan: sheet i leans by how far it is from the one in hand."""
    first = int(np.floor(s["sheet"])) - 3
    for i in range(first, first + 8):
        off = i - s["sheet"]
        if abs(off) > reach:
            continue
        find = i % 8 == 7
        if only and not find:
            continue
        lean = -1.12 * np.tanh(0.62 * off)
        gap = s["x"] * np.cos(lean) - s["h"] * np.sin(lean) + 0.05 * off
        near = max(0.0, 1 - abs(off))
        half = 0.055 + 0.07 * near + 0.11 * find
        lit = inside(np.abs(gap) - half, 0.015) * min(1.0, reach - abs(off))
        px = np.flatnonzero(lit)
        rgb[px] += (lit[px] * amount * (0.55 + 0.45 * near + 0.5 * find))[:, None] * c[PRINTS[i % 8]]


def record(s, c, rgb, amount, which, since):
    """A label in two inks with bare vinyl between, turning about its spindle."""
    a, b = LABELS[which % 4]
    kind = which % 3
    if kind == 0:  # one record stood up, facing you
        angle, where = s["facing"] - s["turn"], np.abs(s["z"]) > 1.1
    elif kind == 1:  # two decks, front and back, against each other
        angle, where = s["facing"] - np.sign(s["z"]) * s["turn"], np.abs(s["z"]) > 1.1
    else:  # flat on the platter, the lower one a quarter turn behind
        angle, where = s["flat"] - s["turn"] - 0.25 * (s["h"] < 1.3), s["rim"]
    spot = angle % 1.0
    fresh = float(np.exp(-max(0.0, since - 1) / 2))
    open_ = 0.14 + 0.10 * fresh  # flung wide as it lands, then it settles
    one = inside(np.abs(spot - 0.25) - open_, 0.006)
    two = inside(np.abs(spot - 0.75) - open_ * 0.6, 0.006)
    glow = amount * where * min(1.3, 0.6 + 0.4 * s["kick"] + 0.7 * fresh)
    for part, ink in ((one, c[a]), (two, c[b])):
        bold = ink + (ink / ink.max() - ink) * fresh  # wet ink: the same colour at full strength
        px = np.flatnonzero(part * where)
        rgb[px] += (part[px] * glow[px])[:, None] * bold


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["bells"].clear()
        s["speck"][:] = 0
        s["last"] = 9.0
        s["grab"] = 0.0
    s["last"] += beats
    s["landed"] += beats
    s["kick"] *= np.exp(-beats / 0.8)
    # The hook can come round again too soon for the score to call it a drop. It still gets a new record.
    again = s["togo"] < 0.5 and sc.togo > 90 and sc.since > 8 and not f.discontinuity
    s["togo"] = sc.togo
    # --- hands: a kick flicks a sleeve, a snare drags the record back
    if (ear.kick or ear.beat) and s["last"] > 1.4 or f.pad["flick"].pressed:
        s["goal"], s["last"], s["kick"] = s["goal"] + 1, 0.0, 1.0
    s["sheet"] += (s["goal"] - s["sheet"]) * (1 - np.exp(-beats / 0.28))
    if ear.snap or f.pad["scratch"].pressed:
        s["push"] = 1.0
    s["grab"] = 1.0 if f.pad["scratch"].pressed else s["grab"] * np.exp(-beats / 1.2)
    s["push"] *= np.exp(-beats / 0.45)
    s["turn"] = (s["turn"] + beats * (0.085 - 0.45 * s["push"] * f.knob["scratch"])) % 1.0

    on = min(1.0, sc.storm * 1.6) if sc.drops else 0.0
    playing = float(on > 0.72 or sc.since < 16)
    # The crate shows between hooks. While a record plays only the gold sleeve still passes.
    if playing:
        # a long hook changes the record every eight bars, landing it again
        if sc.drop or again or sc.scene != s["scene"]:
            s["scene"], s["landed"], s["disc"] = sc.scene, 0.0, s["disc"] + 1
        record(s, c, rgb, 1.05 * alive, s["disc"], s["landed"])
        sleeves(s, c, rgb, 0.7 * alive, only=True)
    else:
        # The first hand in the crate finds one sleeve at a time, then the whole fan
        fan = 3.6 if sc.drops else min(3.6, 1.0 + sc.opened / 6)
        sleeves(s, c, rgb, alive * (0.35 + 0.65 * sc.drive), reach=fan)
    rgb *= 1 - 0.55 * h.shine * (1 - playing * np.exp(-s["landed"] / 2))

    # The scratch pad with no record on: one jumps out of the crate, is dragged back and drops in again
    if not playing and s["grab"] > 0.03:
        rgb *= 1 - 0.85 * s["grab"]
        record(s, c, rgb, s["grab"] * max(alive, 0.6), 0, 3.0)

    # --- needle and dust
    s["needle"] = (s["needle"] + beats / 16) % 1.0
    behind = (s["needle"] - s["flat"]) % 1.0
    groove = s["rim"] & (s["h"] > 1.3)
    rgb += (groove * (behind < 0.022) * 1.0 + groove * (behind < 0.12) * 0.10)[:, None] * c["lip"] * max(alive, 0.25)
    s["speck"] *= np.exp(-beats / 0.35)
    if f.dt > 0:
        s["speck"][f.cube.rng.random(f.cube.n) < 0.012 * beats * f.knob["crackle"]] = 1.0
    rgb += s["speck"][:, None] * c["dust"] * (0.7 * max(alive, 0.25))

    # --- the horn, last and on top
    if h.note and (not s["bells"] or s["bells"][-1][0] > 0.9) or f.pad["horn"].pressed:
        s["blown"] += 1
        s["bells"] = s["bells"][-2:] + [[0.0, CORNERS[s["blown"] % 8], 0.3, 1.0]]
    for i, bell in enumerate(s["bells"]):
        bell[0] += beats
        mine = i == len(s["bells"]) - 1
        if mine and (h.on or bell[0] < 0.5):
            bell[2] += (0.45 + 1.25 * h.level - bell[2]) * (1 - np.exp(-beats / 0.25))
        else:
            bell[3] *= np.exp(-beats / 0.55)
        if bell[3] < 0.03:
            continue
        gap = s["at"].gaps[:, bell[1]] * 2.6
        reach = bell[2] * f.size * (0.8 if playing else 1.0)
        body = inside(gap - reach, 0.02) * (0.25 + 0.75 * np.clip(gap / reach, 0, 1) ** 2)
        lip = inside(np.abs(gap - reach) - 0.07, 0.015)
        power = bell[3] * f.knob["horn"] * alive
        rgb *= (1 - 0.9 * np.maximum(body, lip) * bell[3])[:, None]
        rgb += (body * power)[:, None] * c["brass"] + (lip * power * 1.2)[:, None] * c["lip"]
