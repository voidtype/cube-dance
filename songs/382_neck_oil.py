"""The cube is a pint glass. It's poured down one post under a thick cream head, and the head jumps on every bass note.
Then it's drunk the way a pint is: the level tilts to one corner and drops a gulp per beat until it's gone. Between pints
two half glasses clink in the middle, the beer rocks from side to side, and four posts race each other as a boat race.
Before the drop it's necked in one. The drop slams the empty on the bar: the floor square bangs and froth rings fly up.
In the breakdown the last inch is only swirled round, one cream line and a few bubbles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03. Insideinfo & Echo Nine - Neck Oil", "artist": "", "bpm": 172, "seconds": 234}
SWATCHES = {"amber": "#ff8200", "deep": "#b43200", "cream": "#fff0c8", "froth": "#ffffff"}
KNOBS = {"beer": Knob(1.0, 0.2, 1.5), "head": Knob(1.0, 0.3, 1.6)}
PADS = {"slam": Pad("fire", "froth"), "tilt": Pad("hold", "amber")}
LIPS = ((1, 1), (-1, -1), (1, -1), (-1, 1))  # the corner each pint is drunk from


def setup(cube):
    g = Place(cube)
    lane = g.lane
    return {
        "hero": Hero("bass", 50, 240), "score": Score(), "at": g,
        "post_of": np.where(g.post | g.corner, (g.x > 0) * 2 + (g.z > 0), 9),
        "tap": np.hypot(g.x - 1, g.z + 1),  # how far each light is from the post it's poured down
        "floor": (g.y < -0.88), "speck": (lane * 7.0 + g.grain * 0.10) % 1.0, "rise": 0.5 + 0.8 * lane,
        "level": -1.0, "tx": 0.0, "tz": 0.0, "goal": -1.0, "gx": 0.0, "gz": 0.0, "fizz": 0.0, "swirl": 0.0,
        "since": 0.0, "jump": 0.0, "rings": [], "bang": 0.0, "clink": 0.0, "pour": 0.0, "pour_on": 0.0, "n": 0,
        "race": np.full(4, 1.0), "pints": 0,
    }


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    g, h = s["at"], s["hero"]
    m = s["score"].follow(f, h)
    ear, beats = m.ear, f.dt / m.span
    amber, deep, cream, froth = (c[v] for v in ("amber", "deep", "cream", "froth"))
    if f.discontinuity:
        s["rings"].clear()
        s.update(n=0, level=-1.0, goal=-1.0, pints=0)
    alive = min(1.0, 4 * f.energy)

    def toward(name, goal, time):
        s[name] += (goal - s[name]) * (1 - np.exp(-beats / time))

    s["since"] += beats
    if ear.beat:
        s["since"] = 0.0
        s["n"] += 1
    n, phase = s["n"], min(1.0, s["since"])
    loud = m.drive > 0.5 and (m.opened > 32 or m.since < 900)
    drunk = m.togo < 5 and m.drops == 0  # necked in one, just before the drop
    if m.drop or f.pad["slam"].pressed:
        s["n"] = n = 0
        s["bang"], s["level"], s["goal"] = 1.6, -1.15, -1.15
        s["tx"] = s["tz"] = s["gx"] = s["gz"] = 0.0
        s["rings"] = [[0.0, 1.5, 1.25], [-0.45, 1.2, 1.25], [-0.9, 1.0, 1.25]]
    if h.note:
        s["jump"] = 1.0
    s["jump"] *= np.exp(-beats / 0.45)
    s["bang"] *= np.exp(-beats / 0.55)
    s["clink"] *= np.exp(-beats / 0.5)

    # What's being done with the beer: a new thing every eight bars
    act = n // 32
    if int(f.t * 0.5) != s.get('dbg'):
        s['dbg'] = int(f.t * 0.5); print('DBG', round(f.t,1), 'open', m.opened, 'n', n, 'drive', round(m.drive,2), round(ear.drive,2), 'rage', m._raging, 'conf', round(getattr(f.audio,'beat_confidence',-1),2), 'goal', round(s['goal'],2), 'togo', round(m.togo), 'light', round(m.light,2), 'bass', round(h.level,2), 'jump', f.discontinuity)
    if not loud:
        what = "swirl" if m.opened > 40 else "pour"
    elif m.since < 900:
        what = ("slam", "race", "clink", "gulp", "rock")[act % 5]
    else:
        what = ("gulp", "rock", "race", "clink")[act % 4]
    slam_now = m.since < 32
    if slam_now:
        what = "slam"

    sheet = None  # height of the beer over each light
    if drunk:
        lean = np.clip(1.25 - m.togo / 4, 0, 1)
        s["goal"], s["gx"], s["gz"] = 0.7 - 1.9 * lean, -1.5 * lean, -1.5 * lean
        what = "gulp"
    elif what == "pour":
        s["goal"] = min(0.72, s["goal"] + beats / 44 * alive)
        s["gx"] = s["gz"] = 0.0
    elif what == "swirl":
        s["swirl"] += beats / 16
        s["goal"], s["gx"], s["gz"] = -0.25, 0.55 * np.cos(6.283 * s["swirl"]), 0.55 * np.sin(6.283 * s["swirl"])
    elif what == "gulp":
        step = n % 16
        lx, lz = LIPS[n // 16 % 4]
        if step < 3:
            s["goal"], s["gx"], s["gz"] = 0.75, 0.0, 0.0
        else:  # the emptier it gets, the further back it goes
            gone = (step - 2) / 13
            s["goal"], s["gx"], s["gz"] = 0.75 - 1.75 * gone, 0.95 * gone * lx, 0.95 * gone * lz
        if ear.beat and step == 0 and n:
            s["bang"] = 0.8
            s["rings"].append([0.0, 0.8, 0.9])
    elif what == "rock":
        side = 1 if n // 2 % 2 else -1
        turn = n // 16 % 2
        s["goal"], s["gx"], s["gz"] = -0.15, side * (1.05 if not turn else 0.0), side * (1.05 if turn else 0.0)
    elif what == "slam":
        if ear.beat and n and n % 2 == 0:
            s["bang"] = 1.1
            s["rings"].append([0.0, 1.1, 0.75 + 0.55 * (n % 8 == 0)])
        s["goal"], s["gx"], s["gz"] = -1.2, 0.0, 0.0
    if f.pad["tilt"].held:
        s["gx"], s["gz"] = 1.2, 0.6
    quick = 0.22 if what in ("gulp", "rock") else 1.0
    toward("level", s["goal"], 0.45 if what == "gulp" and n % 16 < 3 else quick)
    toward("tx", s["gx"], 0.30 if what != "swirl" else 1.0)
    toward("tz", s["gz"], 0.30 if what != "swirl" else 1.0)
    strength = (0.58 if m.drops == 0 else 0.95) * alive
    s["fizz"] += beats * (0.10 + 0.12 * ear.air)
    fizz = ((g.up * 1.3 - s["fizz"] * s["rise"] + s["speck"]) % 1.0) < 0.075

    if what == "race":
        # Four posts are four pints. One goes down each beat, and they're all filled again on the bar.
        order = (0, 3, 1, 2)
        if ear.beat and n % 8 == 0:
            s["race"][:] = 1.0
        i = n % 8
        for j, p in enumerate(order):
            full = 1.0 if i < j else 0.0 if i > j else 1 - phase ** 0.7
            if i >= 4:  # topped up together, a quarter a beat
                full = (i - 4 + min(1.0, 2 * phase)) / 4
            s["race"][p] = full
        height = np.append(s["race"], 0.0)[np.minimum(s["post_of"], 4)] * 1.8 - 0.92
        mine = s["post_of"] < 9
        hot = np.append(np.arange(4) == (order[i] if i < 4 else -1), False)[np.minimum(s["post_of"], 4)]
        d = height - g.y
    elif what == "clink":
        # Two glasses that swing in and touch on every other beat
        swing = np.cos(np.pi * (n % 2 + phase))  # 1 as they meet
        if ear.beat and n % 2 == 0:
            s["clink"] = 1.0
        turn = n // 16 % 2
        a, b = (g.x, g.z) if not turn else (g.z, g.x)
        d = 0.05 + 0.75 * swing * (0.62 - np.abs(a)) - g.y
        mine, hot = np.abs(a) > 0.16, s["clink"] > 0.6
    else:
        d = (s["level"] + s["tx"] * g.x + s["tz"] * g.z - g.y) / np.sqrt(1 + s["tx"] ** 2 + s["tz"] ** 2)
        mine, hot = True, False

    # Beer: warm just under the head, almost dark deeper down, with bubbles running up it
    if what != "slam":
        wet = (d > 0) & mine
        glow = np.where(d < 0.34, 0.50, 0.085) + 0.34 * hot
        body = wet * (glow * (0.75 + 0.35 * ear.rumble) + 0.75 * fizz)
        body = body * strength * k["beer"] * (0.35 if what == "swirl" else 1.0)
        shade = np.clip(1 - d / 0.7, 0, 1)[:, None]
        rgb += (deep + (amber - deep) * shade) * body[:, None]
    # The stream from the tap, while it's being filled
    toward("pour_on", float(what == "pour" and s["goal"] < 0.7 or what == "gulp" and not drunk and n % 16 < 3), 0.4)
    if s["pour_on"] > 0.02:
        lumps = 0.55 + 0.45 * (((g.up * 3 + 1.6 * s["fizz"] * 6) % 1.0) < 0.6)
        rgb += amber * ((s["tap"] < 0.17) * (d < 0) * lumps * s["pour_on"] * alive)[:, None]

    # The empty glass banged down: the bar, and rings of froth that fly up and thin out
    kept = []
    for ring in s["rings"]:
        ring[0] += beats
        age = ring[0]
        if age < 2.6:
            kept.append(ring)
        if 0 <= age < 2.6:
            at = -1 + ring[2] * 1.75 * (1 - np.exp(-age * 1.3))
            thick = 0.17 * (1 - age / 2.9)
            rgb += froth * ((np.abs(g.y - at) < thick) * ring[1] * (1 - age / 2.6) ** 0.7 * alive)[:, None]
            if what == "slam":  # beer thrown up under the froth
                rgb += amber * ((g.y < at - thick) * (g.y > at - 0.55) * (g.grain > 0.45) * 1.0 * (1 - age / 2.6) * alive)[:, None]
    s["rings"] = kept[-5:]
    if s["bang"] > 0.03:
        rgb += cream * (s["floor"] * min(1.2, s["bang"]) * alive)[:, None]
    if what == "slam":  # the growl is the ring left on the bar
        rgb += amber * (s["floor"] * (0.4 + 0.6 * h.level) * alive)[:, None]
        rgb += cream * ((g.y > 0.9) * (np.hypot(g.x - LIPS[n // 4 % 4][0], g.z - LIPS[n // 4 % 4][1]) < 1.0) * s["jump"] * 0.9 * alive)[:, None]
    rgb *= m.light if not drunk else max(m.light, 0.55 * (m.togo > 0.7))

    # The head: the brightest thing, and it jumps with the bass
    if what != "slam":
        thick = (0.085 + 0.09 * h.level + 0.10 * s["jump"]) * k["head"]
        head = (d <= 0.02) & (d > -thick) & mine
        shine = (0.62 + 0.45 * h.level + 0.35 * s["jump"]) * alive * (0.75 if m.drops == 0 else 1.0)
        rgb[head] = cream * min(1.0, shine) * (m.hero_light if not drunk else float(m.togo > 0.5))
    if what == "clink" and s["clink"] > 0.05:
        a = g.x if n // 16 % 2 == 0 else g.z
        rgb += froth * ((np.abs(a) < 0.10 + 0.30 * (1 - s["clink"])) * s["clink"] * alive * m.light)[:, None]
    f.light("slam", froth, 0.2 + 0.8 * min(1.0, s["bang"]))
