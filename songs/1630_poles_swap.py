"""Iron Heart: the magnet inside a planet.

There's one cherry core and it presses on one edge of the front face, swelling along the metal with every kick. Field
lines are short acid-yellow dashes with black between them, and it all but sleeps in the intro: the core and a few dashes
crawling in towards it. At the drop the poles swap: the core is whipped clean across the front to the far edge with a
red smear behind it, the side it left goes black, and the dashes turn round and shoot out of it instead. From then on a
snare every bar throws it to another edge, and the bass drives the lines faster and longer. Later they twist round the
frame's depth, then front and back pull against each other, then the whole field runs one way like a dynamo.
The second drop is inside out: a hollow steel clamp holds a whole edge and heavy cherry lines are dragged through it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 Iron Heart", "artist": "", "bpm": 175.0, "seconds": 356}
SWATCHES = {"cherry": "#e8052a", "dull": "#6e0214", "acid": "#b4f000", "flare": "#efff9c", "steel": "#c4d2cc", "ember": "#ff4a12"}
TAU = 2 * np.pi


def setup(cube):
    at = Place(cube)
    x, y = np.clip(at.x, -1, 1), np.clip(at.y, -1, 1)
    back = ((1 - np.clip(at.z, -1, 1)) / 2).astype(np.float32)  # 0 on the front face, 1 on the back
    # Even steps along the square rather than even angles, so a line keeps its size on every edge
    side = np.abs(x) > np.abs(y)
    turn = np.where(side, np.where(x > 0, 2 - y, 6 + y), np.where(y > 0, x, 4 - x)) / 8 % 1.0  # 0 mid roof, clockwise
    wedge = [at.corner & (at.z > 0.5) & (np.sign(at.x) == a) & (np.sign(at.y) == b)
             for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return {"hero": Hero("lead", 600, 1300), "low": Hero("bass"), "score": Score(), "turn": turn.astype(np.float32),
            "back": back, "front": back < 0.2, "wedge": wedge,
            "dim": np.where(back < 0.25, 1.0, np.where(back < 0.75, 0.6, 0.4)).astype(np.float32),
            "axis": 0.5, "goal": 0.5, "tail": 0.5, "flow": 0.0, "swell": 0.0, "snaps": 0, "gap": 9.0, "which": 0,
            "stray": np.zeros(4), "whip": 9.0, "tangle": 0.0, "t": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass = q["low"].hear(f.audio, ear, f.dt, s.span).level
    alive = min(1.0, 4 * f.energy)
    storm = 1.0 if s.since < 16 else s.storm * s.drive
    loud = storm > 0.4
    scene = int(s.scene) % 4 if s.drops and loud else 0
    inside_out = s.drops > 0 and s.drops % 2 == 0
    q["t"] = (q["t"] + beats) % 960
    q["gap"] += beats
    q["whip"] += beats
    if f.discontinuity:
        q["stray"][:] = 0
        q.update(goal=0.5, axis=0.5, tail=0.5, whip=9.0, swell=0.0)

    # --- which edge the core presses on: a drop whips it right across, then a snare a bar moves it on
    if s.drop:
        q["goal"] += 0.5
        q["whip"] = q["gap"] = 0.0
    elif ear.snap and q["gap"] > 3.5 and loud and q["whip"] > 7:
        q["gap"] = 0.0
        q["snaps"] += 1
        q["goal"] += (0.25, 0.25, -0.5, 0.25)[q["snaps"] % 4]
    near = 1 - np.exp(-beats / (0.30 if q["whip"] < 4 else 0.12))
    q["axis"] += (q["goal"] - q["axis"]) * near
    q["tail"] += (q["axis"] - q["tail"]) * (1 - np.exp(-beats / (0.8 if q["whip"] < 4 else 0.35)))
    q["tangle"] += (max(0.7 * ear.lift * (not loud), 0.8 * (scene == 1)) - q["tangle"]) * (1 - np.exp(-beats))
    axis, turn, back = q["axis"], q["turn"], q["back"]

    # --- how far each light is from the core, going either way round: 0 on it, 1 straight across
    round_ = (turn - axis) % 1.0
    away = 1 - np.abs(round_ * 2 - 1)

    # --- the field: short dashes with black between. They crawl in, and after the drop they're thrown out
    q["flow"] = (q["flow"] + beats * (0.22 + 0.25 * s.drive * (not loud) + (0.55 + 0.9 * bass) * loud) * (1 if s.drops else -1)) % 1000.0
    if scene == 3:
        way = round_ * 2                                    # a dynamo: all one way round
    else:
        way = away
    count = 3 if inside_out else 5 if loud else 4
    bent = way + q["tangle"] * 0.10 * np.sin(TAU * (3 * turn + 0.13 * q["t"]) + 5 * back)
    flow = q["flow"] * np.where(back < 0.5, 1, -1) if scene == 2 else q["flow"]
    phase = (bent * count - flow + (2.0 if scene == 1 else 0.5) * back) % 1.0
    wide = 0.24 + 0.24 * bass if loud else 0.10 + 0.05 * s.drive + 0.04 * ear.lift
    line = (phase < wide) & (away < 0.93)
    if not loud:
        line &= q["front"]
    if q["whip"] < 6:                                       # the side it left stays black, then fills from the core
        line &= away < 0.25 + 0.75 * max(0.0, q["whip"] - 1) / 5
    tip = (phase > wide - 0.07) if s.drops else (phase < 0.05)
    field = c["cherry"] if inside_out else c["acid"]
    level = (0.55 + 0.15 * s.drive + 0.30 * loud) * alive * (1.0 if s.togo > 4 or loud else 0.4)
    rgb += field * (line * q["dim"] * level)[:, None]
    rgb += ((c["ember"] if inside_out else c["flare"]) * 0.6) * (line * tip * q["dim"] * level * loud)[:, None]

    # --- the red smear it leaves as it's thrown
    gone = q["axis"] - q["tail"]
    if abs(gone) > 0.02:
        smear = ((turn - q["tail"]) * np.sign(gone) % 1.0 < abs(gone)) & (back < 0.6)
        rgb[smear] = 0
        rgb += (c["steel"] * 0.7 if inside_out else c["ember"]) * (smear * q["dim"] * alive)[:, None]

    # --- the core
    if ear.kick or ear.beat and s.drive > 0.5:
        q["swell"] = 1.0
    q["swell"] *= np.exp(-beats / 0.40)
    swell = q["swell"]
    front = q["front"]
    if inside_out:                                          # a clamp round the whole edge, hollow, biting on the kick
        size = 0.34
        hole = 0.20 - 0.17 * swell
        heart = front & (away < size) & (away > hole)
        rgb[front & (away < size + 0.05)] = 0
        rgb += c["steel"] * (heart * (0.75 + 0.25 * swell) * alive)[:, None]
        rgb += c["dull"] * (front * (away < hole - 0.03) * alive)[:, None]
    else:
        size = 0.09 + 0.02 * s.drive + swell * (0.05 + 0.10 * loud)
        stutter = 0.65 if ear.lift > 0.3 and not loud and q["t"] * 2 % 1 < 0.5 else 1.0
        rgb[front & (away < size + 0.05)] = 0               # black round it, so it stands alone
        warm = c["dull"] + (c["cherry"] - c["dull"]) * min(1.0, 0.45 + swell)
        rgb += warm * (front * (away < size) * stutter * alive)[:, None]
        rgb += c["ember"] * (front * (np.abs(away - size) < 0.02) * swell * loud * alive)[:, None]
    rgb *= s.light

    # --- each clear note sprouts a stray pole on a front corner
    q["stray"] *= np.exp(-beats / 0.6)
    if h.note:
        q["which"] = (q["which"] + (1 if h.pitch < 0.5 else 2)) % 4
        q["stray"][q["which"]] = max(q["stray"][q["which"]], h.level)
    for part, glow in zip(q["wedge"], q["stray"]):
        if glow > 0.05:
            rgb[part] *= 1 - 0.8 * glow
            rgb[part] += (c["ember"] if inside_out else c["flare"]) * (glow * alive * s.hero_light * (0.9 if loud else 0.6))
    np.clip(rgb, 0, 1, out=rgb)
