"""A transistor radio carried through wet grass. A tan leather box with a grille of honey dots swings by its strap
along the front of the cube, low in the middle and up the posts at each end. Green blades bend out of its way, and
the snare knocks beads of morning sun out of them. Every sha, la and la lands as a honey block on the top rail.
When the band drops out the radio is set down on the grass, tiny, still playing. In the chorus the hill tips up and
the whole slope runs down after it in slipping gold and green streaks, one way and then the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brown Eyed Girl", "artist": "Van Morrison", "bpm": 149.9, "seconds": 183}
SWATCHES = {"tan": "#c4622a", "honey": "#ffc04a", "blade": "#2fae1c", "sun": "#ffe08a"}


def setup(cube):
    g = Place(cube)
    n = np.arange(cube.n)
    wet = np.flatnonzero((cube.rng.random(cube.n // 4 + 1)[n // 4] > 0.55) & (g.z > -0.3))  # where dew hangs
    return {"hero": Hero("voice", 300, 1300), "score": Score(fade=False), "at": g,
            "xyz": cube.xyz.astype(np.float32), "dots": n % 4 == 0, "odd": n // 4 % 2,
                        "tall": (0.75 + 0.5 * cube.rng.random(len(cube.runs)))[g.run].astype(np.float32),
            "lane": (g.lane * 0.35).astype(np.float32),
            "top": (g.y > 0.8) & (g.z > -0.2),
            "front": np.where(g.z > -0.5, 1.0, 0.6).astype(np.float32),
            "wet": wet, "wx": g.x[wet] * 1.3, "wy": g.y[wet] * 1.3, "walk": 0.0, "skip": 0.0, "hop": 0.0, "sway": 0.0, "beads": [], "words": [], "word": 0,
            "run": 0.0, "slip": 0.0, "tilt": 1.0, "way": 1, "still": 0.0, "hill": 0.0, "roll": 0.0}


def render(f, rgb):
    m, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["beads"].clear(), m["words"].clear()
        m.update(hill=0.0, still=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, slow):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / slow))

    chorus = float(np.clip(s.storm * 1.6 - 0.5, 0, 1)) if s.drops else 0.0
    ease("hill", chorus, 0.25 if chorus > m["hill"] else 1.5)
    ease("still", float(s.calm > 3), 1.0)
    hill, still = m["hill"], m["still"]

    # --- the radio: a swing across the front takes four beats, with a skip on each kick
    if ear.kick:
        m["skip"], m["sway"] = 1.0, 1.0
    m["skip"] *= np.exp(-beats / 0.35)
    m["sway"] *= np.exp(-beats / 0.5)
    m["walk"] += beats / 4 * (1 - still) * (alive > 0.2)
    swing = np.sin(np.pi * m["walk"])
    x = 1.22 * swing * (1 - still)
    y = -1.18 + (1.05 * abs(swing) ** 3 + 0.22 * m["skip"]) * (1 - still)
    turn = 0.55 * swing * (1 - still)
    p = m["xyz"] - np.array([x, y, 1.15], np.float32)
    ca, sa = np.cos(turn), np.sin(turn)
    big = 1 - 0.45 * still
    case = np.maximum(np.abs(p[:, 0] * ca + p[:, 1] * sa) - 0.50 * big, np.abs(p[:, 1] * ca - p[:, 0] * sa) - 0.36 * big)
    np.maximum(case, np.abs(p[:, 2]) - 0.45 * big, out=case)

    # --- the grass: leaning blades on the lower half, parted round the radio
    near = np.clip(1.2 - np.abs(p[:, 0]) * 1.1, 0, 1)
    if hill < 0.99:
        lean = 0.35 + 0.3 * m["sway"] * (1 if s.ear.beats % 2 else -1) - 0.9 * near * np.sign(p[:, 0])
        root = g.y + 1.0
        line = (g.x + 0.8 * g.z) * 3.3 - lean * root * 2.2 + m["lane"]
        height = (0.55 + 0.30 * ear.rumble + 0.25 * m["sway"] * s.drive) * m["tall"]
        blade = ((line % 1.0) < 0.46) & (root < height * (1 - 0.45 * near))
        green = blade * (0.75 - 0.35 * root / 1.4) * (1 - 0.55 * still) * (1 - hill)
        rgb += (green * m["front"] * alive)[:, None] * c["blade"]

    # --- the hillside: a slope with everything on it sliding down after the radio
    if s.drop:
        m["way"] = 1 if s.drops % 2 else -1
    elif hill > 0.5 and int(s.scene) % 2 != (m["way"] < 0) and s.since > 8:
        m["way"] = -1 if int(s.scene) % 2 else 1
    ease("tilt", m["way"], 0.6)
    if ear.snap:
        m["slip"] = 1.0  # the ground gives way a little on each snare
    m["slip"] *= np.exp(-beats / 0.3)
    m["run"] += beats * (0.45 + 1.3 * m["slip"])
    if hill > 0.01:
        t = m["tilt"]
        down = g.x * t * 0.8 - g.y * 0.6 + 0.3 * g.z
        level = g.y + 0.75 * g.x * t  # above or below the slope
        streak = (down * 1.15 + m["lane"] * 2 + 0.25 * level - m["run"]) % 1.0
        ground = np.clip((0.30 + 0.35 * m["sway"] - level) * 14, 0, 1) * hill * alive * m["front"]
        gold = (streak > 0.62) * (0.55 + 0.45 * ear.thump)
        leaf = (streak > 0.28) & (streak < 0.55)
        rgb += (gold * ground)[:, None] * c["honey"]
        rgb += (leaf * ground * 0.85)[:, None] * c["blade"]
        edge = (np.abs(level - 0.30 - 0.35 * m["sway"]) < 0.09) * hill * alive  # the sun along the top of the hill
        rgb += (edge * 0.9)[:, None] * c["sun"]

    # --- beads of sun knocked off the blades, flying out from the radio
    if ear.snap and alive > 0.3:
        m["beads"].append([0.0, x, y])
    m["beads"] = [b for b in m["beads"] if b[0] < 1.6][-3:]
    for b in m["beads"]:
        b[0] += beats
        r = np.hypot(m["wx"] - b[1], m["wy"] - b[2])
        ring = m["wet"][np.abs(r - 0.3 - 1.9 * b[0]) < 0.30]
        rgb[ring] += np.exp(-b[0] / 0.8) * (0.4 + 0.6 * s.drive) * alive * c["sun"]

    # --- sha, la, la: each sung note is a honey block, stepping along the top rail
    if h.note:
        m["word"] = (m["word"] + 1) % 6
        m["words"].append([m["word"], 0.0])
    m["words"] = [w for w in m["words"] if w[1] < 2.5][-4:]
    sung = np.zeros(len(case), np.float32)
    for w in m["words"]:
        w[1] += beats
        at = (w[0] - 2.5) * 0.36
        mark = (np.abs(g.x - at) < 0.14) & m["top"]
        np.maximum(sung, mark * np.exp(-w[1] / 1.1), out=sung)
    sung *= alive
    rgb *= (1 - 0.9 * sung)[:, None]
    rgb += sung[:, None] * c["honey"]

    # --- the radio itself, last: dark leather round a hard tan edge, and the grille jumping with the tune
    room = np.clip(1 - case / 0.10, 0, 1) * alive  # a little dark around it, so it stands out
    rgb *= (1 - 0.95 * room)[:, None]
    body = (case < 0) * alive
    rim = body * (case > -0.10)
    rgb += (body * 0.34 + rim * 0.6)[:, None] * c["tan"]
    grille = body * (case < -0.10) * m["dots"] * (m["odd"] == m["word"] % 2)
    rgb += (grille * (0.45 + 0.55 * h.level))[:, None] * c["sun"]
    # the strap runs up to a hand on the top rail
    hand = (np.abs(g.x - 0.55 * swing) < 0.05) & (g.y > 0.85) & (g.z > 0.7)
    rgb += (hand * 0.9 * alive * (1 - still))[:, None] * c["tan"]
