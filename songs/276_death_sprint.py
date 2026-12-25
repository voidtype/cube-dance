"""Death Sprint: one white runner, one scythe, and never more than a corner between them.

The runner sprints a circuit that takes in all eight corners (along, down, along, up), an edge a
beat, leaving lime footprints where its feet hit. A curved blade reaps round behind it: a cold steel
front with blood drying behind, and the bass is the reaper's arm, so each growl makes it lunge and
swell. Every eight bars the whole chase tips over and runs round a different axis.

Intro: the runner alone, with only the glint of the blade's edge. Breakdown: the runner stands in a
corner, short of breath, while the blade hangs over it and rocks like a pendulum.
First drop: the swing lands. The cube is cut on the slant and its two halves slide apart round a
black wound, then the chase is on. Second drop: a second reaper comes the other way in ember, the
blades scissor and flare bone white only where they cross, and the cut falls on a new slant each bar.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Enei & EN-VY - Death Sprint", "artist": "", "bpm": 172, "seconds": 146}
SWATCHES = {"bone": "#fff4e0", "steel": "#8fc4ff", "blood": "#e0001c", "ember": "#ff5a00", "step": "#b4ff1e"}


def circuit(xyz, corners, order):
    """The chase laid on one axis: angle, height, and how far along the runner's path each light is."""
    p, c = xyz[:, order], corners[:, order]
    high, turn = p[:, 1] / np.abs(p[:, 1]).max(), np.arctan2(p[:, 2], p[:, 0]) / TAU % 1.0
    stops = []
    for k in range(8):  # along the top, down a post, along the bottom, up a post ...
        side, top = (k + 1) // 2 % 4, k % 4 in (0, 1)
        a = TAU * (0.125 + side / 4)
        want = np.array([np.cos(a), 1.0 if top else -1.0, np.sin(a)])
        stops.append(int((np.sign(c) * np.sign(want)).sum(axis=1).argmax()))
    path, best = np.full(len(p), -99.0), np.full(len(p), 0.24)
    for k in range(8):
        a, b = corners[stops[k]], corners[stops[(k + 1) % 8]]
        t = np.clip(((xyz - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        gap = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        path, best = np.where(gap < best, k + t, path), np.minimum(gap, best)
    return {"turn": turn.astype(np.float32), "high": high.astype(np.float32),
            "path": path.astype(np.float32), "stops": stops}


def setup(cube):
    xyz, corners = np.asarray(cube.xyz), np.asarray(cube.corner_xyz)
    slants = np.array([[0.45, 1.0, 0.3], [1.0, 0.5, -0.4], [-0.5, 0.9, 0.7], [0.3, -0.6, 1.0]])
    slants /= np.linalg.norm(slants, axis=1)[:, None]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube),
            "ways": [circuit(xyz, corners, o) for o in ([0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0])],
            "cuts": (xyz @ slants.T).astype(np.float32),
            "run": 0.0, "pace": 1.0, "lunge": 0.0, "last": 0, "swing": 0.0, "fury": 0.0,
            "feet": np.zeros(8, np.float32), "hurt": np.zeros(8, np.float32)}


def blade(way, front, width):
    """A crescent: its point leads at the top, its belly is widest in the middle."""
    h = way["high"]
    lag = (front - 0.10 * (1 - h) * (1 - h) / 2 - way["turn"]) % 1.0
    wide = width * np.clip(1.12 - 0.75 * h * h, 0.1, 1)
    steel = (lag < 0.028).astype(np.float32)
    gore = np.where(lag < wide, (1 - lag / wide) ** 0.6, 0)
    return steel, gore


def render(f, rgb):
    m, col = f.state, f.colour
    h, at = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["feet"][:] = m["hurt"][:] = 0
        m["lunge"] = 0.0
    resting = s.calm > 6
    way = m["ways"][(s.scene + 2 * s.drops) % 4]
    late = s.drops >= 2

    # The runner. Each edge is a stride that bursts out of a corner and arrives on the beat.
    goal = 0.0 if resting else 1.0
    m["pace"] += (goal - m["pace"]) * (1 - np.exp(-beats / 1.5))
    m["run"] += beats * m["pace"]
    if ear.beat and not resting:
        m["run"] += 0.5 * (round(m["run"]) - m["run"])
    k = int(np.floor(m["run"]))
    t = m["run"] - k
    where = (k + t * t * (3 - 2 * t)) % 8
    m["feet"] *= np.exp(-beats / 1.1)
    m["hurt"] *= np.exp(-beats / 0.7)
    if k != m["last"]:
        m["last"] = k
        m["feet"][way["stops"][k % 8]] = 1.0
    if ear.snap:  # the blade bites the corner the runner has just left
        m["hurt"][way["stops"][(k - 2) % 8]] = 1.0

    # The reaper. The bass is its arm.
    if h.note:
        m["lunge"] = 1.0
    m["lunge"] *= np.exp(-beats / 0.6)
    m["swing"] = (m["swing"] + beats / 16) % 1.0
    front = 0.125 + m["run"] / 8 - 0.20 + 0.06 * m["lunge"]
    front += (1 - m["pace"]) * 0.10 * np.sin(TAU * m["swing"])
    # Once a drop has landed the reaper stays furious for as long as the beat is there
    goal = 1.0 if s.drops and s.drive > 0.5 else min(1.0, s.opened / 140) * s.drive
    m["fury"] += (goal - m["fury"]) * (1 - np.exp(-beats / (0.3 if s.since < 4 else 3.0)))
    fury = m["fury"]
    power = fury * (0.5 + 0.5 * h.level)
    steel, gore = blade(way, front, 0.02 + 0.34 * power)
    shown = 0.35 + 0.65 * fury
    rgb += (gore * min(1.0, 1.5 * power))[:, None] * col["blood"]
    rgb += (steel * shown)[:, None] * col["steel"]
    if late and fury > 0.15:
        mirror = dict(way, turn=(1 - way["turn"]) % 1.0)
        steel2, gore2 = blade(mirror, front + 0.5, 0.03 + 0.27 * power)
        rgb += (np.maximum(gore2 * min(1.0, 1.4 * power), steel2 * fury))[:, None] * col["ember"]
        both = (np.maximum(steel, gore) > 0.25) & (np.maximum(steel2, gore2) > 0.25)
        rgb[both] = col["bone"] * (0.4 + 0.6 * fury)

    # The cut: two hard faces slide apart and the dark between them swallows everything
    age = s.since if s.since < 8 else 99.0
    if late and s.since < 32:
        age = s.since % 4.0
    if age < 4:
        which = (int(s.since // 4) + 1) % 4 if late else 0
        side = m["cuts"][:, which]
        d = np.abs(side)
        open_ = 1.25 * (1 - np.exp(-age / 1.1))
        rgb[d < open_] *= 0.12
        lip = (d >= open_) & (d < open_ + 0.06 + 0.60 * np.exp(-age / 1.2))
        fade = 1 - (age / 4) ** 2
        rgb[lip & (side > 0)] = fade * col["steel"]
        rgb[lip & (side <= 0)] = fade * col["ember" if late else "blood"]

    # Footprints and bites
    near, arm = at.near, at.arm
    rgb += (m["feet"][near] * (arm < 0.20) * (0.25 + 0.45 * fury))[:, None] * col["step"]
    rgb += (m["hurt"][near] * (arm < 0.34) * (at.lane > 0.45) * 0.8 * fury)[:, None] * col["blood"]
    rgb *= s.light

    # The runner last, always the brightest thing: a hard white body and a short torn slipstream
    behind = (where - way["path"]) % 8
    on = way["path"] >= 0
    body = on & ((behind < 0.09) | (behind > 7.91))
    slip = on & (behind < 0.15 + 0.55 * m["pace"]) & (behind * 14 % 1.0 < 0.55)
    breath = 1.0 if m["pace"] > 0.5 else 0.6 + 0.4 * np.sin(TAU * m["swing"] * 4) ** 2
    rgb[slip] = np.maximum(rgb[slip], (0.55 * (1 - behind[slip] / 0.75))[:, None] * col["step"] * s.hero_light)
    rgb[body] = col["bone"] * breath * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
