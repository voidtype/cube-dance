"""Death Sprint: one white runner, one scythe, and never more than a corner between them.

The runner sprints a circuit that takes in all eight corners (along, down, along, up), an edge a
beat, leaving lime footprints where its feet hit. A curved blade reaps round behind it: a cold steel
front with blood drying behind, and the bass is the reaper's arm, so each growl makes it lunge and
swell. Every eight bars the whole chase tips over and runs round a different axis.

Intro: the runner alone, with only the glint of the blade's edge. Each bass note throws a chip of
steel down the track after it. As the verse settles in, the scythe's shaft is planted behind the
runner, one whole steel post at a time, and later drags a blood edge after it. Breakdown: the runner stands in a corner, short of breath, while the
blade hangs over it and rocks. The last bar before a chorus the reaper vanishes and it runs in the dark.
First drop: the swing lands. The cube is cut on the slant, bone at the lips, and its halves are
knocked further apart on each beat round a black wound. Then two scenes take turns: the chase, and
the scythe hung from the roof as one great sheet that swings through the frame.
Second drop: a second reaper in ember. Its cut crosses the blood one, bone only where they meet, and
a fresh cut falls every four bars. The sheets cross too, and at the end there are two runners.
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
    beam, close = np.full(len(p), -1), np.full(len(p), 0.55)  # the whole truss edge, every strip of it
    for k in range(8):
        a, b = corners[stops[k]], corners[stops[(k + 1) % 8]]
        t = np.clip(((xyz - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        gap = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        path, best = np.where(gap < best, k + t, path), np.minimum(gap, best)
        beam, close = np.where(gap < close, k, beam), np.minimum(gap, close)
    return {"turn": turn.astype(np.float32), "high": high.astype(np.float32),
            "path": path.astype(np.float32), "stops": stops, "beam": beam,
            "order": np.argsort(path), "sorted": np.sort(path)}


def setup(cube):
    xyz, corners = np.asarray(cube.xyz), np.asarray(cube.corner_xyz)
    slants = np.array([[0.45, 1.0, 0.3], [1.0, 0.5, -0.4], [-0.5, 0.9, 0.7], [0.3, -0.6, 1.0]])
    slants /= np.linalg.norm(slants, axis=1)[:, None]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": Place(cube),
            "ways": [circuit(xyz, corners, o) for o in ([0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0])],
            "cuts": (xyz @ slants.T).astype(np.float32), "xyz": xyz.astype(np.float32),
            "chips": np.full(5, 99.0), "sway": 0.0,
            "run": 0.0, "pace": 1.0, "lunge": 0.0, "shaft": 0.0, "heard": 0.0, "last": 0, "swing": 0.0, "fury": 0.0,
            "feet": np.zeros(8, np.float32), "hurt": np.zeros(8, np.float32)}


def blade(way, front, width):
    """A crescent: its point leads at the top, its belly is widest in the middle."""
    h = way["high"]
    lag = (front - 0.10 * (1 - h) * (1 - h) / 2 - way["turn"]) % 1.0
    wide = width * np.clip(1.12 - 0.75 * h * h, 0.1, 1)
    steel = (lag < 0.028).astype(np.float32)
    gore = np.maximum(1 - lag / wide, 0) ** 0.6
    return steel, gore


def pendulum(xyz, axis, phase, width, roof):
    """A sheet hung from the roof (or the floor): its hard front, and the hard-edged wake behind it."""
    lean = 0.95 * np.sin(TAU * phase)
    d = xyz[:, axis] * np.cos(lean) + (xyz[:, 1] * roof - 1.3) * np.sin(lean)
    back = -d if np.cos(TAU * phase) > 0 else d
    return np.abs(d) < 0.09, (back >= 0.09) & (back < 0.09 + width)


def cut(side, age):
    """Two bands on either side of a wound. Each beat knocks them further apart."""
    step = min(int(age), 3)
    gap, band = (0.10, 0.42, 0.78, 1.10)[step], (0.80, 0.55, 0.42, 0.30)[step]
    d = np.abs(side)
    return (d >= gap) & (d < gap + band), (d >= gap) & (d < gap + 0.13), 1 - 0.35 * (age % 1.0)


def render(f, rgb):
    m, col = f.state, f.colour
    h, at = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["feet"][:] = m["hurt"][:] = 0
        m["lunge"] = m["shaft"] = m["heard"] = 0.0
        m["chips"][:] = 99.0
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
    m["chips"] += beats
    if h.note:
        m["lunge"] = 1.0
        m["chips"][int(m["chips"].argmax())] = 0.0
    m["lunge"] *= np.exp(-beats / 0.6)
    m["swing"] = (m["swing"] + beats / 16) % 1.0
    front = 0.125 + m["run"] / 8 - 0.20 + 0.08 * m["lunge"]
    front += (1 - m["pace"]) * 0.10 * np.sin(TAU * m["swing"])
    # Once a drop has landed the reaper stays furious for as long as the beat is there
    goal = 1.0 if s.drops and s.drive > 0.5 else min(1.0, s.opened / 100) * s.drive
    m["fury"] += (goal - m["fury"]) * (1 - np.exp(-beats / (0.3 if s.since < 4 else 3.0)))
    fury = m["fury"]
    power = fury * (0.5 + 0.5 * h.level)
    shown = 0.35 + 0.65 * fury
    hung = s.drops > 0 and s.scene % 2 == 1 and not resting
    if hung:  # the scythe hangs in the cube and swings, a wall to wall stroke every two beats
        m["sway"] = (m["sway"] + beats / 4) % 1.0
        axis, wide = (0, 2)[s.scene // 2 % 2], 0.12 + 0.38 * h.level + 0.16 * m["lunge"]
        # The wake is longest where the stroke is fastest, so the sheet is never thin as it passes the middle
        fast = np.cos(TAU * m["sway"]) ** 2
        wide2 = wide + 0.40 * (1 - fast)
        wide += (0.45 if late else 0.75) * fast
        steel, gore = pendulum(m["xyz"], axis, m["sway"], wide, 1)
        rgb[gore] = col["blood"] * (0.55 + 0.45 * fury)
        rgb[steel] = col["steel"] * shown
        if late:
            steel2, gore2 = pendulum(m["xyz"], 2 - axis, m["sway"] + 0.25, wide2, -1)
            one, two = steel | gore, steel2 | gore2
            rgb[gore2] = col["ember"] * (0.35 + 0.35 * fury)
            rgb[steel2] = col["ember"] * shown
            rgb[one & two] = col["bone"] * shown
    else:
        steel, gore = blade(way, front, 0.02 + 0.34 * power)
        rgb += (gore * min(1.0, 1.5 * power))[:, None] * col["blood"]
        rgb += (steel * shown)[:, None] * col["steel"]
        if late and fury > 0.15:
            mirror = dict(way, turn=(1 - way["turn"]) % 1.0)
            steel2, gore2 = blade(mirror, front + 0.5, 0.03 + 0.27 * power)
            rgb += (np.maximum(gore2 * min(1.0, 1.4 * power), steel2 * fury))[:, None] * col["ember"]
            both = (np.maximum(steel, gore) > 0.25) & (np.maximum(steel2, gore2) > 0.25)
            rgb[both] = col["bone"] * (0.4 + 0.6 * fury)

    # The shaft, planted behind the runner whenever the blade itself is only a glint
    m["heard"] += beats * (f.energy > 0.1)
    still = resting and s.drops > 0
    goal = 1.0 if m["heard"] > 24 and not (still or hung or fury > 0.45) else 0.0
    m["shaft"] += (goal - m["shaft"]) * (1 - np.exp(-beats / 1.0))
    if m["shaft"] > 0.03:
        post = 2 * ((k - 3) // 2) + 1
        glow = m["shaft"] * (0.6 + 0.4 * m["lunge"])
        edge = way["beam"]
        lit = edge == post % 8
        rgb[lit] = np.maximum(rgb[lit], glow * col["steel"])
        if m["heard"] > 64:
            lit = edge == (post - 1) % 8
            rgb[lit] = np.maximum(rgb[lit], glow * col["blood"])

    # The cut: hard bands knocked apart beat by beat, and everything else goes black
    age = s.since % 16.0 if late and s.drive > 0.5 else s.since
    if age < 4:
        which = int(s.since // 16) % 4 if late else 0
        side = m["cuts"][:, which]
        rgb *= 0.08
        band, lip, glow = cut(side, age)
        rgb[band & (side > 0)] = glow * col["steel"]
        rgb[band & (side <= 0)] = glow * col["ember" if late else "blood"]
        if late and s.since < 4:  # the second reaper strikes at the same moment, across the first
            band2, _, _ = cut(m["cuts"][:, 2], age)
            rgb[band] = glow * col["blood"]
            rgb[band2] = glow * col["ember"]
            rgb[band2 & band] = glow * col["bone"]
        else:
            rgb[lip] = glow * col["bone"]

    # Footprints and bites
    near, arm = at.near, at.arm
    rgb += (m["feet"][near] * (arm < 0.20) * (0.25 + 0.45 * fury))[:, None] * col["step"]
    rgb += (m["hurt"][near] * (arm < 0.34) * (at.lane > 0.45) * 0.8 * fury)[:, None] * col["blood"]
    # The last bar before a chorus the reaper is gone. You only hear it.
    rgb *= s.light * (0.12 if s.togo < 4 and s.since > 19 else 1.0)

    # Every bass note throws a chip of steel down the track. It dies at the runner's heels.
    for age in m["chips"]:
        if age < 1.5:
            tip = (where - 2.6 + 1.5 * age) % 8
            a, b = np.searchsorted(way["sorted"], (max(tip - 0.18, 0.0), tip))
            chip = way["order"][a:b]
            rgb[chip] = np.maximum(rgb[chip], col["ember" if late else "steel"] * s.hero_light * (0.65 + 0.35 * fury))

    # The runner last, always the brightest thing: a hard white body and a short torn slipstream
    behind = (where - way["path"]) % 8
    on = way["path"] >= 0
    size = 0.08 + 0.05 * fury
    body = on & ((behind < size) | (behind > 8 - size))
    if late and s.scene >= 2 and fury > 0.3:  # the second runner, half a lap away
        body |= on & (np.abs(behind - 4) < size)
    slip = on & (behind < 0.15 + 0.55 * m["pace"]) & (behind * 14 % 1.0 < 0.55)
    breath = 1.0 if m["pace"] > 0.5 else 0.6 + 0.4 * np.sin(TAU * m["swing"] * 4) ** 2
    rgb[slip] = np.maximum(rgb[slip], (0.55 * (1 - behind[slip] / 0.75))[:, None] * col["step"] * s.hero_light)
    rgb[body] = col["bone"] * breath * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
