"""Afterimages, the marks a flash leaves on your eye. A stab burns one edge of the cube hard white for a moment;
then it's dark, and its ghost still hangs there in sour green with a violet rim. After a beat the ghost comes
unstuck and slides sideways off its edge, only visible where it crosses the frame, until it settles on the next
edge or fades. When the weight lands, eight flashes go off in four beats and from then on the ghosts, more of
them than there are real lines, own the beat: they march round the cube in step, a notch a kick, green and
violet trading places. Each time they march a different way: all three ways at once, then as upright bars
circling, then rolling over the top. Whenever the bass steps out, all but two ghosts freeze and vanish, as if you
had blinked. When it steps back in every one of them burns back at once, fatter and brighter than before.
Between marches, while the drums still play, every beat burns another edge, one in two of them at the front.
In the quiet bits nothing real is left, only one or two ghosts drifting.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Phantom", "artist": "Jus†ice", "bpm": 116.99, "seconds": 262}
SWATCHES = {"flash": "#ffffff", "sour": "#8cff00", "bruise": "#7a00ff"}
KNOBS = {"ghosts": Knob(1.0, 0.2, 1.3), "drift": Knob(1.0, 0.0, 2.0)}
PADS = {"flash": Pad("fire", "flash"), "march": Pad("fire", "sour")}
MOST = 9
RING = 1.16  # metres from the middle of the cube to the middle of an edge's truss
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
OTHER = ((1, 2), (0, 2), (0, 1))


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    lines = []  # the outer two strips of each edge, a hard thin line
    for a in range(3):
        for corner in CORNERS:
            q = p[:, OTHER[a]] - corner.astype(np.float32) * 1.3
            lines.append(np.flatnonzero(np.square(q).sum(axis=1) < 0.085 ** 2))
    return {
        "hero": Hero("stab", 200, 1800), "score": Score(fade=False), "p": p, "lines": lines, "rng": cube.rng,
        # each ghost: axis, lap round the square across it (0-4), way, age in beats, life left, tint
        "ghosts": [], "real": [], "last": [], "gap": 9.0, "count": 0, "alive": 0.0,
        "march": 0.0, "marches": 0, "since": 999.0, "burst": 0.0, "pulse": 0.0, "beats": 0, "swap": 0,
        "quiet": 0.0, "fast": 0.0, "slow": 0.0, "heard": 0.0,
        "low": 0.0, "quick": 0.0, "most": 0.01, "gone": 0.0, "slam": 999.0, "stay": [], "loud": 0.0,
    }


FRONT = (2, 3, 6, 7)  # the two beams and two posts facing the crowd


def burn(st, axis=None, most=MOST, front=False):
    """Flash an edge that hasn't been seen lately, and leave its ghost."""
    pick = [e for e in range(12) if e not in st["last"] and (axis is None or e // 4 == axis) and (not front or e in FRONT)]
    e = int(pick[int(st["rng"].integers(len(pick)))])
    st["last"] = (st["last"] + [e])[-3:]
    st["real"].append([e, 0.0])
    way = 1 if st["rng"].random() < 0.5 else -1
    st["ghosts"].append({"axis": e // 4, "lap": float(e % 4), "way": way, "age": 0.0, "life": 1.0, "tint": st["count"] % 2,
                         "from": float(e % 4), "to": float(e % 4)})
    st["count"] += 1
    if len(st["ghosts"]) > most:
        st["ghosts"].pop(0)
    st["gap"] = 0.0


def weight_back(f, st, s, b):
    """The low end walks back in: after a run of quiet beats, or by suddenly doubling."""
    wave, came = f.audio.wave, False
    if wave is not None and len(wave) >= 32 and f.dt > 0:
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        st["fast"] += (low - st["fast"]) * (1 - np.exp(-b / 0.7))
        st["low"] = low
        came = st["heard"] > 16 and st["fast"] > 1.58 * st["slow"] > 0.01
        st["slow"] += (low - st["slow"]) * (1 - np.exp(-b / 14))
        st["heard"] += b
    drive = s.ear.drive
    came = came or st["quiet"] > 6 and drive > 0.85 or s.drop
    st["quiet"] = min(12.0, st["quiet"] + b) if drive < 0.5 else max(0.0, st["quiet"] - 0.3 * b)
    return came and st["since"] > 84


def blink(st, b):
    """True as the bass steps back in after at least a bar away. ``gone`` counts the beats without it."""
    low = st["low"]
    st["quick"] += (low - st["quick"]) * (1 - np.exp(-b / (0.15 if low > st["quick"] else 0.35)))
    st["most"] = max(st["most"] + (st["quick"] - st["most"]) * (1 - np.exp(-b / 2)), st["most"] * np.exp(-b / 150), 0.01)
    part = st["quick"] / st["most"]
    back = part > 0.65 and st["gone"] > 4
    if part > 0.65:
        st["gone"] = 0.0
    elif part < 0.4 or st["gone"] > 0:
        st["gone"] += b
    st["slam"] = 0.0 if back else st["slam"] + b
    return back


def nearness(g):
    """How close to the crowd a ghost is. One that runs front to back counts as halfway."""
    k, part = int(np.floor(g["lap"])), g["lap"] % 1.0
    return 0.0 if g["axis"] == 2 else float(CORNERS[k % 4][1] * (1 - part) + CORNERS[(k + 1) % 4][1] * part)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(ghosts=[], real=[], march=0.0, since=999.0, burst=0.0, quiet=0.0, fast=0.0, slow=0.0, heard=0.0, marches=0,
                  low=0.0, quick=0.0, most=0.01, gone=0.0, slam=999.0, stay=[])
    st["alive"] += (min(1.0, 5 * f.energy) - st["alive"]) * (1 - np.exp(-b))
    power = st["alive"]
    st["since"] += b
    st["gap"] += b
    st["pulse"] *= np.exp(-b / 0.5)
    landed = weight_back(f, st, s, b) or f.pad["march"].pressed
    back = blink(st, b)
    if landed and st["slam"] < 8:  # they're already back: carry on into the march
        st.update(since=4.01, march=1.0, marches=st["marches"] + 1, quiet=0.0)
    elif landed:
        st.update(since=0.0, march=1.0, burst=8, marches=st["marches"] + 1, quiet=0.0, gap=9.0)
        st["ghosts"].clear()
    marching = st["since"] < 64 and not (s.calm > 6 and st["since"] > 16) or st["slam"] < 20
    thin = 0.7 < st["gone"] < 14
    wave = f.audio.wave
    if wave is not None and len(wave):
        now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        st["loud"] += (now - st["loud"]) * (1 - np.exp(-b / 2))
    # the drums are playing but it isn't a march: the flashes come every beat and the ghosts pile up
    prowl = not marching and not thin and st["alive"] > 0.3 and (s.drive > 0.5 or st["loud"] > 0.7 * h.loudest)
    burnt = float(np.exp(-max(0.0, st["slam"] - 4) / 2))  # fresh from the flash, fat and bright
    kind = (st["marches"] - 1 + int(min(st["since"], 63) // 32)) % 3
    lane = (None, 1, 0)[kind]  # which way the ghosts lie: anyhow, upright, or across the front

    # --- what flashes ---------------------------------------------------------------------------------
    if f.pad["flash"].pressed:
        burn(st)
    if back:  # every ghost at once, and up to four real lines with them
        st["pulse"], had = 1.0, len(st["real"])
        for n in range(len(st["ghosts"]), MOST):
            burn(st, lane)
            st["ghosts"][-1]["lap"] += n % 3 / 3
            st["ghosts"][-1]["to"] = st["ghosts"][-1]["lap"]
        st["real"] = st["real"][:had + 4]
        for g in st["ghosts"]:
            g["life"] = 1.0
    if thin:  # nothing new while the bass is away, unless nothing's left
        if not st["ghosts"] and (ear.beat or h.note):
            burn(st)
            st["stay"] = st["ghosts"][-1:]
    elif marching:
        if st["burst"] > 0:
            if st["gap"] >= 0.5:
                burn(st, lane)
                burn(st, lane)
                st["burst"] -= 1
        elif ear.beat and (st["beats"] % 8 == 7 or len(st["ghosts"]) < 6):
            burn(st, lane)  # one real line now and then, lost in the crowd
    elif prowl:
        if ear.beat or h.note and st["gap"] > 0.9:
            burn(st, most=7, front=st["count"] % 2 == 0)
    elif (h.note or ear.beat and st["gap"] > 2.9) and st["gap"] > (1.8 if s.drive > 0.4 else 2.9):
        burn(st, most=3)  # only a few at a time, until they take over

    # --- how ghosts move ------------------------------------------------------------------------------
    if ear.beat:
        st["beats"] += 1
        st["pulse"] = 1.0
        st["swap"] ^= 1
    step = 1 - np.exp(-b / 0.13)
    if not thin:
        st["stay"] = []
    elif not st["stay"]:  # the two nearest the crowd are what's left on your eye
        st["stay"] = sorted(st["ghosts"], key=nearness)[-2:]
    keep = []
    for n, g in enumerate(st["ghosts"]):
        g["age"] += b
        here = not thin or any(g is q for q in st["stay"])
        g["seen"] = g.get("seen", 1.0) + (here - g.get("seen", 1.0)) * (1 - np.exp(-b / (0.06 if here else 0.2)))
        if thin and marching:
            keep.append(g)
            continue
        if marching and st["since"] > 4:
            if lane is not None and g["axis"] != lane:
                g["life"] -= b / 2
            if ear.beat:  # a third of an edge a beat, and always back on the grid
                way = 1 if kind == 1 or n % 2 else -1
                g["to"] = np.round((g["to"] + way / 3) * 3) / 3
            g["lap"] += (g["to"] - g["lap"]) * step
        else:
            hang = max(0.0, g["age"] - 0.8)
            slow = 7.0 if s.drive > 0.4 else 12.0
            if hang > 0:
                g["lap"] += g["way"] * b / slow * f.knob["drift"] * min(1.0, hang)
            g["to"] = g["lap"]
            if not (marching and st["since"] < 6):
                g["life"] -= b / (4.5 if s.drive > 0.4 else 9.0) * (g["age"] > 0.8)
        if thin and here:
            g["life"] = max(g["life"], 0.4)  # the last two hang on in the dark
        if g["life"] > 0:
            keep.append(g)
    st["ghosts"] = keep

    # --- the ghosts: each is a bar as long as the cube, seen only where the frame cuts it -----------------
    p = st["p"]
    level = f.knob["ghosts"] * power
    sour, bruise = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    for g in st["ghosts"]:
        k = int(np.floor(g["lap"]))
        part = g["lap"] - k
        at = (CORNERS[k % 4] * (1 - part) + CORNERS[(k + 1) % 4] * part) * RING
        i, j = OTHER[g["axis"]]
        off = np.maximum(np.abs(p[:, i] - np.float32(at[0])), np.abs(p[:, j] - np.float32(at[1])))
        glow = level * min(1.0, 1.6 * g["life"]) * min(1.0, 5 * g["age"])
        if marching and st["since"] > 4:
            glow *= 0.55 if thin else 0.62 + 0.5 * st["pulse"] * (1 - burnt) + 0.5 * burnt
            green = (g["tint"] ^ st["swap"]) == 0
        else:
            glow *= 0.50 + 0.40 * st["pulse"] if prowl else 0.42 + 0.25 * h.level
            green = not prowl or (g["tint"] ^ st["swap"]) == 0
        glow *= g["seen"]
        if glow < 0.01:
            continue
        fat = 0.20 + 0.07 * burnt * marching
        core, rim = off < fat, (off >= fat) & (off < fat + 0.10)
        first, second = (sour, bruise) if green else (bruise, sour)
        np.maximum(first, core * np.float32(glow), out=first)
        np.maximum(second, rim * np.float32(glow * 0.8), out=second)
    sour *= 1 - 0.8 * (bruise > sour)  # colours never blend, one ghost covers another
    rgb += sour[:, None] * c["sour"]
    rgb += bruise[:, None] * c["bruise"]

    # --- the real lines, on or off, nothing between ---------------------------------------------------------
    for r in st["real"]:
        if r[1] < 0.30:
            rgb[st["lines"][r[0]]] = c["flash"] * power
        r[1] += b
    st["real"] = [r for r in st["real"] if r[1] < 0.30]
    f.light("march", c["bruise"] if st["swap"] else c["sour"], 0.3 + 0.7 * st["pulse"])
