"""Eight satellite dishes, one bolted to each corner, white bowls all pointing the wrong way in a violet
dusk. A lost dish is only a faint rim. Now and then a tiny hot pink dot crosses overhead along the top rails, and they squelch round on
their brackets after it, overshooting and wobbling back. The drop is signal locked: every dish fires a
pink beam at the dot, the frame lights up only along those lines, and the dot wiggles its hips. Later the
dishes ping one after another, spin like radar, or follow the dot when it dives down a post. In the
second drop there are two dots and the dishes can't agree which one to love."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "SATELLITE", "artist": "Opiuo/Wreckno", "bpm": 122, "seconds": 300}
SWATCHES = {"dusk": "#3a16b8", "bowl": "#f1ecff", "rim": "#8f7bff", "pink": "#ff1478", "hot": "#ffb3d4"}
KNOBS = {"squelch": Knob(1.0, 0.2, 2.0), "beams": Knob(1.0, 0, 1.4)}
C = 1.15
RING = np.array([[C, C, C], [C, C, -C], [-C, C, -C], [-C, C, C]], np.float32)  # the top corners, going round


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    feet = np.sign(np.asarray(cube.corner_xyz)).astype(np.float32) * C
    reach = [np.flatnonzero(np.linalg.norm(xyz - p, axis=1) < 0.80) for p in feet]
    rng = cube.rng
    # Pointing outwards and all different: nobody has found the signal yet
    wrong = unit(np.sign(feet) * np.array([1, 0.3, 1]) + 0.9 * rng.standard_normal((8, 3))).astype(np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "xyz": xyz, "feet": feet, "reach": reach,
            "local": [(xyz[i] - p) for i, p in zip(reach, feet)],
            "span": [np.linalg.norm(xyz[i] - p, axis=1) for i, p in zip(reach, feet)], "awake": np.zeros(8),
            "gap": [xyz - p for p in feet], "square": [np.square(xyz - p).sum(axis=1) for p in feet], "wrong": wrong, "aim": wrong.copy(),
            "turn": np.zeros((8, 3), np.float32), "pass": 0.0, "step": 0, "part": 1.0, "wiggle": 0.0, "squelch": 0.0,
            "lock": np.zeros(8), "spin": 0.0, "count": 0, "grain": rng.random(cube.n).astype(np.float32),
            "horizon": np.flatnonzero(xyz[:, 1] < -0.93), "dive": 0.0}


def path(u):
    """The dot's way round the top ring. One corner for every whole number."""
    k = int(np.floor(u)) % 4
    v = u % 1.0
    return RING[k] + (RING[(k + 1) % 4] - RING[k]) * v


def render(f, rgb):
    s, c, xyz = f.state, f.colour, f.state["xyz"]
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, dt = m.ear, f.dt
    if f.discontinuity:
        s["aim"], s["turn"] = s["wrong"].copy(), np.zeros((8, 3), np.float32)
        s["lock"][:] = 0
        s.update(squelch=0.0, dive=0.0)
    beats = dt / m.span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    locked = m.storm > 0.45 and m.drops > 0
    two = locked and m.drops >= 2
    act = (m.scene + (1 if two else 0)) % 4 if locked else -1

    # --- the dot overhead -----------------------------------------------------------------
    if ear.beat:
        s["count"] += 1
        if locked and s["count"] % (4 if act != 1 else 2) == 0 or m.drop:
            s["step"], s["part"] = s["step"] + way, 0.0  # to the next corner, and stay there
    s["part"] = min(1.0, s["part"] + beats / 1.0)
    s["wiggle"] = 1.0 if ear.snap else s["wiggle"] * np.exp(-dt / (0.7 * m.span))
    s["pass"] += beats * way / 4
    seen = True
    if locked:
        ease = s["part"] ** 2 * (3 - 2 * s["part"])
        u = s["step"] - way * (1 - ease)
        u += 0.13 * np.sin(2 * np.pi * f.audio.beat * 2) * (0.35 + 0.65 * s["wiggle"]) * (s["part"] >= 1)
    else:  # crossing for two bars out of every four, later all the time
        u = s["pass"]
        seen = u % 4 < 2.2 or m.drive > 0.7 or m.togo < 17
    s["dive"] += ((act == 3) - s["dive"]) * (1 - np.exp(-beats / 0.7))
    dots = [path(u)]
    if two:
        dots.append(path(u + 2))
    fall = s["dive"] * (1 - np.cos(np.pi * (ear.beats % 8 + f.audio.beat) / 4))  # down a post and back in two bars
    for d in dots:
        d[1] -= 1.15 * fall
    dots = np.array(dots, np.float32)

    # --- the dishes swing on springs, a little further with each growl of the bass ------------
    away = dots[None] - s["feet"][:, None]
    far = np.linalg.norm(away, axis=2)
    pick = far.argmin(axis=1)
    if two and act != 0:  # some change their minds every bar
        pick = (pick + ((np.arange(8) + ear.beats // 4) % 3 == 0)) % 2
    want = unit(away[np.arange(8), pick])
    if act == 2:  # radar: round and round, the top ones against the bottom ones
        s["spin"] += beats * way * 0.25
        t = 2 * np.pi * s["spin"] * np.where(s["feet"][:, 1] > 0, 1, -1) + np.arange(8) * np.pi / 4
        want = np.stack((np.cos(t), np.zeros(8), np.sin(t)), 1).astype(np.float32)
    elif not locked and not seen:
        want = s["wrong"]
    s["squelch"] += (ear.rumble - s["squelch"]) * (1 - np.exp(-dt / 0.03))
    if ear.kick:  # knocked on its bracket
        s["turn"] += np.cross(s["aim"], unit(s["wrong"] + 0.3)) * 1.6 * f.knob["squelch"] * (0.6 if locked else 1.0)
    stiff, drag = (70.0, 7.0) if locked else (22.0, 3.0)
    for _ in range(2):
        s["turn"] += ((want - s["aim"]) * stiff - s["turn"] * drag) * min(dt, 0.05) / 2
        s["aim"] = unit(s["aim"] + s["turn"] * min(dt, 0.05) / 2).astype(np.float32)
    found = (s["aim"] * want).sum(axis=1)

    # --- violet dusk: only the ground line, in broken stretches ------------------------------------
    low = s["horizon"]
    band = np.sin(3.0 * xyz[low, 0] + 0.12 * f.t) + np.sin(2.6 * xyz[low, 2] - 0.09 * f.t) > (0.2 if not locked else 0.7)
    rgb[low] += c["dusk"] * (band * alive * (0.26 + 0.2 * ear.rumble))[:, None]

    # --- the bowls: a white half ball that shows which way it looks, with a violet rim ----------------
    if act == 1:  # pinging one after another, twice a beat
        turnto = int((ear.beats + f.audio.beat) * 2) % 8
        s["lock"] *= np.exp(-dt / (0.55 * m.span))
        s["lock"][[0, 1, 3, 2, 6, 7, 5, 4][turnto]] = 1.0
    else:
        goal = (found > 0.93) * 1.0 if locked and act != 2 else np.zeros(8)
        s["lock"] += (goal - s["lock"]) * (1 - np.exp(-dt / 0.06))
    # A dish that has lost the signal is only a faint rim. Being knocked round, or the dot coming close, wakes it up.
    moving = np.clip(np.linalg.norm(s["turn"], axis=1) * 0.4 - 0.45, 0, 1)
    goal = np.maximum(moving, (found > 0.8) * (locked or seen and far.min(axis=1) < 2.0))
    s["awake"] += (goal - s["awake"]) * (1 - np.exp(-beats / np.where(goal > s["awake"], 0.2, 1.2)))
    size = 0.36 + 0.08 * ear.thump * m.drive
    for k in range(8):
        p, a = s["local"][k], s["aim"][k]
        along = p @ a
        r = s["span"][k]
        bowl = (along > 0.02) & (r < size)
        rim = (np.abs(along) < 0.05) & (r < size)
        glow = alive * (0.04 + (0.55 + 0.25 * s["squelch"]) * s["awake"][k] * (1 - 0.7 * locked))
        rgb[s["reach"][k]] += c["bowl"] * (bowl * glow)[:, None] + c["rim"] * (rim * (0.25 + 0.45 * s["awake"][k]) * alive)[:, None]

    # --- signal locked: a beam from each dish, lit where it runs along the frame -------------------------
    if locked:
        shout = 0.65 + 0.45 * max(h.level, ear.thump) + 0.6 * max(0.0, 1 - m.since / 4)
        for k in range(8):
            power = max(s["lock"][k], 0.7 * (act == 2) * (k % 2 == ear.beats % 2))
            if power < 0.03:
                continue
            along = s["gap"][k] @ s["aim"][k]
            on = np.flatnonzero(along > 0.2)
            along = along[on]
            wide = s["square"][k][on] - along * along
            end = far[k, pick[k]] if act != 2 else 3.0
            lit = (wide < np.square(0.24 + 0.05 * along)) & (along < end + 0.1)
            run = (along * 1.6 - 2 * (ear.beats % 64 + f.audio.beat)) % 1.0  # the signal, flowing to the dot
            rgb[on[lit]] += c["pink"] * ((0.38 + 0.95 * (run[lit] > 0.45)) * power * shout * f.knob["beams"])[:, None]
    if m.since < 3 and m.drops:  # got it: a hard pink shell goes out from the dot
        off = np.abs(np.linalg.norm(xyz - dots[0], axis=1) - 1.35 * m.since)
        rgb += c["hot"] * ((off < 0.16) * (1.2 - m.since / 3))[:, None]
    rgb *= m.light

    # --- the dot itself, bigger for every word --------------------------------------------------------
    if seen:
        big = (0.22 + 0.12 * h.level + 0.06 * s["wiggle"]) * f.size
        for d in dots:
            off = np.abs(xyz - d).max(axis=1)  # a square, so it has hard sides on every strip
            on = off < big + 0.14
            rgb[on] *= 0.08
            dot = off < big
            rgb[dot] += (c["pink"] + (c["hot"] - c["pink"]) * (0.7 * h.level)) * (1.25 * m.hero_light * min(1.0, 0.3 + alive))
