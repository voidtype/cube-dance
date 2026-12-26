"""Eight satellite dishes, one bolted to each corner, white bowls all pointing the wrong way in a violet
dusk. A lost dish is only a faint rim,
and violet signal bars climb the posts with the bass. Now and then a tiny hot pink dot crosses overhead along the top rails, and they squelch round on
their brackets after it, overshooting and wobbling back. Before a drop they lose it: every dish turns its back and
the bars sink until only the dot is left. The drop is signal locked: beams run up both sides of the front into the dot
on the roof. In the second drop the dot splits in two, one pink and one violet, and they trade corners across the
front while the beams change their minds. In the third it runs laps with every beam chasing it. In between the dishes
ping one after another, spin like radar, or follow the dot when it dives down a post."""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "SATELLITE", "artist": "Opiuo/Wreckno", "bpm": 122, "seconds": 300}
SWATCHES = {"dusk": "#3a16b8", "bowl": "#f1ecff", "rim": "#8f7bff", "pink": "#ff1478", "hot": "#ffb3d4", "violet": "#6a34ff"}
KNOBS = {"squelch": Knob(1.0, 0.2, 2.0), "beams": Knob(1.0, 0, 1.4)}
C = 1.15
RING = np.array([[C, C, C], [-C, C, C], [-C, -C, C], [C, -C, C]], np.float32)  # the corners of the front, going round


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    feet = np.sign(np.asarray(cube.corner_xyz)).astype(np.float32) * C
    reach = [np.flatnonzero(np.linalg.norm(xyz - p, axis=1) < 0.80) for p in feet]
    rng = cube.rng
    # Pointing outwards and all different: nobody has found the signal yet
    wrong = unit(np.sign(feet) * np.array([1, 0.3, 1]) + 0.9 * rng.standard_normal((8, 3))).astype(np.float32)
    # What the crowd sees, and the front as one loop: 0 in the middle of the floor, 4 in the middle of the roof, 8 round
    view = np.flatnonzero(xyz[:, 2] > -0.93)
    front = np.flatnonzero(xyz[:, 2] > 0.93)
    x, y = np.clip(xyz[front, 0] / 1.3, -1, 1), np.clip(xyz[front, 1] / 1.3, -1, 1)
    tall = np.abs(x) >= np.abs(y)
    loop = np.where(tall, np.where(x > 0, 2 + y, 6 - y), np.where(y > 0, 4 - x, x % 8)).astype(np.float32)
    joins = np.flatnonzero(np.abs(xyz[:, 2]) <= 0.93)
    return {"view": view, "seen": xyz[view], "front": front, "loop": loop, "joins": joins, "jz": xyz[joins, 2], "sung": None, "since": 999.0,
            "drops": 0, "beat": 0, "hop": 0, "hopped": 9.0, "hero": Hero("voice", 260, 1300), "score": Score(), "xyz": xyz, "feet": feet, "reach": reach,
            "local": [(xyz[i] - p) for i, p in zip(reach, feet)],
            "span": [np.linalg.norm(xyz[i] - p, axis=1) for i, p in zip(reach, feet)], "awake": np.zeros(8),
            "gap": [xyz[view] - p for p in feet], "square": [np.square(xyz[view] - p).sum(axis=1) for p in feet], "wrong": wrong, "aim": wrong.copy(),
            "turn": np.zeros((8, 3), np.float32), "pass": 0.0, "step": 0, "part": 1.0, "wiggle": 0.0, "squelch": 0.0,
            "lock": np.zeros(8), "spin": 0.0, "count": 0, "grain": rng.random(cube.n).astype(np.float32),
            "horizon": np.flatnonzero(xyz[:, 1] < -0.93), "dive": 0.0, "pings": [], "bars": 0.0,
            "stand": np.flatnonzero((np.abs(xyz[:, 0]) > 0.95) & (xyz[:, 2] > 0.95) & (np.abs(xyz[:, 1]) < 0.95))}


def path(u, high):
    """The dot's way round the front, or to and fro along its top. One corner for every whole number."""
    k, v = int(np.floor(u)), u % 1.0
    a, b = (RING[k % 2], RING[(k + 1) % 2]) if high else (RING[k % 4], RING[(k + 1) % 4])
    return a + (b - a) * v


def locked_on(f, rgb, s, c, ear, kind, alive):
    """The first bars of a drop: the whole front is beams, running into the dot."""
    since, loop, now = s["since"], s["loop"], ear.beats % 64 + f.audio.beat
    hit = float(np.exp(-(f.audio.beat % 1.0) / 0.30))
    ease = min(1.0, s["hopped"] / 0.5)
    ease = ease * ease * (3 - 2 * ease)
    if kind == 0:  # one dot on the roof, wiggling its hips
        dots = [4.0 + 0.45 * np.sin(np.pi * now)]
    elif kind == 1:  # split in two, always in opposite corners, and they swap across on every other beat
        start = 3.0 + 2.0 * (s["hop"] + ease - 1)
        dots = [start, start + 4.0] if since > 0.5 else [4.0 - 2 * since, 4.0 + 6 * since]
    else:  # laps
        dots = [4.0 + 2.0 * since]
    away = np.stack([np.abs((loop - d + 4) % 8 - 4) for d in dots])
    mine = away.argmin(axis=0)
    near = away.min(axis=0)
    if kind == 2:  # everything is behind it, with a hole in front
        behind = (dots[0] - loop) % 8
        near = np.minimum(near, 9)
        body = np.where(behind < 6.6, 1.0, 0.0)
        band = (behind * 0.5 - 0.0 * now) % 1.0 < 0.36
    else:
        body = 1.0
        band = (near * 0.5 + now) % 1.0 < (0.28 if kind else 0.42)  # the signal, flowing in
    first = c["pink"] if kind != 1 else np.where((mine == 0)[:, None], c["pink"], c["violet"])
    rgb[s["front"]] = np.where(band[:, None], c["hot"], first) * (body * (0.80 + 0.20 * hit) * alive)[:, None] if np.ndim(body) else (
        np.where(band[:, None], c["hot"], first) * ((0.80 + 0.20 * hit) * alive))
    gap = (near > 0.36) & (near < 0.60)
    rgb[s["front"][gap]] = 0.0
    dot = near <= 0.36
    rgb[s["front"][dot]] = c["bowl"] * min(1.0, 0.4 + alive)
    # and from the dishes at the back, along the sides
    run = (s["jz"] * 0.8 - now) % 1.0 < 0.45
    rgb[s["joins"][run]] = c["pink"] * (0.7 * alive)


def render(f, rgb):
    s, c, xyz = f.state, f.colour, f.state["xyz"]
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, dt = m.ear, f.dt
    if f.discontinuity:
        s["aim"], s["turn"] = s["wrong"].copy(), np.zeros((8, 3), np.float32)
        s["lock"][:] = 0
        s["pings"].clear()
        s.update(squelch=0.0, dive=0.0)
    beats = dt / m.span * (0 if f.freeze else 1)
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    # With a deck the choruses are known, and only they count. Without one, whatever the ear calls a drop.
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    if f.discontinuity:
        s.update(sung=None, since=999.0, drops=0, beat=0)
    s["since"] = min(999.0, s["since"] + beats)
    s["hopped"] += beats
    drop = chorus and s["sung"] is False if song else m.drop
    s["sung"] = chorus if song else None
    if drop:
        far_in = (song.progress or 0) if song else 0
        s["drops"] = max(s["drops"] + 1, 3 if far_in > 0.85 else 2 if far_in > 0.6 else 1)
        s["since"], s["beat"], s["hop"], s["hopped"] = 0.0, 0, 0, 9.0
    elif ear.beat:
        s["beat"] += 1
        if s["beat"] % 2 == 0:
            s["hop"], s["hopped"] = s["hop"] + 1, 0.0
    since = s["since"]
    coming = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / m.span if coming else 99.0  # beats to the next chorus the deck has marked
    lost = togo < 8 and since > 8
    locked = (chorus if song else m.storm > 0.45 and s["drops"] > 0) and not lost
    two = locked and s["drops"] == 2
    act = (s["beat"] // 32 + (1 if two else 0)) % 4 if locked else -1
    if locked and since < 16:
        s["awake"][:], s["bars"] = 1.0, 0.0
        locked_on(f, rgb, s, c, ear, (s["drops"] - 1) % 3, alive)
        rgb *= m.light if since > 1 else 1.0
        return

    # --- the dot overhead -----------------------------------------------------------------
    if ear.beat:
        s["count"] += 1
        if locked and s["count"] % (4 if act == 3 else 2) == 0:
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
        seen = lost or u % 4 < 2.6 or m.drive > 0.6 or m.togo < 17
    s["dive"] += ((act == 3) - s["dive"]) * (1 - np.exp(-beats / 0.7))
    dots = [path(u, not locked or act == 3)]
    if two:
        dots.append(path(u + (1 if act == 3 else 2), act == 3))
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
    if lost:  # every dish turns its back
        want = np.repeat(np.array([[0.0, 0.0, -1.0]], np.float32), 8, axis=0)
    s["squelch"] += (ear.rumble - s["squelch"]) * (1 - np.exp(-dt / 0.03))
    if ear.kick and not lost:  # knocked on its bracket
        s["turn"] += np.cross(s["aim"], unit(s["wrong"] + 0.3)) * 1.6 * f.knob["squelch"] * (0.6 if locked else 1.0)
    stiff, drag = (70.0, 7.0) if locked else (22.0, 3.0)
    for _ in range(2):
        s["turn"] += ((want - s["aim"]) * stiff - s["turn"] * drag) * min(dt, 0.05) / 2
        s["aim"] = unit(s["aim"] + s["turn"] * min(dt, 0.05) / 2).astype(np.float32)
    found = (s["aim"] * want).sum(axis=1)

    # --- violet dusk: only the ground line, in broken stretches ------------------------------------
    low = s["horizon"]
    band = np.sin(3.0 * xyz[low, 0] + 0.12 * f.t) + np.sin(2.6 * xyz[low, 2] - 0.09 * f.t) > (0.2 if not locked else 0.7)
    rgb[low] += c["dusk"] * (band * alive * (0.26 + 0.2 * ear.rumble) * (0.3 if lost else 1.0))[:, None]

    # --- signal bars: the bass pushes violet blocks up the front posts -----------------
    s["bars"] += (s["squelch"] * m.drive * (not lost) - s["bars"]) * (1 - np.exp(-dt / (0.03 if s["squelch"] * m.drive > s["bars"] else 0.15)))
    if s["bars"] > 0.05:
        st = s["stand"]
        step = np.floor((xyz[st, 1] + 0.95) / 0.27)
        full = step < 7.5 * s["bars"] * (1.0 if not locked else 0.75)
        block = ((xyz[st, 1] + 0.95) / 0.27) % 1 < 0.72
        rgb[st] += (c["dusk"] * 0.5 + c["rim"] * 0.35) * (full * block * alive * (0.55 + 0.6 * ear.thump))[:, None]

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
    goal = np.maximum(goal, ear.thump * m.drive * 0.8)  # and every kick rattles them all
    if lost:
        goal = np.zeros(8)
    s["awake"] += (goal - s["awake"]) * (1 - np.exp(-beats / np.where(goal > s["awake"], 0.2, 1.2)))
    size = 0.36 + 0.08 * ear.thump * m.drive
    for k in range(8):
        p, a = s["local"][k], s["aim"][k]
        along = p @ a
        r = s["span"][k]
        bowl = (along > 0.02) & (r < size)
        rim = (np.abs(along) < 0.05) & (r < size)
        glow = alive * (0.04 + (0.55 + 0.25 * s["squelch"]) * s["awake"][k] * (1 - 0.7 * locked))
        rgb[s["reach"][k]] += c["bowl"] * (bowl * glow)[:, None] + c["rim"] * (rim * ((0.05 if lost else 0.25) + 0.45 * s["awake"][k]) * alive)[:, None]

    # --- signal locked: a beam from each dish, lit where it runs along the frame -------------------------
    if locked:
        shout = 0.65 + 0.45 * max(h.level, ear.thump) + 0.25
        for k in range(8):
            power = max(s["lock"][k], 0.7 * (act == 2) * (k % 2 == ear.beats % 2))
            if power < 0.03 or (s["feet"][k, 1:] < 0).all():  # the low ones at the back are out of sight
                continue
            along = s["gap"][k] @ s["aim"][k]
            on = np.flatnonzero(along > 0.2)
            along = along[on]
            wide = s["square"][k][on] - along * along
            end = far[k, pick[k]] if act != 2 else 3.0
            lit = (wide < np.square(0.24 + 0.05 * along)) & (along < end + 0.1)
            run = (along * 1.6 - 2 * (ear.beats % 64 + f.audio.beat)) % 1.0  # the signal, flowing to the dot
            rgb[s["view"][on[lit]]] += c["pink"] * ((0.38 + 0.95 * (run[lit] > 0.45)) * power * shout * f.knob["beams"])[:, None]
    # Each snare is a ping: a hard ring that goes out from the dot
    if ear.snap and m.drive > 0.5 and not lost:
        s["pings"] = s["pings"][-2:] + [[0.0, dots[-1].copy()]]
    for ping in s["pings"]:
        ping[0] += beats
        if ping[0] < 1.6:
            there, r = s["seen"] - ping[1], 0.3 + 2.0 * ping[0]
            there = np.einsum("ij,ij->i", there, there)
            some = s["view"][(there > max(0.0, r - 0.11) ** 2) & (there < (r + 0.11) ** 2)]
            rgb[some] += c["hot"] * (1 - ping[0] / 1.8)
    rgb *= m.light

    # --- the dot itself, bigger for every word --------------------------------------------------------
    if seen:
        big = (0.22 + 0.12 * h.level + 0.06 * s["wiggle"]) * f.size
        for d in dots:
            off = np.abs(s["seen"] - d).max(axis=1)  # a square, so it has hard sides on every strip
            on = s["view"][off < big + 0.14]
            rgb[on] *= 0.08
            dot = s["view"][off < big]
            rgb[dot] += (c["pink"] + (c["hot"] - c["pink"]) * (0.7 * h.level)) * (1.25 * m.hero_light * min(1.0, 0.3 + alive))
