"""A combination safe that never opens. One yellow mark clicks round a black door, and every growl of
the bass throws a steel bolt down an edge, always in the same secret order of four: the combination.

Intro: the dial alone, a notch per beat, left then right, with tumblers joining on the posts later.
Breakdown: an ear against the door. Four tumblers drift on their posts and settle one by one at the
same height, turning yellow. Then the drop: instead of opening, the door slams. A sheet hinged on one
post swings through the frame and hits its face dead on the downbeat, and bolts run back from it.
The long drops move from the door to two rings of bolts turning against each other (yellow only where
they line up), to tumblers snapping into line, to the deadlock: two doors jammed in each other's way,
the bass shoving one and the snare the other. Each new drop is another door, on another side of the
cube, and later ones start jammed, with the alarm on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Misanthrop - Deadlock (Halogenix Remix)", "artist": "", "bpm": 174, "seconds": 262}
SWATCHES = {"brass": "#ffc400", "steel": "#5f9dff", "gun": "#1238a0", "alarm": "#ff1c08", "flare": "#fff0b0"}
TAU = 2 * np.pi
CODE = ((0, 1), (1, 3), (2, 0), (0, 2))  # the combination: which way the edge runs, and which of four


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    # The same safe with its door on four different sides: across, up, and out through the door
    doors = []
    for a, b, c, sa, sc in ((0, 1, 2, 1, 1), (2, 1, 0, 1, -1), (0, 2, 1, 1, 1), (2, 1, 0, -1, 1)):
        u, v, w = p[:, a] * sa, p[:, b], p[:, c] * sc
        doors.append({"u": u, "v": v, "w": w, "turn": (np.arctan2(u, v) / TAU % 1).astype(np.float32),
                      "front": w > 0.84, "back": w < -0.84,
                      "hinge": (u < -0.84) & (w > 0.84), "swing": np.arctan2(1 - w, u + 1), "swing2": np.arctan2(1 - w, 1 - u)})
    lane = np.abs(p).argsort(axis=1)[:, 0]  # which way each light's own edge runs
    bolts = []
    for axis, which in CODE:
        others = [i for i in range(3) if i != axis]
        s0, s1 = ((-1, -1), (1, 1), (1, -1), (-1, 1))[which]
        pair = [(np.sign(p[:, others[0]]) == m * s0) & (np.sign(p[:, others[1]]) == m * s1)
                & (np.abs(p[:, others]).min(axis=1) > 0.8) for m in (1, -1)]
        # The partner on the far side runs the other way
        bolts.append((pair[0] | pair[1], pair[0], np.where(pair[0], p[:, axis], -p[:, axis])))
    return {"hero": Hero("bass", 60, 260), "score": Score(), "doors": doors, "bolts": bolts,
            "posts": at.post, "quarter": at.quarter, "y": p[:, 1], "lane": lane,
            "throw": np.zeros(4), "glow": np.zeros(4), "digit": 0, "q": 1.0, "n": 0,
            "dial": 0.0, "dial_to": 0.0, "ring": 0.0, "ring_to": 0.0, "pins": np.array([-.7, .3, .75, -.2]),
            "pins_to": np.array([-.7, .3, .75, -.2]), "set": np.zeros(4), "float": 0.0, "shove": 0.0,
            "mix": np.array([1.0, 0, 0]), "rng": cube.rng, "calm_n": 0.0}


def block(d, half, edge=0.03):
    """A hard-sided block, half its length each way."""
    return np.clip((half - np.abs(d)) / edge + 0.5, 0, 1)


def wrap(d):
    return (d + 0.5) % 1 - 0.5


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["throw"][:] = st["glow"][:] = st["set"][:] = 0
        st["n"], st["q"] = 0, 1.0
    alive = min(1.0, 4 * f.energy)

    def paint(colour, amount):
        rgb[:] += c[colour] * np.asarray(amount, np.float32)[:, None]

    st["q"] = min(1.0, st["q"] + beats)
    if ear.beat:
        st["n"], st["q"] = st["n"] + 1, 0.0
    if s.drop:
        st["n"], st["q"] = 0, 0.0
    n, now = st["n"], st["n"] + st["q"]
    drop, calm = s.storm > 0.7, s.drive < 0.45
    goal = np.array([not drop and not calm, not drop and calm, drop], float)
    st["mix"] += (goal - st["mix"]) * (1 - np.exp(-beats / (0.05 if s.since < 1 else 0.7)))
    roll, hush, storm = st["mix"] * alive
    door = st["doors"][max(0, s.drops - 1) % 4]
    ring = door["front"] | door["back"]

    # Mechanical things: they jump to a notch and stop dead
    snap = 1 - np.exp(-beats / 0.07)
    if ear.beat:
        st["dial_to"] += (1 if (n // 8) % 2 == 0 else -1) / 16
    if h.note:
        st["ring_to"] += 1 / 16
    st["dial"] += (st["dial_to"] - st["dial"]) * snap
    st["ring"] += (st["ring_to"] - st["ring"]) * snap
    st["float"] += beats

    # --- tumblers on the posts ---
    line = 0.55 * np.sin(1.9 * (n // 8 if not calm else 3))
    if ear.beat and not calm:
        k = n % 8
        if k == 0:
            st["pins_to"] = st["rng"].uniform(-0.75, 0.75, 4)
            st["set"][:] = 0
        elif k in (2, 3, 4, 5):
            st["pins_to"][k - 2], st["set"][k - 2] = line, 1.0
    st["calm_n"] = min(60.0, st["calm_n"] + beats) if calm else max(0.0, st["calm_n"] - 4 * beats)
    if calm:
        done = np.clip(st["calm_n"] / 8 - 1 - np.arange(4), 0, 1)  # one settles every two bars
        drift = 0.72 * np.sin(st["float"] * TAU / np.array([13, 17, 11, 19]) + np.arange(4) * 1.7)
        st["pins_to"] = drift * (1 - done) + 0.1 * done
        st["set"] = done
    st["pins"] += (st["pins_to"] - st["pins"]) * (snap if not calm else 1 - np.exp(-beats / 0.6))
    scene = (s.scene + (0 if s.drops % 2 else 3)) % 4
    act = 3 if s.drops else min(3, s.opened // 32)
    pins = max(roll * (0.0, 0.7, 0.35, 0.7)[act], hush, storm * (scene == 2))
    if pins > 0.01:
        q = st["quarter"]
        there = block(st["y"] - st["pins"][q], 0.17) * st["posts"] * pins
        good = st["set"][q]
        paint("steel", there * (1 - good) * 0.55)
        paint("brass", there * good)
        if st["set"].min() > 0.95 and storm > 0.1:  # all in line: the gate shoots up and down the posts
            reach = 0.17 + 1.0 * np.clip((now % 8 - 5) / 0.6, 0, 1) * (now % 8 >= 5)
            paint("brass", block(st["y"] - st["pins"][q], reach) * st["posts"] * 0.7 * storm)

    # --- the dial: one mark on the door, and later a second wheel behind it ---
    if roll > 0.01:
        mark = block(wrap(door["turn"] - st["dial"]), 0.03, 0.006) * door["front"]
        paint("brass", mark * roll)
        if act >= 1:
            notch = block(wrap(door["turn"] * 8) / 8, 0.007, 0.004) * door["front"]
            paint("gun", notch * roll * 0.8)
        if act >= 2:
            paint("steel", block(wrap(door["turn"] + st["dial"] + 0.5), 0.05, 0.006) * door["back"] * roll * 0.8)
    if hush > 0.01:
        slow = st["float"] / 32
        paint("gun", block(wrap(door["turn"] - slow), 0.09, 0.05) * door["front"] * hush * 0.9)
        paint("gun", block(wrap(door["turn"] + slow + 0.5), 0.09, 0.05) * door["back"] * hush * 0.9)

    # --- the drop ---
    if storm > 0.01:
        late = "alarm" if s.drops >= 2 else "gun"
        if scene == 0 or s.since < 4:
            # The door creaks open for three beats, then slams on the one
            bar = now % 4
            opened = 1.45 * np.clip((bar - 0.9) / 2.3, 0, 1) ** 0.7
            angle = opened * (1 - np.clip((bar - 3.45) / 0.5, 0, 1) ** 2)
            gap = door["swing"] - angle
            leaf = np.clip(gap / 0.03 + 1.5, 0, 1) * np.clip((0.24 - gap) / 0.03, 0, 1)
            shut = np.exp(-max(0.0, bar - 0.4) / 0.35) if bar < 2 else 0.0
            paint("brass", door["hinge"] * 0.3 * (bar >= 1) * storm)
            paint("brass", leaf * (0.85 - 0.85 * (bar < 1) * (1 - shut)) * storm)
            # and the shock runs back through the frame as short bars
            back = 1 - 2 * bar / 1.4
            paint(late if s.drops >= 2 else "steel", block(door["w"] - back, 0.2) * (bar < 1.6) * (door["w"] < 0.84) * storm)
        elif scene == 1:
            a = wrap((door["turn"] - st["ring"]) * 8) / 8
            b = wrap((door["turn"] + st["ring"] * 0.5) * 6) / 6
            one, two = block(a, 0.027, 0.006), block(b, 0.036, 0.006)
            paint("steel", (one * door["front"] + two * door["back"]) * 0.75 * storm)
            paint("brass", one * two * ring * storm)
        elif scene == 2:
            paint(late, block(st["y"] - line, 0.05) * ~st["posts"] * 0.5 * storm)
        if scene == 3:
            # Deadlock: neither door can shut
            push = 0.30 * h.level - 0.34 * ear.crack
            st["shove"] += (push - st["shove"]) * (1 - np.exp(-beats / 0.09))
            mid = np.pi / 4
            one = block(door["swing"] - mid - st["shove"], 0.12)
            two = block(door["swing2"] - mid + st["shove"], 0.12)
            paint("brass", one * 0.9 * storm)
            paint("alarm" if s.drops >= 2 else "steel", two * (1 - one) * 0.9 * storm)

    rgb *= s.light * (s.togo > 1)  # the last beat before a door is black

    # --- the hero: each growl throws the next pair of bolts in the combination ---
    if h.note:
        st["digit"] = (st["digit"] + 1) % 4
        st["throw"][st["digit"]], st["glow"][st["digit"]] = 0.0, 1.0
    st["throw"] += (1 - st["throw"]) * (1 - np.exp(-beats / 0.16))
    fade = np.full(4, 0.35)
    if h.on:
        fade[st["digit"]] = 2.5
    st["glow"] *= np.exp(-beats / fade)
    power = s.hero_light * (s.togo > 0.4) * alive * (1 - 0.6 * hush / max(alive, 0.01))
    for (both, one, along), thrown, glow in zip(st["bolts"], st["throw"], st["glow"]):
        if glow < 0.02:
            continue
        where = both if (storm > 0.3 or act >= 2) else one
        head = -1.4 + 1.75 * thrown + 0.35 * h.level
        lit = block(along - head + 0.4, 0.4) * where
        rgb *= (1 - 0.8 * lit * glow)[:, None]
        paint("flare", lit * glow * power)
