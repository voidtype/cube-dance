"""A combination safe that never opens. One yellow mark clicks round a black door, and every growl of
the bass throws a steel bolt down an edge, always in the same secret order of four: the combination.

Intro: the dial alone, a notch per beat, left then right. Tumblers join on the posts, then the mark grows
into a spoke through the whole safe, and one post after another is unlocked and stands solid yellow.
Breakdown: an ear against the door. A ball too thin to see creeps round the dark frame, only the points
where its skin cuts the truss are lit. Four tumblers drift, flare as it passes and settle one by one at
the same height. In the later build a red sheet searches the frame and burns yellow on the tumblers.
Then the drop: instead of opening, the door slams dead on the downbeat and bolts run back from it.
1. One door slams. 2. Two doors jam in each other's way, the bass shoving one and the snare the other.
3. Two doors on opposite sides slam together, then in turn, one-two. 4. The lid slams, and the deadbolt itself, a great
square bar, is thrown from post to post through a red sheet, yellow where they cut each other.
In between, two rings of bolts turn against each other, and a tilted sheet levels as tumblers line up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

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
    for a, b, c, sa, sc in ((0, 1, 2, 1, 1), (2, 1, 0, 1, -1), (0, 1, 2, -1, -1), (0, 2, 1, 1, 1)):
        u, v, w = p[:, a] * sa, p[:, b], p[:, c] * sc
        doors.append({"p": np.stack((u, v, w), 1), "w": w, "turn": (np.arctan2(u, v) / TAU % 1).astype(np.float32),
                      "front": w > 0.84, "back": w < -0.84,
                      "hinge": (u < -0.84) & (w > 0.84), "swing": np.arctan2(1 - w, u + 1),
                      "swing2": np.arctan2(1 - w, 1 - u),
                      "hinge2": (u > 0.84) & (w < -0.84), "swing3": np.arctan2(1 + w, 1 - u)})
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
            "throw": np.zeros(4), "glow": np.zeros(4), "digit": 0, "q": 1.0, "n": 0, "heard": 0,
            "dial": 0.0, "dial_to": 0.0, "ring": 0.0, "ring_to": 0.0, "pins": np.array([-.7, .3, .75, -.2]),
            "pins_to": np.array([-.7, .3, .75, -.2]), "set": np.zeros(4), "float": 0.0, "shove": 0.0,
            "mix": np.array([1.0, 0, 0]), "rng": cube.rng, "calm_n": 0.0,
            "pull": 1.0, "tilt": 0.0, "flat": p, "rage": False, "bar": np.array([.85, .85]), "bar_n": 0, "bar_t": 9.0}


# What each chorus goes through, eight bars at a time
PLAN = (("slam", "rings", "level", "jam"), ("jam", "bolt", "slam", "level"),
        ("twin", "rings", "bolt", "jam"), ("bolt", "jam", "twin", "rings"))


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
        st["n"], st["q"], st["heard"] = 0, 1.0, 0
    alive = min(1.0, 4 * f.energy)

    def paint(colour, amount):
        amount = np.asarray(amount, np.float32)
        for i in range(3):
            rgb[:, i] += float(c[colour][i]) * amount

    st["q"] = min(1.0, st["q"] + beats)
    if ear.beat and s.since > 0.5:  # a beat heard just after the drop is still the drop's own
        st["n"], st["q"] = st["n"] + 1, 0.0
    if s.drop:
        st["n"], st["q"] = 0, 0.0
    n, now = st["n"], st["n"] + st["q"]
    # A chorus stays a chorus through a missing kick or two; only a real gap ends it
    st["pull"] += (ear.drive - st["pull"]) * (1 - np.exp(-beats / (2 if ear.drive > st["pull"] else 5)))
    phrase = getattr(f.track, "phrase", None) if f.track else None
    if f.discontinuity or phrase and phrase.kind != "chorus" and s.since > 4 or not phrase and st["pull"] < 0.3:
        st["rage"] = False
    if s.drop or s.drops and (phrase and phrase.kind == "chorus" or not phrase and st["pull"] > 0.75 and s.since < 140):
        st["rage"] = True
    drop, calm = st["rage"], st["pull"] < 0.45 and not st["rage"]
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
    scene = PLAN[max(0, s.drops - 1) % 4][int(s.scene) % 4]
    st["heard"] += ear.beat and not calm
    act = 3 if s.drops else min(5, st["heard"] // 32)
    pins = max(roll * (0.0, 0.7, 0.35, 0.7, 0.9, 0.9)[act], hush, storm * (scene == "level"))
    ghost = None
    if hush > 0.01:  # the listening ball
        w = st["float"] * TAU / 32
        ghost = ball(door["p"] - np.array([0.75 * np.cos(w), 0.7 * np.sin(1.5 * w), 0.8 * np.cos(0.5 * w)], np.float32), 0.8)
    if pins > 0.01:
        q = st["quarter"]
        there = block(st["y"] - st["pins"][q], 0.17 + 0.1 * storm) * st["posts"] * pins
        good = st["set"][q]
        paint("steel", there * (1 - good) * (0.55 + 0.35 * storm - 0.2 * hush))
        paint("brass", there * good * (1 - 0.4 * hush))
        if act >= 4 and roll > 0.01:  # one whole post is unlocked at a time, faster as the door nears
            paint("brass", st["posts"] * (q == n // (4 if act == 4 else 2) % 4) * (1 - there) * 0.9 * roll)
        if ghost is not None:
            paint("flare", there * inside(ghost) * 0.8 * hush)
        if st["set"].min() > 0.95 and storm > 0.1:  # all in line: the gate shoots up and down the posts
            reach = 0.17 + 1.0 * np.clip((now % 8 - 5) / 0.6, 0, 1) * (now % 8 >= 5)
            paint("brass", block(st["y"] - st["pins"][q], reach) * st["posts"] * 0.7 * storm)

    # --- the dial: one mark on the door, and later a second wheel behind it ---
    if roll > 0.01 and s.drops > 1:  # the search: a red sheet turns through the frame, yellow on the tumblers
        beam = inside(slab(turned(door["p"], yaw=0.6, pitch=1.1, roll=(n + min(1.0, st["q"] * 4)) * TAU / 16), 0.09), 0.02) * roll
        caught = block(st["y"] - st["pins"][st["quarter"]], 0.17) * st["posts"]
        paint("alarm", beam * (1 - caught) * 0.9)
        paint("flare", beam * caught)
    if roll > 0.01 and act >= 4:  # the mark has become a spoke through the whole safe, and then three
        arms = act - 2
        spoke = block(wrap((door["turn"] - st["dial"]) * arms) / arms, 0.022, 0.006) * roll
        paint("brass", spoke * door["front"])
        paint("steel", spoke * ~door["front"] * 0.65)
    elif roll > 0.01:
        mark = block(wrap(door["turn"] - st["dial"]), 0.03, 0.006) * door["front"]
        paint("brass", mark * roll)
        if act >= 1:
            notch = block(wrap(door["turn"] * 8) / 8, 0.007, 0.004) * door["front"]
            paint("gun", notch * roll * 0.8)
        if act >= 2:
            paint("steel", block(wrap(door["turn"] + st["dial"] + 0.5), 0.05, 0.006) * door["back"] * roll * 0.8)
    if hush > 0.01:
        paint("steel", skin(ghost, 0.075) * hush)

    # --- the drop ---
    if storm > 0.01:
        late = "alarm" if s.drops >= 2 else "steel"
        if scene in ("slam", "twin") or s.since < 4:
            # The door creaks open for three beats, then slams on the one
            twin = scene == "twin"
            for k in range(1 + twin):
                bar = (now + 2 * k) % 4
                both = twin and s.since < 1  # the drop itself: both doors strike together, the sides stay black
                if both:
                    bar = min(s.since, 0.99)  # not the beat count: an early beat would strike twice
                elif k and s.since < 1:
                    continue
                opened = 1.45 * np.clip((bar - 0.9) / 2.3, 0, 1) ** 0.7
                angle = opened * (1 - np.clip((bar - 3.45) / 0.5, 0, 1) ** 2)
                gap = door["swing3" if k else "swing"] - angle
                leaf = np.clip(gap / 0.03 + 1.5, 0, 1) * np.clip((0.24 - gap) / 0.03, 0, 1)
                shut = np.exp(-max(0.0, bar - 0.5) / 0.35) if bar < 2 else 0.0
                tint = "alarm" if k else "brass"
                paint(tint, door["hinge2" if k else "hinge"] * 0.3 * (bar >= 1) * storm)
                paint(tint, leaf * (1 - (bar < 1) * (1 - shut)) * (1.0 if bar < 1 else 0.85) * storm)
                if bar < 1:  # white hot where it struck, for a moment
                    paint("brass" if k else "flare", leaf * np.exp(-bar / 0.25) * 0.7 * storm)
                # and the shock runs back through the frame as short bars
                if both or scene == "bolt":  # the thrown bolt and its red sheet need the dark
                    continue
                back = 1 - 2 * bar / 1.4
                deep = -door["w"] if k else door["w"]
                paint(late, block(deep - back, 0.42 if twin else 0.2) * (bar < 1.6) * (deep < 0.84) * storm)
        elif scene == "rings":
            a = wrap((door["turn"] - st["ring"]) * 8) / 8
            b = wrap((door["turn"] + st["ring"] * 0.5) * 6) / 6
            one, two = block(a, 0.027, 0.006), block(b, 0.036, 0.006)
            paint("steel", one * (1 - two) * door["front"] * 0.9 * storm)
            paint(late, two * (1 - one) * door["back"] * 0.8 * storm)
            paint("brass", one * two * ring * storm)
        elif scene == "level":
            # A sheet that hangs crooked, and comes level as the tumblers line up
            off = 0.75 * (1 - st["set"].mean()) * (1 if (n // 8) % 2 else -1)
            st["tilt"] += (off - st["tilt"]) * snap
            sheet = inside(slab(turned(st["flat"], pitch=st["tilt"], roll=0.7 * st["tilt"], at=(0, line, 0)), 0.1))
            paint(late, sheet * (1 - there) * 0.9 * storm)
            paint("flare", sheet * there * storm)
        if scene == "bolt":
            # The deadbolt, a square bar right through the safe, thrown to the next corner of the door
            st["bar_t"] += beats
            if h.note and st["bar_t"] > 1.8:
                st["bar_n"], st["bar_t"] = st["bar_n"] + 1, 0.0
            aim = np.array(((1, 1), (-1, 1), (-1, -1), (1, -1))[st["bar_n"] * (1 if s.drops % 2 else -1) % 4]) * 0.85
            st["bar"] += (aim - st["bar"]) * (1 - np.exp(-beats / 0.12))
            bolt = block(door["p"][:, 0] - st["bar"][0], 0.52) * block(door["p"][:, 1] - st["bar"][1], 0.52)
            sheet = inside(slab(turned(door["p"], pitch=np.pi / 2 + 0.45, yaw=st["ring"] * TAU / 2), 0.2 + 0.12 * h.level))
            paint("brass", bolt * (1 - 0.3 * min(1.0, st["bar_t"] / 2)) * storm)
            paint("alarm" if s.drops >= 2 else "steel", sheet * (1 - bolt) * 0.9 * storm)
            paint("flare", sheet * bolt * 0.6 * storm)
        if scene == "jam":
            # Deadlock: neither door can shut
            push = 0.30 * h.level - 0.34 * ear.crack
            st["shove"] += (push - st["shove"]) * (1 - np.exp(-beats / 0.09))
            mid = np.pi / 4
            one = block(door["swing"] - mid - st["shove"], 0.15)
            two = block(door["swing2"] - mid + st["shove"], 0.15)
            paint("brass", one * (1 - two) * storm)
            paint(late, two * (1 - one) * 0.9 * storm)
            paint("flare", one * two * storm)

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
    cut, bright = np.ones(len(rgb), np.float32), np.zeros(len(rgb), np.float32)
    for (both, one, along), thrown, glow in zip(st["bolts"], st["throw"], st["glow"]):
        if glow < 0.02:
            continue
        where = both if (storm > 0.3 or act >= 2) else one
        head = -1.4 + 1.75 * thrown + 0.35 * h.level
        lit = block(along - head + 0.4, 0.4) * where
        # In a chorus it runs in its own dark channel, except over the slam itself
        cut *= 1 - 0.8 * glow * (where if storm > 0.3 and s.since > 1.5 else lit)
        bright += lit * glow * power
    rgb *= cut[:, None]
    paint("flare", bright)
