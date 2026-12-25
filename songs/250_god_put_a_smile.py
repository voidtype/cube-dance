"""One crooked chalk smile, drawn on a mountain over and over, higher up each time.

THE SMILE is a single bent line: a bottom rail with its ends turned up the two posts, one end always
higher than the other. In the verses the guitar and voice hold the pen, so each note draws the next
stretch, with a hot nib at the front. When it's done it cools to a rust scar, and the next one, on the next side,
rubs that out as it's drawn and reaches further up, until its ends bend back over the top of the cube.
After a chorus it is drawn with both hands at once, from the lip out to the two tips.
THE MOUNTAIN is a lopsided cone in cold slate, seen only where the frame cuts its skin. It
grows a notch with each smile, and the kick nudges it.
Once the band is in, snares knock rust marbles off the high tip of the smile across the cube: each rolls down,
over the lip and up the other post, back and forth, until it settles in the grin.
BREAKDOWN: no pen. A thin tilted bowl, the smile with no face, floats up through the dark, chalk where it
slices the mountain.
THE DROP: two crooked grins, back to back, are simply there, full width in chalk, as the peak is thrown up
through the roof in rust. They bite shut, open again and seesaw on the beat, biting again at the end of
every four bars, then every two. Every note is a wink sliding from the lip to a tip. The mountain climbs back up through
the grins, which turn rust inside it. The second drop has rust frowns hanging from the sides between, and
where the jaws bite past each other the posts go ice. In the third the line never lifts: one long crooked
ridge, post, rail, post, rail, crawls round the whole mountain, and later a second climber comes the
other way.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "God Put a Smile upon Your Face", "artist": "Coldplay", "bpm": 126.69, "seconds": 296}
SWATCHES = {"chalk": "#ffe9c4", "rust": "#ff3a08", "slate": "#1f5f8c", "ice": "#58c8ff"}
KNOBS = {"crooked": Knob(1.0, 0.0, 1.6), "mountain": Knob(1.0, 0.0, 1.8)}
BASE = (0, 4, 5, 1)  # the feet of the posts, going round. Add 2 for the top


def _line(cube, corners):
    """The lights along a bent line through these corners, and how many edges along each one is."""
    at = np.asarray(cube.corner_xyz)[list(corners)]
    best, where = np.full(cube.n, 9.0), np.zeros(cube.n)
    for i, (a, b) in enumerate(zip(at[:-1], at[1:])):
        way = b - a
        go = np.clip((cube.xyz - a) @ way / (way @ way), 0, 1)
        gap = np.linalg.norm(cube.xyz - a - go[:, None] * way, axis=1)
        near = gap < best
        best[near], where[near] = gap[near], i + go[near]
    pick = np.flatnonzero(best < 0.17)
    return pick, where[pick].astype(np.float32)


def setup(cube):
    smiles, frowns = [], []
    for k in range(4):
        a, b, far_b, far_a = (BASE[(k + j) % 4] for j in range(4))
        smiles.append(_line(cube, (far_a + 2, a + 2, a, b, b + 2, far_b + 2)))
        frowns.append(_line(cube, (far_a, a, a + 2, b + 2, b, far_b)))
    ridge, other = [], []
    for k, b in enumerate(BASE):
        ridge += [b, b + 2] if k % 2 == 0 else [b + 2, b]
        other += [b + 2, b] if k % 2 == 0 else [b, b + 2]
    return {"hero": Hero("lead", 330, 950), "score": Score(), "at": Place(cube), "xyz": cube.xyz,
            "smiles": smiles, "frowns": frowns, "ridge": _line(cube, ridge + ridge[:1]),
            "other": _line(cube, other + other[:1]), "marbles": [], "knock": 9.0, "band": 0.0,
            "count": 0, "pen": 0.0, "goal": 0.0, "rest": 0.0, "heat": 0.0, "old": None,
            "peak": 0.0, "winks": [], "side": 1, "lean": 0.0, "to": 1.0, "crawl": 0.0, "float": 0.0, "calm": 0.0}


def ends(count, crooked):
    """How far each end of a smile goes from the middle of the lip, in edges."""
    high = 0.72 + 0.23 * (count % 8)
    skew = (0.26 if count % 2 else -0.26) * crooked
    return max(0.55, high - skew), max(0.55, high + skew)


def stroke(p, a, b, edge=0.025):
    """A line from a to b with hard ends."""
    return np.clip((p - a) / edge, 0, 1) * np.clip((b - p) / edge, 0, 1)


def render(f, rgb):
    s, c, g = f.state, f.colour, f.state["at"]
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, beats, crooked = m.ear, f.dt / m.span, f.knob["crooked"]
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["winks"].clear()
        s["marbles"].clear()
        s.update(old=None, pen=0.0, goal=0.0, rest=0.0, count=0)
    if m.drop:
        s["winks"].clear()
        s["marbles"].clear()
        s["peak"] = -1.3
        s.update(old=None, pen=0.0, goal=0.0, rest=0.0, count=0, crawl=0.0)
    ease = lambda n, to, len_: s.__setitem__(n, s[n] + (to - s[n]) * (1 - np.exp(-beats / len_)))
    s["heat"] = 1.0 if h.note else s["heat"] * np.exp(-beats / 0.7)
    chorus = m.storm > 0.6
    ease("band", f.energy * ear.drive, 8.0)  # is the whole band playing?
    ease("calm", float(m.calm > 6 and not chorus), 2.0)

    # The mountain: a cone with its top off to one side, up a notch with every smile
    ease("peak", -0.55 + 0.24 * (s["count"] % 8) if not chorus else -0.4 - 0.9 * np.cos(m.since * np.pi / 16), 1.0)
    top = s["peak"] + 0.10 * ear.thump
    cone = (g.y - top) * 0.8 + 0.72 * np.hypot(g.x - 0.45, g.z + 0.3) - 0.35
    rock = skin(cone, 0.24) * (0.50 + 0.6 * ear.thump) * f.knob["mountain"] * (0.25 + 0.75 * alive)
    rgb += (rock * (1 - 0.7 * s["calm"]) * (0.8 if chorus else 1))[:, None] * c["slate"]

    if m.since < 3:  # the drop throws the peak off the mountain, up through the roof
        burst = (g.y + 1.9 - 1.5 * m.since) * 0.8 + 0.72 * np.hypot(g.x - 0.45, g.z + 0.3) - 0.35
        rgb += (skin(burst, 0.42) * (1 - m.since / 3))[:, None] * c["rust"]

    # The breakdown's bowl: a smile with no face, floating up
    if s["calm"] > 0.02:
        s["float"] = (s["float"] + beats / 16) % 1.0
        lift = -1.7 + 3.0 * s["float"]
        tilt = 0.35 * crooked * np.sin(s["float"] * 2 * np.pi)
        bowl = g.y - lift - 0.75 * g.x**2 - tilt * g.x
        rgb += (skin(bowl, 0.18) * 0.9 * s["calm"] * (0.4 + 0.6 * h.level))[:, None] \
            * (c["ice"] + (c["chalk"] - c["ice"]) * inside(cone)[:, None])
    rgb *= m.light

    if chorus:
        hit = float(m.since < 1.6)  # the drop is there all at once, and holds
        every = 16 if m.since < 32 else 8  # it chews faster in the second half
        bite = m.since - 2.0 if m.since < 6 else (m.since + every / 2) % every - every / 2 + 0.4
        if m.since > 900:
            bite = 9.0
        wide = 1 - 0.3 * np.exp(-((bite / 0.32) ** 2))  # then the mouth snaps down onto its lip and opens again
        if ear.beat:
            s["to"] = -s["to"]
        ease("lean", s["to"], 0.16)
        lean = 0.42 * crooked * s["lean"]
        act = (m.drops - 1) % 3 if m.drops else 0
        turn = int(min(m.since, 900) // 8) if m.drops else m.scene
        s["old"] = (turn if turn % 4 else turn + 2, 1.4, 1.1)  # the grin it leaves behind as a scar
        for w in s["winks"]:
            w[0] += beats * 1.6
        s["winks"] = [w for w in s["winks"] if w[0] < 2.4][-6:]
        if h.note or (ear.snap and h.since > 0.5):
            s["side"] = -s["side"]
            s["winks"].append([0.0, s["side"]])
        if act == 2:
            s["crawl"] += beats * (0.25 + 0.35 * ear.thump)
            pick, p = s["ridge"]
            tail = (s["crawl"] - p) % 8.0
            two = m.since >= 32  # the second climber joins, so the first one shortens
            long = 6.4 if hit else (4.4 if two else 5.6) * wide + 0.4
            pale = 4.6 if hit else 2.6 if two else 3.2
            on = np.clip((long - tail) / 0.03, 0, 1)
            nib = np.clip((0.45 + 0.5 * s["heat"] - tail) / 0.05, 0, 1)
            col = c["rust"] + (c["chalk"] - c["rust"]) * np.clip((pale - tail) / 0.04, 0, 1)[:, None]
            rgb[pick] = rgb[pick] * (1 - on[:, None]) + on[:, None] * col * np.maximum(hit, 0.75 + 0.25 * ear.thump + 0.3 * nib)[:, None]
            for go, side in s["winks"]:
                dot = np.clip(1.5 - np.abs(tail - pale - side * go) / 0.09, 0, 1) * on
                rgb[pick] += dot[:, None] * c["ice"]
            if two:
                pick, p = s["other"]
                tail = (p + 1.3 * s["crawl"]) % 8.0  # it goes the other way, and faster
                on = np.clip((1.8 * wide - tail) / 0.03, 0, 1)
                met = np.clip((rgb[pick].max(axis=1) - 0.6) / 0.1, 0, 1)[:, None]  # ice where they pass
                rgb[pick] = rgb[pick] * (1 - on[:, None]) + on[:, None] * (c["rust"] + (c["ice"] - c["rust"]) * met)
        else:
            both = [(s["smiles"][(turn + k) % 4], lean, 1.5, c["chalk"], c["rust"]) for k in (0, 2)]
            if act == 1:
                both = [(line, tip, 1.2, body, end) for line, tip, _, body, end in both]
                both += [(s["frowns"][(turn + k) % 4], lean, 0.85, c["rust"], c["ice"]) for k in (1, 3)]
            for j, ((pick, p), tip, reach, body, end) in enumerate(both):
                q = p - 2.5
                if hit:  # wide open, one corner well above the other
                    skew = (0.4 if j % 2 else -0.4) * crooked
                    left, right = reach + 0.3 - skew, reach + 0.3 + skew
                else:
                    left, right = wide * (reach - tip), wide * (reach + tip)
                on = stroke(q, -left, right)
                last = np.maximum(np.clip((q - right + 0.22) / 0.03, 0, 1), np.clip((0.22 - left - q) / 0.03, 0, 1))
                col = body + (end - body) * last[:, None]
                if j < 2 and not hit:
                    col = col + (c["rust"] - col) * inside(cone[pick])[:, None]
                elif j >= 2:  # where the jaws bite past each other
                    met = np.clip((rgb[pick].max(axis=1) - 0.6) / 0.05, 0, 1)[:, None]
                    col = col + (c["ice"] - col) * met
                glow = max(hit, 0.82 + 0.18 * ear.thump)
                rgb[pick] = rgb[pick] * (1 - on[:, None]) + (on * glow)[:, None] * col
                for go, side in s["winks"]:
                    dot = np.clip(1.5 - np.abs(q - side * go) / 0.10, 0, 1)
                    rgb[pick] += dot[:, None] * (c["ice"] if j < 2 else c["chalk"])
        rgb *= m.hero_light
        s["marbles"].clear()
        return

    # Marbles, knocked off the tip of the smile across the cube, roll in it until they settle
    s["knock"] += beats
    if ear.snap and s["band"] > 0.87 and (s["count"] or m.drops) and s["knock"] > 3.5:
        s["side"], s["knock"] = -s["side"], 0.0
        s["marbles"] = s["marbles"][-2:] + [[0.0, s["side"], (s["count"] + 2) % 4]]
    for ball in s["marbles"]:
        ball[0] += beats
    s["marbles"] = [ball for ball in s["marbles"] if ball[0] < 14]
    for age, side, line in s["marbles"]:
        i, r = s["smiles"][line]
        spot = side * 1.45 * np.cos(age * np.pi / 4) * np.exp(-age / 9)
        size = 0.075 * min(1.0, (14 - age) / 3)
        dot = np.clip(1.5 - np.abs(r - 2.5 - spot) / size, 0, 1)
        rgb[i] = rgb[i] * (1 - dot[:, None]) + (dot * m.light)[:, None] * c["rust"]

    # The pen. Notes push it, and the beat keeps it from stalling
    left, right = ends(s["count"], crooked)
    length = left + right
    if h.note:
        s["goal"] += 0.34
    s["goal"] = min(length, s["goal"] + beats * 0.09 * alive * (1 - s["calm"]))
    ease("pen", s["goal"], 0.22)
    if s["goal"] >= length:
        s["rest"] += beats
    pick, p = s["smiles"][s["count"] % 4]
    q = p - 2.5 + left  # 0 at the left tip
    if s["old"] is not None:  # the new smile rubs the last one out, from its left tip to its right
        was, a, b = s["old"]
        i, r = s["smiles"][was % 4]
        scar = stroke(r - 2.5, -a + (a + b) * s["pen"] / length, b) * 0.75 * (1 - 0.7 * s["calm"]) * (0.2 + 0.8 * alive)
        rgb[i] += (scar * m.light)[:, None] * c["rust"]
    if m.drops % 2:  # after a chorus it's drawn with both hands, from the lip out to the tips
        q = np.where(q < left, (left - q) / left, (q - left) / right) * length
        on = stroke(q, -1.0, s["pen"])
    else:
        on = stroke(q, 0.0, s["pen"])
    nib = np.clip(1.5 - np.abs(q - s["pen"]) / (0.07 + 0.09 * s["heat"]), 0, 1)
    fresh = np.exp(-np.maximum(s["pen"] - q, 0) / 0.5)
    glow = on * (0.38 + 0.24 * h.shine + 0.22 * m.drive + 0.4 * s["heat"] * fresh) * (1 - 0.6 * s["calm"]) * (0.15 + 0.85 * alive)
    glow = np.maximum(glow, nib * (0.3 + 0.7 * s["heat"]) * (0.3 + 0.7 * alive))
    rgb[pick] = rgb[pick] * (1 - on[:, None]) + (glow * m.hero_light**2)[:, None] * c["chalk"]
    if s["rest"] > 2.5:
        s["old"] = (s["count"], left, right)
        s["count"] += 1
        s.update(pen=0.0, goal=0.0, rest=0.0)
