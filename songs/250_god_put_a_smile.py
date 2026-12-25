"""One crooked chalk smile, drawn on a mountain over and over, higher up each time.

THE SMILE is a single bent line: a bottom rail with its ends turned up the two posts, one end always
higher than the other. In the verses the guitar and voice hold the pen, so each note draws the next
stretch, with a hot nib at the front. When it's done it cools to a rust scar, and the next one starts on the
next side and reaches further up, until its ends bend back over the top of the cube.
THE MOUNTAIN is a lopsided cone in cold slate, seen only where the frame cuts its skin. It
grows a notch with each smile, and the kick nudges it.
BREAKDOWN: no pen. A thin tilted bowl, the smile with no face, floats up through the dark.
THE DROP: the peak is thrown up through the roof in rust while two grins, back to back, split open from
the middle of the lip and run up the posts. Then their corners
seesaw on the beat, and every note is a wink sliding from the lip to a tip. The second drop has
rust frowns hanging from the sides between, and the jaws bite past each other. In the third the line
never lifts: one long crooked ridge, post, rail, post, rail, crawls round the whole mountain.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score, skin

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
    ridge = []
    for k, b in enumerate(BASE):
        ridge += [b, b + 2] if k % 2 == 0 else [b + 2, b]
    return {"hero": Hero("lead", 330, 950), "score": Score(), "at": Place(cube), "xyz": cube.xyz,
            "smiles": smiles, "frowns": frowns, "ridge": _line(cube, ridge + ridge[:1]),
            "count": 0, "pen": 0.0, "goal": 0.0, "rest": 0.0, "heat": 0.0, "old": None, "old_for": 99.0,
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
        s.update(old=None, pen=0.0, goal=0.0, rest=0.0, count=0)
    if m.drop:
        s["winks"].clear()
        s.update(old=None, pen=0.0, goal=0.0, rest=0.0, count=0, crawl=0.0)
    ease = lambda n, to, len_: s.__setitem__(n, s[n] + (to - s[n]) * (1 - np.exp(-beats / len_)))
    s["heat"] = 1.0 if h.note else s["heat"] * np.exp(-beats / 0.7)
    chorus = m.storm > 0.6
    ease("calm", float(m.calm > 6 and not chorus), 2.0)

    # The mountain: a cone with its top off to one side, up a notch with every smile
    ease("peak", -0.55 + 0.24 * (s["count"] % 8) if not chorus else 0.55 + 0.35 * np.sin(m.since * np.pi / 16), 1.0)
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
        rgb += (skin(bowl, 0.16) * 0.7 * s["calm"] * (0.4 + 0.6 * h.level))[:, None] * c["ice"]
    rgb *= m.light

    if chorus:
        wide = 1 - 0.65 * np.exp(-m.since / 0.45)  # splits open from the middle of the lip
        if ear.beat:
            s["to"] = -s["to"]
        ease("lean", s["to"], 0.16)
        lean = 0.42 * crooked * s["lean"]
        act = (m.drops - 1) % 3 if m.drops else 0
        turn = int(min(m.since, 900) // 8) if m.drops else m.scene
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
            long = 5.6 * wide + 0.4
            on = np.clip((long - tail) / 0.03, 0, 1)
            nib = np.clip((0.45 + 0.5 * s["heat"] - tail) / 0.05, 0, 1)
            col = c["rust"] + (c["chalk"] - c["rust"]) * np.clip((3.2 - tail) / 0.04, 0, 1)[:, None]
            rgb[pick] = rgb[pick] * (1 - on[:, None]) + on[:, None] * col * (0.75 + 0.25 * ear.thump + 0.3 * nib)[:, None]
            for go, side in s["winks"]:
                hit = np.clip(1.5 - np.abs(tail - 3.2 - side * go) / 0.09, 0, 1) * on
                rgb[pick] += hit[:, None] * c["ice"]
        else:
            both = [(s["smiles"][(turn + k) % 4], lean, 1.25, c["chalk"], c["rust"]) for k in (0, 2)]
            if act == 1:
                both = [(line, tip, 1.05, body, end) for line, tip, _, body, end in both]
                both += [(s["frowns"][(turn + k) % 4], lean, 0.85, c["rust"], c["ice"]) for k in (1, 3)]
            for j, ((pick, p), tip, reach, body, end) in enumerate(both):
                q = p - 2.5
                left, right = wide * (reach - tip), wide * (reach + tip)
                on = stroke(q, -left, right)
                last = np.maximum(np.clip((q - right + 0.22) / 0.03, 0, 1), np.clip((0.22 - left - q) / 0.03, 0, 1))
                col = body + (end - body) * last[:, None]
                glow = 0.7 + 0.3 * ear.thump
                rgb[pick] = rgb[pick] * (1 - on[:, None]) + (on * glow)[:, None] * col
                for go, side in s["winks"]:
                    hit = np.clip(1.5 - np.abs(q - side * go) / 0.10, 0, 1)
                    rgb[pick] += hit[:, None] * (c["ice"] if j < 2 else c["chalk"])
        rgb *= m.hero_light
        return

    # The pen. Notes push it, and the beat keeps it from stalling
    left, right = ends(s["count"], crooked)
    length = left + right
    if h.note:
        s["goal"] += 0.34
    s["goal"] = min(length, s["goal"] + beats * 0.09 * alive * (1 - s["calm"]))
    ease("pen", s["goal"], 0.22)
    s["old_for"] += beats
    if s["goal"] >= length:
        s["rest"] += beats
    pick, p = s["smiles"][s["count"] % 4]
    q = p - 2.5 + left  # 0 at the left tip
    if s["old"] is not None and s["old_for"] < 12:
        was, a, b = s["old"]
        i, r = s["smiles"][was % 4]
        scar = stroke(r - 2.5, -a, b) * 0.55 * (1 - s["old_for"] / 12) ** 1.4
        rgb[i] += (scar * m.light)[:, None] * c["rust"]
    on = stroke(q, 0.0, s["pen"])
    nib = np.clip(1.5 - np.abs(q - s["pen"]) / (0.07 + 0.09 * s["heat"]), 0, 1)
    fresh = np.exp(-np.maximum(s["pen"] - q, 0) / 0.5)
    glow = on * (0.26 + 0.24 * h.shine + 0.5 * s["heat"] * fresh) * (1 - 0.6 * s["calm"]) * (0.15 + 0.85 * alive)
    glow = np.maximum(glow, nib * (0.3 + 0.7 * s["heat"]) * (0.3 + 0.7 * alive))
    rgb[pick] = rgb[pick] * (1 - on[:, None]) + (glow * m.hero_light)[:, None] * c["chalk"]
    if s["rest"] > 2.5:
        s["old"], s["old_for"] = (s["count"], left, right), 0.0
        s["count"] += 1
        s.update(pen=0.0, goal=0.0, rest=0.0)
