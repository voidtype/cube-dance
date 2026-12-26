"""Problems, as knots. One cherry-red cord winds itself round a post in loose coils. Every sung note is a
tug meant to loosen it, and every tug pulls the coils shorter and tighter until there's a hot hard lump;
then the cord runs along a rail and starts on another post, leaving the lump behind. In a breakdown the
coils hang slack and turn slowly. The drop is one white blade through the whole frame: the cord is cut, and
its loose ends crack from edge to edge about their corners, recoiling on each kick. Then, being problems,
they tie themselves up again, two at a time. After the second cut they knot round the rails as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Problems", "artist": "Mat Zo/OLAN", "bpm": 128.0, "seconds": 348}
SWATCHES = {"cherry": "#f0001e", "wine": "#6a0018", "tight": "#ff5a3c", "blade": "#f2f7ff"}
HALF = 1.3


def setup(cube):
    ways = {}
    for a in range(8):
        for bit in (4, 2, 1):
            idx, u = cube.route(a, a ^ bit)
            axis = (4, 2, 1).index(bit)
            p, q = (cube.xyz[idx][:, j] - cube.corner_xyz[a][j] * 1.15 / HALF for j in range(3) if j != axis)
            ways[a, a ^ bit] = idx, u.astype(np.float32), (np.arctan2(p, q) / (2 * np.pi)).astype(np.float32)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "ways": ways, "rng": cube.rng,
            "knots": [], "old": [], "ends": [], "cut": 9.0, "tilt": np.array([0.5, 0.8, 0.33]), "turn": 0.0,
            "jerk": 0.0, "last": 0, "loose": 0.0}


def coil(way, mid, half, turns, spin, thick):
    """A cord wound round an edge: hard-sided stripes between mid-half and mid+half."""
    idx, u, angle = way
    off = u - mid
    phase = (angle + turns * off / (2 * half) + spin) % 1.0
    line = np.clip((thick - np.abs(phase - 0.5)) * 14, 0, 1)
    return line * np.clip((half - np.abs(off)) * 40, 0, 1)


def new_knot(s, both):
    """Pick an edge to tie round, never one that already has a knot."""
    r = s["rng"]
    busy = {frozenset(k["way"]) for k in s["knots"] + s["old"]}
    at = s["last"]
    for _ in range(12):
        a = at ^ int(r.choice([4, 1, 5]))
        b = a ^ (int(r.choice([4, 2, 1])) if both else 2)
        if frozenset((a, b)) not in busy:
            break
    s["knots"].append({"way": (a, b), "from": at, "wrap": 0.0, "tug": 0.0, "goal": 0.0, "mid": 0.35 + 0.3 * r.random(),
                       "hot": 0.0})
    s["last"] = a


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, r = s.ear, f.dt / s.span, st["rng"]
    if f.discontinuity:
        st["knots"].clear(), st["old"].clear(), st["ends"].clear()
        st["cut"] = 9.0
    alive = min(1.0, 3 * f.energy)
    calm = s.drive < 0.5
    raging = s.storm > 0.6 and s.since < 400
    lash = raging and s.scene % 3 != 1
    st["turn"] += beats * (0.03 if calm else 0.0)
    st["jerk"] *= np.exp(-beats / 0.35)
    if h.note:
        st["jerk"] = 1.0

    # --- the blade ------------------------------------------------------------
    again = lash and ear.beat and s.since > 4 and (ear.beats - s._began) % 16 == 0
    if s.drop or again:
        st["cut"] = 0.0
        n = np.array([r.choice([-1, 1]) * (0.35 + 0.4 * r.random()), 0.8, r.choice([-1, 1]) * (0.2 + 0.5 * r.random())])
        st["tilt"] = n / np.linalg.norm(n)
        if s.drop:
            st["knots"].clear(), st["old"].clear()
            first = int(r.integers(8))
            st["ends"] = [{"at": k, "bit": (4, 2, 1)[(j + first) % 3], "out": 0.9, "v": 0.0, "go": 0.0}
                          for j, k in enumerate((0, 3, 5, 6, 1, 6, 4))]
    st["cut"] += beats

    # --- knots ------------------------------------------------------------------
    if not lash:
        many = 3 if raging else 2 if s.drops > 1 else 1
        while len(st["knots"]) < many:
            new_knot(st, s.drops > 1)
        pull = h.note or raging and (ear.beat or ear.snap)
        for k in st["knots"]:
            k["wrap"] = min(1.0, k["wrap"] + beats / (3.0 if calm else 0.6 if raging else 1.5))
            if pull and k["wrap"] > 0.9:
                k["goal"] += 0.055 if calm else 0.12
                k["hot"] = 1.0
        for k in [k for k in st["knots"] if k["goal"] >= 1.0]:
            st["knots"].remove(k)
            k["age"] = 0.0
            st["old"] = st["old"][-3:] + [k]
    elif st["knots"]:  # cut free: whatever was being tied is left to fade
        st["old"] = (st["old"] + [{**k, "age": 0.0, "wrap": 1.0} for k in st["knots"]])[-4:]
        st["knots"].clear()
    for k in st["knots"] + st["old"]:
        k["tug"] += (min(k["goal"], 1) - k["tug"]) * (1 - np.exp(-beats / 0.12))
        k["hot"] *= np.exp(-beats / 0.5)
        tug, way = k["tug"], st["ways"][k["way"]]
        half = 0.46 * (1 - tug) + 0.075
        mid = 0.5 + (k["mid"] - 0.5) * tug
        gone = 1.0
        if "age" in k:
            k["age"] += beats
            gone = 0.8 * np.exp(-max(0, k["age"] - 8) / 12)
        # it winds on from the end the cord came in by, and shivers when it's pulled
        coils = coil(way, mid, half, 3.0, st["turn"] + 0.10 * st["jerk"] * np.sin(40 * k["hot"]), 0.23 + 0.30 * tug**2)
        coils = np.maximum(coils, 0.10 * (np.abs(way[1] - mid) < half)) * (way[1] < k["wrap"] * 1.05)
        tone = c["cherry"] * (0.55 + 0.45 * tug) + c["tight"] * (0.7 * k["hot"])
        light = alive * gone * s.hero_light * (0.95 + 0.4 * k["hot"]) * (0.75 if calm else 1.0)
        rgb[way[0]] += tone * (coils * light)[:, None]
        # the rest of the cord: taut and thin, from the last post to this one
        a, b = k["from"], k["way"][0]
        steps = [bit for bit in (4, 1, 2) if (a ^ b) & bit]
        for i, bit in enumerate(steps):
            w = st["ways"][a, a ^ bit]
            a ^= bit
            reach = np.clip(k["wrap"] * 2.5 - i, 0, 1)
            thin = coil(w, 0.5, 0.5, 1.5, st["turn"], 0.19) * (w[1] < reach)
            rgb[w[0]] += c["wine"] * (thin * light * (0.8 + st["jerk"]))[:, None]

    # --- loose ends -------------------------------------------------------------------
    st["loose"] += (lash - st["loose"]) * (1 - np.exp(-beats / (0.05 if lash else 2.5)))
    if st["loose"] > 0.03 and st["ends"]:
        kick, hang = ear.beat and lash, alive * st["loose"]
        for j, e in enumerate(st["ends"]):
            if kick and (ear.beats + j) % 2 == 0:
                # cracks over to another edge of the same corner, and now and then to a new corner
                old = e["bit"]
                if s.drops > 1 and r.random() < 0.4:
                    e["at"] ^= old
                e["bit"] = int(r.choice([q for q in (4, 2, 1) if q != old]))
                e["out"], e["v"], e["go"] = 0.05, 5.5, 0.0
            e["v"] += beats * (-38 * (e["out"] - 0.55) - 4.5 * e["v"])
            e["out"] = float(np.clip(e["out"] + beats * e["v"], 0.02, 0.98))
            e["go"] += beats
            w = st["ways"][e["at"], e["at"] ^ e["bit"]]
            out = e["out"]
            body = coil(w, out / 2, out / 2 + 0.01, 3.0 * out, -1.2 * e["go"], 0.30)
            body = np.maximum(body, 0.12 * (w[1] < out))
            crack = np.exp(-e["go"] / 0.5)
            rgb[w[0]] += c["cherry"] * (body * hang * (1.0 + 0.3 * crack))[:, None]
            tip = np.clip(1.5 - np.abs(w[1] - out) * 26, 0, 1)
            rgb[w[0]] += (c["tight"] + (c["blade"] - c["tight"]) * crack) * (tip * hang * (0.5 + crack))[:, None]
        # the voice pulls a red-hot loop tight round every corner a cord hangs from
        if h.shine > 0.05:
            for e in st["ends"]:
                rgb[f.cube.corner[e["at"]]] += c["tight"] * (0.55 * h.shine * h.level * hang)

    rgb *= s.light
    if st["cut"] < 1.4:
        big = 1.0 if s.since < 2 else 0.6
        place = f.cube.xyz @ st["tilt"].astype(np.float32)
        front = 2.0 - 4.0 * min(1.0, st["cut"] / 0.9)
        if s.since < 2:
            rgb *= (0.1 + 0.9 * (place > front))[:, None]
        steel = np.clip(1.5 - np.abs(place - front) / 0.10, 0, 1)
        wake = np.clip(1 - (place - front) / 0.7, 0, 1) * (place > front) * 0.18
        rgb += c["blade"] * ((steel + wake) * big * np.clip((1.4 - st["cut"]) * 3, 0, 1))[:, None]
