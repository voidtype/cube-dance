"""A doctor pumping up a spacesuit.

The four posts are its limbs, slack and creased: short dull cream cushions with dark folds between. Every kick
is a squeeze of the bulb. The cushions swell until the folds are only tight seams, the shoulders and hips
balloon out along the rails, and a tangerine needle climbs across the top edge in front of the crowd. The
voice runs round the limbs as a tangerine cuff. Too stiff to bend, the suit only trembles. Then somebody pops
the glove ring: a white-hot turquoise shock shoots from one top front corner across the whole front in a quarter of a
beat, and the limbs flap empty, whipping from side to side on the beat, before the doctor starts pumping again.
The next pop is the other glove, and the limbs whip top against bottom. Turquoise is only ever seen in a drop:
in the verses a full suit just hisses back down, cream and tangerine, and is pumped up again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "16 - Doctor Pressure (feat. Miami Sound Machine) (Dirty Radio Edit)", "artist": "",
        "bpm": 129.02, "seconds": 204}
SWATCHES = {"cloth": "#d9b77e", "tight": "#fff0cc", "needle": "#ff6a00", "air": "#00e6c8", "deep": "#0064a8", "blaze": "#a0f0ff"}
FOLDS = 5


def setup(cube):
    g = Place(cube)
    post = np.isin(g.edge, (0, 2, 4, 6))
    spot = np.clip(g.up, 0, 0.9999) * FOLDS
    crease = np.abs(spot % 1 - 0.5) * 2  # 0 in the middle of a cushion, 1 in a fold
    limb = (g.x > 0) * 2 + (g.z > 0)
    xyz = cube.xyz.astype(np.float32)
    pops = [np.linalg.norm(xyz - np.array([x * 1.3, 1.3, 1.3], np.float32), axis=1).astype(np.float32) for x in (1, -1)]
    # Along the rails: metres from the nearest corner, for the shoulders and hips
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "post": post, "crease": crease.astype(np.float32),
            "limb": limb, "arm": (g.arm * 1.3).astype(np.float32), "pops": pops,
            "front": np.where(g.z > 0.5, 1.0, 0.6).astype(np.float32),
            "suit": np.select([g.z > 0.5, g.z > -0.7], [1.0, 0.6], 0.0).astype(np.float32), "dial": g.edge == 10,
            "side": np.sign(g.x), "face": np.where(np.abs(g.x) > np.abs(g.z), np.sign(g.x), np.sign(g.z)),
            "load": 0.1, "shown": 0.1, "squeeze": 9.0, "loose": 99.0, "count": 0, "glove": 1, "go": 0.0,
            "leak": False, "cuffs": [], "flap": 0.0, "whip": 9.0, "way": 1.0}


def pop(st, glove):
    st["loose"], st["count"], st["load"], st["leak"] = 0.0, 0, 0.0, False
    st["glove"], st["whip"] = glove, 0.0
    st["cuffs"].clear()


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        st["load"] = st["shown"] = 0.1
        st["loose"], st["count"], st["squeeze"], st["leak"] = 99.0, 0, 9.0, False
        st["cuffs"].clear()
    alive = min(1.0, 3 * f.energy)
    goal = max(s.storm, min(1.0, 1.2 * s.drive)) if alive > 0.3 else 0.0
    st["go"] += (goal - st["go"]) * (1 - np.exp(-beats / 1.5))
    go = max(st["go"], float(s.since < 16))
    hush = float(np.clip((12 - s.togo) / 5, 0, 1)) if s.since > 4 else 0.0

    # --- the bulb ---------------------------------------------------------------------------
    st["loose"] += beats
    st["squeeze"] += beats
    empty = st["loose"] < 16
    squeeze = ear.beat and go > 0.35 or ear.kick or (h.note and go < 0.35 and st["squeeze"] > 1.5)
    if squeeze and alive > 0.12 and not empty:
        st["squeeze"] = 0.0
        st["count"] += 1
        if not st["leak"]:
            st["load"] = min(1.0, st["load"] + (1 / 15 if go > 0.35 else 1 / 24))
    if s.drop:
        pop(st, (s.drops - 1) % 2)
        empty = True
    elif st["count"] >= 16 and ear.beat and s.togo > 16 and s.storm > 0.7:
        pop(st, st["glove"] ^ 1)  # sixteen squeezes, then the ring goes again, but only in a storm
        empty = True
    elif st["count"] >= 18 and s.storm <= 0.7 and s.togo > 24:
        st["leak"], st["count"] = True, 0  # in a verse it only hisses back down
    if st["leak"]:
        st["load"] -= beats / 8
        if st["load"] < 0.12:
            st["leak"], st["count"] = False, 0
    st["shown"] += (st["load"] - st["shown"]) * (1 - np.exp(-beats / (0.10 if st["load"] > st["shown"] else 0.4)))
    puff = np.exp(-st["squeeze"] / 0.35)
    p = st["shown"]
    slack = min(1.0, st["loose"] / 16) ** 8 if empty else 1.0  # how far the cloth has settled again

    # --- the limbs: cushions that swell until the folds are seams --------------------------------
    full = 0.24 + 0.66 * p + 0.10 * puff
    tremble = 1 - 0.18 * p * p * (0.5 + 0.5 * np.sin(st["squeeze"] * 25 + st["limb"] * 2))
    cushion = np.clip((full - st["crease"]) * 9, 0, 1) * st["post"]
    cloth = cushion * (0.30 + 0.38 * p + 0.35 * puff) * tremble
    tight = np.clip(1.5 - np.abs(st["crease"] - full) / 0.10, 0, 1) * st["post"] * (p * 0.9 + 0.4 * puff)
    # shoulders and hips balloon out along the rails, in rings
    reach = 0.32 + 0.52 * p + 0.10 * puff
    bulge = np.clip((reach - st["arm"]) * 12, 0, 1) * ~st["post"]
    pleat = 0.25 + 0.75 * (np.cos(st["arm"] * 21) > -0.45 + 0.6 * (1 - p))
    cloth = cloth + bulge * pleat * p * (0.38 + 0.30 * puff)
    tight = tight + np.clip(1.5 - np.abs(st["arm"] - reach) / 0.05, 0, 1) * ~st["post"] * p
    held = slack * (1 - 0.42 * p)  # a full suit is stiff and dull, so the pop has somewhere to go
    cloth, tight = (v * held * st["suit"] for v in (cloth, tight))

    # --- the glove ring goes ---------------------------------------------------------------------
    air = deep = blaze = np.zeros(g.n, np.float32)
    if empty:
        away, t = st["pops"][st["glove"]], st["loose"]
        front = 0.5 + t * 15  # metres: right across the front in a quarter of a beat
        behind = front - away
        head = np.clip(1 - np.abs(behind - 0.35) / 0.45, 0, 1)
        wake = (behind > 0) * np.exp(-max(0.0, t - 0.25) / 0.5)
        gush = np.clip(1 - away / (1.7 - 0.09 * t), 0, 1) * (np.sin(away * 13 - t * 14) > -0.1)
        # the limbs whip: a wave runs down each one, thrown to the other side on every beat
        if ear.beat or ear.kick and st["whip"] > 0.5:
            st["whip"], st["way"] = 0.0, -st["way"]
        st["whip"] += beats
        st["flap"] += beats * 0.5
        snap = np.exp(-st["whip"] / 0.45)
        bend = np.sin(6.0 * g.up + 6.283 * st["flap"] + st["limb"] * 1.3)
        lean = np.clip(0.5 + 3.5 * (bend * 0.8 + st["way"] * (np.sign(g.y) if st["glove"] else st["side"]) * 0.6), 0, 1)
        body = np.where(g.z > 0.5, 1.0, 0.45) * (front > away)
        flap = lean * st["post"] * body
        # and the rails gust along with them
        gust = np.sin(st["arm"] * 5.0 - 6.283 * st["flap"] * 2 + st["limb"]) > 0.1
        blow = gust * ~st["post"] * (0.45 + 0.55 * snap) * (st["suit"] > 0) * body
        left = 1 - slack
        air = np.maximum(np.maximum(np.maximum(head, wake), gush * 0.9), np.maximum(flap, blow)) * left * st["front"]
        deep = (1 - lean) * st["post"] * body * 0.8 * left * (g.z > 0.5)
        blaze = np.maximum(head, np.maximum(0.7 * wake, 0.95 * snap * np.maximum(flap, 0.7 * blow))) * left * (g.z > 0.5)

    paint = np.stack((c["cloth"], c["tight"], c["air"], c["deep"], c["blaze"])).T.astype(np.float32)
    rgb += (paint @ np.stack((cloth, tight, air, deep, blaze)).astype(np.float32)).T * (alive * s.light * (1 - 0.85 * hush))

    # --- the needle climbs the top edge, and the voice is a cuff round the limbs ---------------------
    at = -0.92 + 1.84 * min(1.0, p + 0.05 * puff) + 0.02 * np.sin(st["squeeze"] * 30) * p
    if empty:
        at = 0.92 - 8 * st["loose"]  # it drops right off the dial
    needle = st["dial"] * (np.clip(1.5 - np.abs(g.x - at) / 0.06, 0, 1) * 1.2 + (g.x < at) * 0.30 * (g.x > -1))
    if h.note and alive > 0.12:
        st["cuffs"] = (st["cuffs"] + [[0.0, 0.12 + 0.76 * float(np.clip(h.pitch, 0, 1))]])[-3:]
    cuff = np.zeros(g.n, np.float32)
    for one in st["cuffs"]:
        one[0] += beats
        band = np.clip(1.5 - np.abs(g.up - one[1]) / (0.05 + 0.03 * min(1.0, one[0])), 0, 1)
        cuff = np.maximum(cuff, band * max(0.0, 1 - one[0] / 1.5))
    st["cuffs"] = [x for x in st["cuffs"] if x[0] < 1.5]
    hot = np.maximum(needle, cuff * st["post"] * st["suit"]).astype(np.float32)
    rgb *= (1 - 0.85 * np.minimum(1, hot))[:, None]
    rgb += np.outer(hot, c["needle"]).astype(np.float32) * (alive * s.hero_light)
