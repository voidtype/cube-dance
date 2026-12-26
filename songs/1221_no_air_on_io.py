"""A volcano on Io, seen from low down, with no air to bend anything it throws. A black vent under the floor coughs:
blood orange at the root, then a tall umbrella of sulphur opens under the roof from the middle of every side, runs over
the edge and rains straight down the posts to land in one perfect ring. Each growl throws it wider, act by act. In the
quiet the crust only smoulders and Jupiter's bands slide by overhead. Then the vent chokes. The drop splits the crust
along all four bottom edges and four fountains climb the posts and meet head on under the roof. On the second drop the
fountains take turns and leave blue frost up there, on the third both kinds of eruption cross each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Big Blow - Original Mix", "artist": "Teddy Killerz", "bpm": 171.96, "seconds": 335}
SWATCHES = {"blood": "#c80f02", "lava": "#ff4a00", "sulphur": "#ffd21c", "pale": "#fff3a0", "ochre": "#b06a08",
            "frost": "#3f6bff", "jove": "#d98f5c", "cream": "#e8cfa8"}


def blend(at, stops, colours):
    return np.stack([np.interp(at, stops, [c[k] for c in colours]) for k in range(3)], 1).astype(np.float32)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = (np.abs(x) > 0.94) & (np.abs(z) > 0.94) & (np.abs(y) < 1.0)
    roof = (y > 0) & ~post
    floor = (y < 0) & ~post
    mid = np.minimum(np.abs(x), np.abs(z))  # 0 in the middle of a side, 1.3 at its corners
    high = np.clip((y + 1.3) / 2.6, 0, 1)
    # When an umbrella gets to each light, in beats after the cough: vent, roof, down the posts, the ring
    fall = np.where(roof, 0.35 + 0.75 * mid / 1.3, np.where(post, 1.1 + 1.1 * np.sqrt(1 - high), 2.15 + 0.7 * (1 - mid / 1.3)))
    fall = np.where(floor & (mid < 0.45), 0.25 * mid / 0.45, fall).astype(np.float32)
    # And a fountain: along the crack, up the posts, in along the roof until the two halves meet
    rise = np.where(floor, 0.3 * mid / 1.3, np.where(post, 0.3 + 0.6 * high ** 1.3, 0.9 + 0.5 * (1 - mid / 1.3))).astype(np.float32)
    rng = cube.rng
    run = np.where(np.abs(z) > np.abs(x), x, z)
    jag = np.sin(run * 9 + 3 * z) + np.sin(run * 23 + 11 * y) + 0.8 * np.sin(run * 41 + 5 * x)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube), "fall": fall, "rise": rise,
            "dust": np.where(z > 0, cube.rng.random(cube.n), 0).astype(np.float32), "seams": z[floor] > -0.94,
            "post": post, "fore": post & (z > 0), "high": high, "mid": mid, "grain": rng.random(cube.n).astype(np.float32),
            "low": np.flatnonzero(floor), "jag": jag[floor].astype(np.float32), "lm": mid[floor], "lrun": run[floor],
            "top": np.flatnonzero(roof), "trun": (x[roof] + 0.35 * z[roof]), "tm": mid[roof],
            "side": np.where(x > 0, 1, 0), "tone": None,
            "coughs": [], "jets": [], "beat": 0.0, "last": 9.0, "slow": 0.0, "crack": 0.0, "frost": 0.0,
            "head": 0.0, "turn": 0, "clash": 0.0}


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if m["tone"] is None:
        m["tone"] = (blend(m["fall"], [0, 0.3, 0.4, 1.1, 2.1, 2.2, 2.9],
                           [c["blood"], c["lava"], c["pale"], c["sulphur"], c["ochre"], c["sulphur"], c["lava"]]),
                     blend(m["rise"], [0, 0.35, 0.65, 0.95, 1.4], [c["blood"], c["blood"], c["lava"], c["sulphur"], c["pale"]]))
    if f.discontinuity:
        m["coughs"], m["jets"] = [], []
        m["crack"] = m["frost"] = m["head"] = 0.0
    alive = min(1.0, 4 * f.energy)
    m["beat"] += beats
    m["last"] += beats
    raging = s.drops > 0 and s.storm > 0.3
    kind = (s.drops - 1) % 3 if raging else -1
    choke = float(np.clip((s.togo - 1) / 7, 0, 1))  # the vent blocks up just before a drop
    act = min(4, s.opened // 32)

    if s.drop:
        m["coughs"], m["crack"], m["clash"] = [], 1.0, 0.0
        m["jets"] = [[0.0, 2, 1.0, 0.95]]
    # --- what goes off, and why
    m["slow"] += beats
    cough = 0.0
    if h.note and m["last"] > (1.7 if raging else 1.4):
        cough = (1.7 + 0.4 * act + 0.6 * h.pitch) if not raging else 3.0
    elif ear.snap and s.drive > 0.4 and m["last"] > (1.7 if raging else 1.4):
        cough = 1.4 + 0.35 * act if not raging else 3.0
    elif m["slow"] > 8 and s.drive < 0.4:
        cough = 3.0  # in the quiet it still coughs every two bars
    if cough and choke > 0.05:
        m["coughs"] = m["coughs"][-4:] + [[0.0, cough * (0.3 + 0.7 * choke), 0.6 if raging and kind == 0 else 1.0]]
        m["last"] = m["slow"] = 0.0
    if ear.beat and s.drive > 0.4 and not s.drop:
        m["turn"] += 1
        way = 2
        if raging and (kind == 1 or s.scene % 2 == 1):
            way = m["turn"] % 2  # left and right take turns
        size = 1.0 if raging else 0.35 + 0.08 * act
        m["jets"] = m["jets"][-4:] + [[0.0, way, size * (0.4 + 0.6 * choke), 0.32]]

    # --- umbrellas: a hard leading edge, then dust that thins out behind it
    gold = np.zeros(f.cube.n, np.float32)
    slow = 1.0 if s.drive > 0.4 else 0.45  # it hangs, when there's no beat
    for one in m["coughs"]:
        one[0] += beats * slow * 1.05
        e = one[0] - m["fall"]
        on = (e > 0) & (m["fall"] < one[1])
        gold = np.maximum(gold, on * one[2] * np.where(e < 0.24, 1.0, (0.62 - 0.6 * e) * (m["dust"] > 0.5 + e * 0.6)))
    m["coughs"] = [v for v in m["coughs"] if v[0] < 4.2]
    rgb += m["tone"][0] * (np.clip(gold, 0, 1) * alive)[:, None]

    # --- fountains: up from the crack on every kick
    fire = np.zeros(f.cube.n, np.float32)
    for one in m["jets"]:
        one[0] += beats
        e = one[0] - m["rise"]
        reach = 0.3 + 0.6 * one[2] if one[2] < 0.95 else 2.0
        on = (e > 0) & (m["rise"] < reach)
        if one[1] < 2:
            on = on & ((m["side"] == one[1]) | (m["mid"] < 0.08))
        fire = np.maximum(fire, on * np.clip((one[3] - e) / 0.16, 0, 1))
        if one[1] == 2 and one[2] > 0.95 and one[0] >= 1.4 > one[0] - beats:
            m["clash"] = 1.0
    m["jets"] = [v for v in m["jets"] if v[0] < 2.4]
    # The growl holds the fountains up: how open it is sets how high they stand
    stand = (0.12 + 0.6 * h.level * (0.45 + 0.55 * h.pitch)) if raging else 0.10 + 0.05 * act
    stand *= s.drive * choke
    m["head"] += (stand - m["head"]) * (1 - np.exp(-beats / 0.15))
    body = m["fore"] & (m["high"] < m["head"] + 0.05 * m["grain"])
    fire = np.maximum(fire, body * (0.60 + 0.25 * h.level))
    rgb += m["tone"][1] * (fire * alive * (1.0 if raging else 0.8))[:, None]

    # --- the crust: black, with jagged seams that open from the middle of every side
    goal = 1.0 if raging else 0.30 + 0.09 * act
    m["crack"] += (goal * (0.35 + 0.65 * choke) - m["crack"]) * (1 - np.exp(-beats / 2.0))
    i = m["low"]
    breath = 0.5 + 0.5 * np.sin(m["beat"] * 0.4 + 2 * m["lrun"])
    seam = np.abs(m["jag"] + 0.5 * np.sin(m["beat"] * 0.13 + m["lrun"])) < 0.18 + 0.42 * m["crack"] * (0.4 + 0.7 * h.level)
    wide = m["lm"] < 1.35 * m["crack"] + 0.1
    heat = seam * wide * m["seams"] * (0.22 + 0.25 * breath + 0.45 * h.level) * (1.0 if raging else 0.75)
    rgb[i] += (heat * alive)[:, None] * (c["blood"] + (c["lava"] - c["blood"]) * h.level)

    # --- where the fountains meet, and the frost that stays up there
    j = m["top"]
    m["clash"] *= np.exp(-beats / 0.5)
    if m["clash"] > 0.03 and raging:
        burst = np.clip((0.15 + 0.75 * (1 - m["clash"]) - m["tm"]) * 20, 0, 1) * m["clash"]
        rgb[j] += (0.8 * burst * alive)[:, None] * c["pale"]
    m["frost"] += ((1.0 if raging and kind >= 1 else 0.0) - m["frost"]) * (1 - np.exp(-beats / 6.0))
    if m["frost"] > 0.03:
        ice = (m["grain"][j] < 0.75) & (np.sin(m["trun"] * 7 + 0.15 * m["beat"]) > -0.1)
        rgb[j] += (0.65 * m["frost"] * ice * (1 - 0.8 * np.minimum(1, gold[j] + fire[j])) * alive)[:, None] * c["frost"]

    # --- nothing but Jupiter overhead while it rests
    rest = float(np.clip((0.5 - s.drive) * 4, 0, 1)) * choke
    if rest > 0.02:
        belts = np.sin(m["trun"] * 3.1 - m["beat"] * 0.12) + 0.6 * np.sin(m["trun"] * 7.3 - m["beat"] * 0.12 + 1)
        rgb[j] += ((0.34 * rest * alive) * (belts > 0.35))[:, None] * c["jove"] + ((0.26 * rest * alive) * (belts < -0.7))[:, None] * c["cream"]
    rgb *= s.light * (0.3 + 0.7 * choke)
