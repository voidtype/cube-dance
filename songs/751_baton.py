"""A relay on a wet backstreet at night. Four runners, a post each. One peach baton goes round between them: up the
runner's post, over the top to the next, down into the waiting hand, and at each exchange both hands flare. Every
sung line makes the baton burn brighter and grow. Below it blue puddles lie along the kerb and mirror it upside
down, breaking into ripples when it passes over. In the breakdown the street is empty: only the baton, its reflection
and sodium lamps buzzing on one by one. At the drop the last hand misses: the baton hits the kerb and the whole street splashes up the posts. It is
scooped up on the next beat and from then on it is a bar of white light half a post long, handed on to the next post on
every beat, leaving that post glowing peach behind it while the wet kerb lights up under whoever catches it. By the
second drop it has been handed on so often that two teams race it, always on opposite posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back To The Street (Nu_Tone Remix) [feat. Philippa Hanna]", "artist": "Bcee", "bpm": 174.0, "seconds": 311}
SWATCHES = {"baton": "#ff9a62", "flare": "#ffe6cc", "puddle": "#1478ff", "wet": "#4cd0ff", "lamp": "#ff5a00"}
KNOBS = {"pace": Knob(1.0, 0.4, 2.0), "rain": Knob(1.0, 0, 1.5)}
PADS = {"handover": Pad("fire", "flare"), "splash": Pad("fire", "wet")}


def setup(cube):
    g = Place(cube)
    for name, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            setattr(g, name, v.astype(np.float32))
    big = np.maximum(np.abs(g.x), np.abs(g.z)) + 1e-6
    a, b = g.x / big, g.z / big
    # 0-4 round the square, whole numbers at the posts
    lap = np.where(b <= -np.abs(a) + 1e-6, (a + 1) / 2, np.where(a >= np.abs(b) - 1e-6, 1 + (b + 1) / 2,
                   np.where(b >= np.abs(a) - 1e-6, 2 + (1 - a) / 2, 3 + (1 - b) / 2))) % 4
    lap = lap.astype(np.float32)
    leg = np.round(lap).astype(int) % 4
    # Puddles: a few hard-edged pools along the kerb, none the same length
    pool = np.zeros(cube.n, bool)
    for mid, half in ((0.30, 0.17), (0.78, 0.09), (1.42, 0.24), (2.16, 0.12), (2.62, 0.19), (3.35, 0.10), (3.70, 0.14)):
        pool |= np.abs((lap - mid + 2) % 4 - 2) < half
    low, high = g.up < 0.14, g.up > 0.86
    upright = g.post | cube.corners
    posts = [np.flatnonzero(upright & (np.abs((lap - i + 2) % 4 - 2) < 0.13)) for i in range(4)]
    foot = [np.flatnonzero(g.post & (leg == i) & (g.lane < 0.7)) for i in range(4)]
    return {"posts": posts, "foot": foot, "rims": [np.flatnonzero(low), np.flatnonzero(high)], "hero": Hero("voice", 280, 1100), "score": Score(), "at": g, "lap": lap, "leg": leg, "pool": pool & low,
            "low": low, "high": high, "run": 0.0, "last": 0, "hand": np.zeros(4),
            "rings": [], "holder": 0, "pass": 0.0, "crash": 9.0, "warm": np.zeros(4), "fresh": True, "clock": 0.0, "step": 0.0, "burn": 0.0}


def carry(u):
    """The baton after u legs: where round the square, and how high. Up a post, across, and down into the next hand."""
    i, t = int(np.floor(u)), u % 1.0
    if t < 0.28:
        return i % 4, -0.35 + 1.30 * np.sin(t / 0.28 * np.pi / 2)
    if t < 0.72:
        return (i + (t - 0.28) / 0.44) % 4, 0.95
    return (i + 1) % 4, 0.95 - 1.30 * (1 - np.cos((t - 0.72) / 0.28 * np.pi / 2))


def stick(st, where, y, long, wide):
    """The baton itself: upright on a post, lying along the edge anywhere else. Hard ends.
    Returns which lights it could touch and how bright each is."""
    if abs(where - round(where)) < 0.02:
        idx = st["posts"][int(round(where)) % 4]
        return idx, np.clip(1.5 - np.abs(st["at"].y[idx] - y) / long, 0, 1)
    idx = st["rims"][int(y > 0)]
    off = np.abs((st["lap"][idx] - where + 2) % 4 - 2)
    return idx, np.clip(1.5 - off / (long * 0.5), 0, 1) * (np.abs(st["at"].y[idx] - y) < wide)


def race(f, rgb, st, s, alive):
    """The drop: a white bar passed on every beat, the post it left still warm, the kerb lit under the catcher."""
    c, g, ear, beats = f.colour, st["at"], s.ear, f.dt / s.span
    st["pass"] += beats
    if s.drop or st["fresh"]:
        st["holder"], st["pass"], st["fresh"] = 2 if s.drop else st["holder"], 0.0, False
        st["warm"][:] = 0.0
        st["crash"] = 0.0
    elif f.pad["handover"].pressed or (ear.beat and st["pass"] > 0.6) or st["pass"] > 1.35:
        st["warm"][st["holder"]] = 1.0
        if s.scene % 4 == 3:  # a feint: back the other way
            st["holder"] = (st["holder"] - 1) % 4
        else:
            st["holder"] = (st["holder"] + 1) % 4
        st["pass"] = 0.0
    st["crash"] += beats
    t, crash = st["pass"], st["crash"]
    st["warm"] *= np.exp(-beats / 1.1)
    teams = 2 if s.drops >= 2 or s.scene % 2 else 1
    e = 1 - np.exp(-t / 0.16)
    first = crash < 1 and st["warm"].max() < 0.5
    splash = 0.74 * np.exp(-crash / 1.8) + 0.30
    for i, idx in enumerate(st["posts"]):
        y = g.y[idx]
        away = (i - st["holder"]) % 4
        mine = away == 0 or teams == 2 and away == 2
        warm = st["warm"][i] if teams == 1 else max(st["warm"][i], st["warm"][(i + 2) % 4])
        rgb[idx] += c["baton"] * (0.75 * warm * (y > -0.9 + 0.8 * (1 - warm)))[:, None]
        # Water thrown up the foot of every post on every step
        top = -1 + 2 * splash * (0.55 + 0.45 * np.exp(-t / 0.4)) * (0.8 + 0.2 * np.cos(19 * g.lane[idx]))
        wet = (y < top) * (1 - 0.7 * warm) * min(1.0, f.knob["rain"])
        rgb[idx] += (c["puddle"] * 0.55 + c["wet"] * 0.35) * wet[:, None]
        rgb[idx] += c["wet"] * (np.abs(y - top) < 0.06)[:, None]
        if mine:
            mid = 0.95 - 1.75 * min(1.0, crash / 0.5) ** 2 if first else 0.62 - 0.74 * e if st["holder"] % 2 else -0.5 + 0.7 * e
            bar = np.abs(y - mid) < 0.56
            rgb[idx] *= (1 - (np.abs(y - mid) < 0.64))[:, None]
            rgb[idx] += np.float32((1.0, 0.98, 0.94)) * (1.15 * s.hero_light * bar)[:, None]
    # Across the top: the streak it leaves on its way over
    water, high = st["rims"]
    away = np.abs((st["lap"][high] - st["holder"] + 2 + (0.5 if s.scene % 4 != 3 else -0.5)) % 4 - 2)
    if teams == 2:
        away = np.minimum(away, 2 - away)
    if not first:
        rgb[high] += c["flare"] * ((away < 0.5) * 1.1 * np.exp(-t / 0.30))[:, None]
    # The kerb under whoever has it, wide and bright, over standing water
    lap = st["lap"][water]
    off = np.abs((lap - st["holder"] + 2) % 4 - 2)
    if teams == 2:
        off = np.minimum(off, 2 - off)
    under = (off < 0.30 + 0.35 * e) * (0.35 + 0.75 * np.exp(-t / 0.7))
    if first:
        under = np.maximum(under, np.exp(-crash / 1.2))
    ripple = 0.72 + 0.28 * np.sin(24 * lap + 5 * st["clock"])
    rgb[water] += c["wet"] * (under * ripple)[:, None] + c["puddle"] * (st["pool"][water] * (g.up[water] < 0.08) * 0.75)[:, None]
    rgb *= max(0.7, alive)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, lap = st["hero"], st["at"], st["lap"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"], st["fresh"] = [], True
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["clock"] += beats
    raging = s.storm > 0.5 and s.since < 900
    calm = float(np.clip(1.6 - 2.4 * s.drive, 0, 1)) * (s.calm > 3)
    st["fresh"] = st["fresh"] or not raging
    if raging:
        race(f, rgb, st, s, alive)
        st["run"] = float(st["holder"]) + 0.02
        return
    st["burn"] += (max(h.level * h.on, 0.7 * h.shine) - st["burn"]) * (1 - np.exp(-beats / (0.15 if h.on else 0.9)))
    burn = st["burn"]
    st["hand"] *= np.exp(-beats / 0.7)
    st["step"] = 1.0 if ear.beat or ear.kick else st["step"] * np.exp(-beats / 0.35)

    # --- how the baton travels: a leg in four beats, two at the drop, eight in the quiet
    legs = (0.125 + 0.125 * s.drive) * k["pace"]
    st["run"] += way * beats * legs * (1 + 0.25 * burn)
    now = int(np.floor(st["run"] + 0.14))
    if now != st["last"] or f.pad["handover"].pressed:
        st["last"] = now
        st["hand"][now % 4] = 1.0
        st["rings"] = st["rings"][-5:] + [[0.0, float(now % 4), 0.7]]
    if f.pad["splash"].pressed:
        st["rings"] = st["rings"][-5:] + [[0.0, float((st["clock"] * 1.37) % 4), 0.5]]
    where, y = carry(st["run"])

    # --- the street: puddles that hold the reflection, and rings on the water
    off = np.abs((lap - where + 2) % 4 - 2)
    near = np.clip(1 - off / 0.9, 0, 1)
    ripple = 0.55 + 0.45 * np.sin(60 * lap + 5 * st["clock"])
    rgb += c["puddle"] * (st["pool"] * (0.62 + 0.38 * st["step"] * s.drive) * alive)[:, None]
    rgb += c["wet"] * (st["pool"] * near * ripple * (0.7 + 0.5 * burn) * alive)[:, None]
    for one in st["rings"]:
        one[0] += beats
        reach = 0.42 * one[0] ** 0.75
        gone = np.exp(-one[0] / 0.9) * one[2]
        water, posts = st["rims"][0], st["foot"][int(round(one[1])) % 4]
        round_ = np.abs((lap[water] - one[1] + 2) % 4 - 2)
        wave = np.clip(1.5 - np.abs(round_ - reach) / 0.045, 0, 1)
        rgb[water] += c["wet"] * (wave * gone * alive)[:, None]
        # and it splashes up the nearest post as a crown of drops
        crown = np.abs(g.y[posts] + 1 - 1.5 * one[2] * np.sin(min(np.pi, one[0] * 1.4))) < 0.07
        rgb[posts] += c["wet"] * (crown * float(gone * alive))[:, None]
    st["rings"] = [x for x in st["rings"] if x[0] < 3.5]

    # --- the four runners: legs pumping at the foot of their posts, an arm reaching for the baton
    togo = (st["leg"] - where + 2) % 4 - 2  # legs until it gets here
    ready = np.clip(1 - np.abs(togo - 0.4) / 1.1, 0, 1)
    pump = np.where((st["leg"] + ear.beats) % 2 == 0, st["step"], 0.25 * st["step"])
    knee = -0.62 + 0.42 * pump
    calf = g.post & (g.y < knee) & (g.lane < 0.62)
    run = max(s.drive, 0.25 * (1 - calm)) * 0.95
    rgb += c["puddle"] * (calf * (0.35 + 0.8 * pump) * run * alive)[:, None]
    shoe = g.post & (np.abs(g.y - knee) < 0.05)
    rgb += c["wet"] * (shoe * (0.35 + 0.65 * pump) * run * alive)[:, None]
    hand = g.post & (np.abs(g.y - 0.02 - 0.25 * ready) < 0.08)
    rgb += c["lamp"] * (hand * ready * 0.95 * alive * (1 - calm))[:, None]
    # At an exchange both hands flare: a bracket shuts round the baton
    if st["hand"].max() > 0.03:
        grip = st["hand"][st["leg"]]
        shut = np.abs(np.abs(g.y + 0.1) - 0.15 - 0.55 * (1 - grip)) < 0.05
        rgb += c["flare"] * (shut * g.post * grip * 0.9 * alive)[:, None]

    # --- sodium lamps over the empty street, one more every eight beats
    if calm > 0.03:
        lit = (st["leg"] < int(s.calm // 8) % 5) & st["high"] & (np.abs(lap - np.round(lap)) < 0.10)
        buzz = 0.8 + 0.2 * np.sin(f.t * 21 + 3 * st["leg"])
        rgb += c["lamp"] * (lit * buzz * 0.45 * calm * alive)[:, None]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the hero: the baton
    size = (0.38 + 0.12 * burn) * f.size
    bright = (0.85 + 0.45 * burn) * alive * s.hero_light
    for back in range(3, -1, -1):
        at, high = carry(st["run"] - back * 0.095 * way)
        idx, mark = stick(st, at, high, size * (1 if back == 0 else 0.7), 0.14)
        rgb[idx] += (c["flare"] if back == 0 else c["baton"]) * (mark * bright * 0.62**back)[:, None]
        if back == 0:  # upside down in the water
            idx, mirror = stick(st, at + (0.03 if abs(at - round(at)) < 0.02 else 0), -0.95, size, 0.35)
            rgb[idx] += c["baton"] * (mirror * ripple[idx] * bright * (0.60 - 0.15 * high))[:, None]
    f.light("handover", c["flare"], 0.2 + 0.8 * float(st["hand"].max()))
    f.light("splash", c["wet"], 0.3 + 0.7 * st["step"])
