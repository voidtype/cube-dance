"""A relay on a wet backstreet at night. Four runners, a post each. One peach baton goes round between them: up the
runner's post, over the top to the next, down into the waiting hand, and at each exchange both hands flare. Every
sung line makes the baton burn brighter and grow. Below it blue puddles lie along the kerb and mirror it upside
down, breaking into ripples when it passes over. In the breakdown the street is empty: only the baton, its reflection
and sodium lamps buzzing on one by one. At the drop the last hand misses. The baton hits the kerb and skips along it
in shrinking hops, throwing up rings of water, is scooped up, and then goes round at twice the speed with all four
running in step. By the second drop it has been handed on so often that two teams race it, shoulder to shoulder.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back To The Street (Nu_Tone Remix) [feat. Philippa Hanna]", "artist": "Bcee", "bpm": 174.0, "seconds": 311}
SWATCHES = {"baton": "#ff9a62", "flare": "#ffe6cc", "puddle": "#1238ff", "wet": "#38b6ff", "lamp": "#ff5a00"}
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
    low, high = g.y < -0.84, g.y > 0.84
    upright = g.post | cube.corners
    posts = [np.flatnonzero(upright & (np.abs((lap - i + 2) % 4 - 2) < 0.13)) for i in range(4)]
    foot = [np.flatnonzero(g.post & (leg == i) & (g.lane < 0.7)) for i in range(4)]
    return {"posts": posts, "foot": foot, "rims": [np.flatnonzero(low), np.flatnonzero(high)], "hero": Hero("voice", 280, 1100), "score": Score(), "at": g, "lap": lap, "leg": leg, "pool": pool & low,
            "low": low, "high": high, "run": 0.0, "last": 0, "hand": np.zeros(4),
            "rings": [], "clock": 0.0, "step": 0.0, "burn": 0.0, "hop": 0}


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


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, lap = st["hero"], st["at"], st["lap"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"], st["hop"] = [], 0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["clock"] += beats
    raging = s.storm > 0.5 and s.since < 900
    calm = float(np.clip(1.6 - 2.4 * s.drive, 0, 1)) * (s.calm > 3)
    fumble = raging and s.since < 8
    scene = s.scene % 3 if raging and not fumble else 0
    st["burn"] += (max(h.level * h.on, 0.7 * h.shine) - st["burn"]) * (1 - np.exp(-beats / (0.15 if h.on else 0.9)))
    burn = st["burn"]
    st["hand"] *= np.exp(-beats / 0.7)
    st["step"] = 1.0 if ear.beat or ear.kick else st["step"] * np.exp(-beats / 0.35)

    # --- how the baton travels: a leg in four beats, two at the drop, eight in the quiet
    legs = (0.125 + 0.125 * s.drive + 0.25 * raging) * k["pace"]
    if not fumble:
        st["run"] += way * beats * legs * (1 + 0.25 * burn)
    now = int(np.floor(st["run"] + 0.14))
    if now != st["last"] or f.pad["handover"].pressed:
        st["last"] = now
        st["hand"][now % 4] = 1.0
        st["rings"] = st["rings"][-5:] + [[0.0, float(now % 4), 0.7]]
    if ear.snap and raging or f.pad["splash"].pressed:
        st["rings"] = st["rings"][-5:] + [[0.0, float((st["clock"] * 1.37) % 4), 0.5]]
    where, y = carry(st["run"])
    lift = 0.0
    if fumble:
        # Missed: it drops down the post on to the kerb and skips along it, each hop shorter than the last
        t, start = s.since, float(round(st["run"]) % 4)
        hops = ((0.5, 0.0, 0.0), (2.0, 0.85, 1.05), (3.3, 0.6, 0.55), (4.4, 0.45, 0.28), (5.2, 0.3, 0.12), (8.1, 0.0, 0.0))
        t0, at, count = 0.0, start, 0
        for end, far, tall in hops:
            if t < end:
                q = (t - t0) / (end - t0)
                if count == 0:
                    y = 0.9 - 1.85 * q * q
                    where = start
                elif count == len(hops) - 1:  # scooped up, and away
                    y, where = -0.95 + 1.9 * np.clip(q * 1.8 - 0.7, 0, 1) ** 2, float(np.round(at)) % 4
                else:
                    lift = tall * 4 * q * (1 - q)
                    y, where = -0.95, (at + far * q) % 4
                break
            at, t0, count = at + far, end, count + 1
        if count != st["hop"]:
            st["hop"] = count
            if 0 < count < 6:
                st["rings"] = st["rings"][-5:] + [[0.0, float(at % 4), 1.3 - 0.15 * count]]
        if count == len(hops) - 1:
            st["run"] = np.round(st["run"]) - np.round(st["run"]) % 4 + float(np.round(at)) % 4 + 0.28
            st["last"] = int(np.floor(st["run"] + 0.14))

    # --- the street: puddles that hold the reflection, and rings on the water
    off = np.abs((lap - where + 2) % 4 - 2)
    near = np.clip(1 - off / 0.9, 0, 1)
    ripple = 0.55 + 0.45 * np.sin(60 * lap + 5 * st["clock"])
    rgb += c["puddle"] * (st["pool"] * (0.22 + 0.40 * s.storm + 0.18 * st["step"] * s.drive) * alive)[:, None]
    rgb += c["wet"] * (st["pool"] * near * ripple * (0.5 + 0.6 * burn) * alive)[:, None]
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
    if raging:
        pump = np.maximum(pump, 0.8 * st["step"] * (scene == 1))
    knee = -0.62 + 0.42 * pump
    calf = g.post & (g.y < knee) & (g.lane < 0.62)
    run = max(s.drive, 0.25 * (1 - calm)) * (0.6 + 0.4 * raging)
    rgb += c["puddle"] * (calf * (0.35 + 0.8 * pump) * run * alive * (1 - 0.6 * fumble))[:, None]
    shoe = g.post & (np.abs(g.y - knee) < 0.05)
    rgb += c["wet"] * (shoe * (0.35 + 0.65 * pump) * run * alive * (1 - 0.6 * fumble))[:, None]
    hand = g.post & (np.abs(g.y - 0.02 - 0.25 * ready) < 0.05)
    rgb += c["lamp"] * (hand * ready * 0.7 * alive * (1 - calm))[:, None]
    # At an exchange both hands flare: a bracket shuts round the baton
    if st["hand"].max() > 0.03 and not fumble:
        grip = st["hand"][st["leg"]]
        shut = np.abs(np.abs(g.y + 0.1) - 0.15 - 0.55 * (1 - grip)) < 0.05
        rgb += c["flare"] * (shut * g.post * grip * 0.9 * alive)[:, None]

    # --- sodium lamps over the empty street, one more every eight beats
    if calm > 0.03:
        lit = (st["leg"] < int(s.calm // 8) % 5) & st["high"] & (np.abs(lap - np.round(lap)) < 0.10)
        buzz = 0.8 + 0.2 * np.sin(f.t * 21 + 3 * st["leg"])
        rgb += c["lamp"] * (lit * buzz * 0.45 * calm * alive)[:, None]
    # Rain in the drop's last act: short drops down the posts, all the same way
    if raging and scene == 2:
        drop = ((g.y * 0.9 + 1.1 * st["clock"] / 2 + 3 * g.lane) % 1.0 < 0.10) & g.post
        rgb += c["wet"] * (drop * 0.75 * k["rain"] * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the hero: the baton
    size = (0.13 + 0.11 * burn + 0.07 * raging) * f.size
    bright = (0.55 + 0.75 * burn + 0.35 * raging) * alive * s.hero_light
    teams = 2 if raging and not fumble and (s.drops >= 2 or scene == 1) else 1
    for team in range(teams):
        u = st["run"] + 2 * team
        for back in range(5 if raging else 3, -1, -1):
            if fumble:
                if back:
                    continue
                at, high = where, y
            else:
                at, high = carry(u - back * 0.095 * way)
            fade = 0.62 ** back
            idx, mark = stick(st, at, high, size * (1 if back == 0 else 0.8), 0.14)
            tone = c["flare"] if back == 0 else c["baton"] if team == 0 else c["wet"]
            tone = tone * (0.35 + 0.65 * burn) + c["baton"] * (0.65 - 0.65 * burn) if back == 0 else tone
            rgb[idx] += tone * (mark * bright * fade)[:, None]
            if back == 0:  # upside down in the water
                idx, mirror = stick(st, at + (0.03 if abs(at - round(at)) < 0.02 else 0), -0.95, size * 1.6, 0.35)
                rgb[idx] += c["baton"] * (mirror * ripple[idx] * bright * (0.45 - 0.15 * high))[:, None]
    if fumble:
        # In the air between bounces it throws its light up both posts of the side it is crossing
        side = np.clip(1 - off / 1.0, 0, 1)
        arc = g.post & (np.abs(g.y + 0.95 - 1.6 * lift) < 0.16)
        rgb += c["baton"] * (arc * np.sqrt(side) * (lift > 0.02) * 1.2 * alive)[:, None]
        kerb = st["low"] * np.clip(1.5 - off / (0.16 + 0.12 * lift), 0, 1)
        rgb += c["flare"] * (kerb * bright * 0.7 * (y < -0.8))[:, None]
        # Every bounce empties the puddles up the posts, and the floods run off again
        hit = max((np.exp(-(s.since - b) / 1.3) * tall for b, tall in ((0.5, 1.0), (2.0, 0.95), (3.3, 0.85), (4.4, 0.75), (5.2, 0.65)) if s.since >= b), default=0.0)
        spray = (g.y < -1 + 1.75 * hit * (0.65 + 0.35 * np.cos(19 * g.lane))) & g.post
        rgb += (c["puddle"] * 0.8 + c["wet"] * 0.35) * (spray * (0.35 + 0.65 * hit) * alive)[:, None]
        rgb += c["wet"] * (st["low"] * ~st["pool"] * hit * 0.7 * alive)[:, None]
        crash = np.exp(-max(0.0, s.since - 0.5) / 0.8) * (s.since > 0.5)
        halo = np.abs(np.hypot(off * 2, g.y + 1) - 1.7 * max(0.0, s.since - 0.5) ** 0.6)
        rgb += c["lamp"] * (np.clip(1.5 - halo / 0.13, 0, 1) * crash * 1.2)[:, None]
    f.light("handover", c["flare"], 0.2 + 0.8 * float(st["hand"].max()))
    f.light("splash", c["wet"], 0.3 + 0.7 * st["step"])
