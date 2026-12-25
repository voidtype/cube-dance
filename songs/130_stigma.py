"""A branding iron and a hide. One side of the cube is skin, and the iron is a set of glowing
slugs that slide down the edges leading to it. They land on the snare and burn in a sign (a cross,
a ring, bars, a slash). The sign goes white, cools through straw and orange to dull red, then stays
as a black hole in bruised violet skin that closes up around the wound. Cold steam hisses back out.

Intro: two iron rods lie in the fire, and each kick drives the heat further along them. Breakdown:
the iron hangs in a quenching trough, a tilted slowly turning box: red above the waterline, cold blue
below it. The water drains as a drop comes near, and at the end of the song it closes over the iron.
Every drop comes out of black with one white-hot blow, and black burnt skin between it and the violet.
First: one side is branded over and over, then its neighbours too. Second: hammer and anvil, two opposite sides hit at once.
Third: the iron goes right through, down all four edges and out of the far side (later down two); then
every side gets it in turn, and the last few signs stay open, glowing red across the cube. Whenever the
floor or the roof is struck, the iron stays standing in it: two posts on a diagonal, solid and glowing.
The bass is the hero: it's the heat in the wound, so every growl makes the fresh sign flare up again, and each
note throws one ember out of it, down one edge after another round the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Stigma", "artist": "Noisia", "bpm": 171.99, "seconds": 205}
SWATCHES = {"iron": "#7a0800", "forge": "#ff4300", "straw": "#ffb030", "white": "#fff0d0",
            "skin": "#6a1f9c", "steam": "#8fe4f2", "cold": "#1478e0"}
KNOBS = {"heat": Knob(1.0, 0.3, 1.4), "skin": Knob(0.75, 0, 1.2), "steam": Knob(0.8, 0, 1.2)}
PADS = {"brand": Pad("fire", "white"), "scars": Pad("hold", "forge")}
SIDES = ((2, 1), (0, -1), (2, -1), (1, 1), (0, 1), (1, -1))  # axis and which end of it
SIGNS = 6


def _sign(k, u, v):
    """Distance outside each brand, in half cubes, on a side seen square on."""
    slash, back = np.abs(u - v) / 1.41, np.abs(u + v) / 1.41
    return (np.minimum(slash, back) - 0.24,                      # a cross, into the corners
            np.abs(np.hypot(u, v) - 1.10) - 0.07,                # a ring, two bites from each edge
            np.abs(slash - 0.55) - 0.15,                         # two slashes
            np.minimum(np.abs(u), np.abs(v)) - 0.20,             # an upright cross
            np.abs(np.abs(u) - 0.48) - 0.15,                     # two bars
            np.maximum(-0.1 - u, np.abs(np.abs(v) - 0.62) - 0.40))[k]  # a bracket


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    n, sides = cube.n, []
    cold = np.flatnonzero(at.grain > 0.25)                       # where steam can cling
    for axis, end in SIDES:
        u, v = (p[:, j] for j in range(3) if j != axis)
        w = ((1 - end * p[:, axis]) / 2).astype(np.float32)      # 0 on this side, 1 on the far one
        side_ = np.flatnonzero(w < 0.13)
        wounds, flesh = [], []
        for k in range(SIGNS):
            d = _sign(k, u, v).astype(np.float32)[side_]
            wounds.append(side_[d < 0])
            flesh.append(ranked(side_[d > 0], d[d > 0]))         # the skin around it, nearest first
        leg = np.where((np.abs(u) > 0.84) & (np.abs(v) > 0.84), 1 + (u * v > 0), 0)
        four = [np.flatnonzero((leg > 0) & (u * a > 0) & (v * b > 0)) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        legs = [np.flatnonzero(leg > 0), np.flatnonzero(leg == 1), np.flatnonzero(leg == 2)]
        sides.append({"skin": side_, "wounds": wounds, "flesh": flesh, "steam": ranked(cold, w[cold]),
                      "four": [ranked(i, w[i]) for i in four],     # one by one, going round
                      "legs": [ranked(i, w[i]) for i in legs]})  # the edges leading in: all four, or as two pairs
    posts = [np.flatnonzero(at.post & (at.quarter == q)) for q in range(4)]
    posts = [ranked(i, at.up[i]) for i in posts]
    rods = [cube.route(1, 5), cube.route(7, 6)]                  # low across the front, high down one side
    return {"hero": Hero("bass", 60, 260), "score": Score(), "sides": sides, "posts": posts,
            "up": at.up, "xyz": np.asarray(cube.xyz, np.float32), "hot": None, "metal": None,
            "rods": rods, "heat": np.zeros(n, np.float32), "char": np.zeros(n, np.float32),
            "scar": np.zeros(n, np.float32), "struck": [(0, 0)], "shaft": None, "open": None, "far": None, "big": False, "q": 9.0, "count": 0,
            "blow": 0.0, "fire": np.zeros(2), "tap": 9.0, "turn": 0.0, "water": 0.4, "embers": [], "notes": 0, "calm": 0.0, "glow": 0.0,
            "from": cube.rng.random(18), "speed": 0.6 + 0.8 * cube.rng.random(18), "rise": 0.0}


def ranked(lights, by):
    """Lights in order of a distance, so a range of it is a plain slice."""
    order = np.argsort(by, kind="stable")
    return lights[order], np.asarray(by[order], np.float32)


def between(pair, low, high):
    lights, by = pair
    a, b = np.searchsorted(by, np.array((low, high), np.float32))
    return lights[a:b], by[a:b]


def forge(c):
    """The colours of heating iron, 0 to 1: black, dull red, orange, straw, white."""
    table = np.stack((0 * c["iron"], c["iron"], c["forge"], c["straw"], c["white"]))
    h = np.linspace(0, 1, 2049)
    return np.stack([np.interp(h, (0, 0.25, 0.55, 0.82, 1.0), table[:, i]) for i in range(3)], 1).astype(np.float32)


def hot(st, h):
    return st["hot"][(np.clip(h, 0, 1) * 2048 + 0.5).astype(np.int32)]


def hanging(xyz, st):
    """The iron in the breakdown: the lights its skin cuts, and how strongly."""
    turn = st["turn"]
    # The turning alone, from the axes, then every light in single precision
    m = turned(np.eye(3), turn * 2, 0.62, 0.35 + 0.3 * np.sin(turn))
    p = np.abs(xyz @ m)
    p -= np.array((1.75, 0.42, 0.62), np.float32)
    top = np.maximum(np.maximum(p[:, 0], p[:, 1]), p[:, 2])
    near = np.flatnonzero(np.abs(top) < 0.2)                     # never nearer than its nearest wall
    q = p[near]
    out = np.maximum(q, 0)
    d = np.sqrt((out * out).sum(axis=1)) + np.minimum(top[near], 0)
    return near, np.clip(1.5 - 7.5 * np.abs(d), 0, 1)


def aim(st, s):
    """Where the iron goes next."""
    n, act = st["count"], s.drops
    if act >= 3:
        side = n % 6
    elif act == 2:
        side = ((3, 5), (1, 4), (0, 2), (3, 5))[s.scene % 4][n % 2]
    else:                                                        # later on it starts to wander to the side next door
        side = (0, 1, (3, 0)[n // 2 % 2], (4, 3)[n // 2 % 2])[s.scene % 4]
    return side, (n + n // 6 if act >= 2 else n // 2) % SIGNS  # a new sign each time a side comes round


def burn(st, side, sign, power):
    mark = st["sides"][side]["wounds"][sign]
    st["heat"][mark] = np.maximum(st["heat"][mark], 1.25 * power)
    st["char"][mark] = 1.0
    st["scar"][st["sides"][side]["skin"]] = 0                    # one sign to a side, so each stays readable
    st["scar"][mark] = 1.0


def press(st, places, power, big=False, far=None):
    st["char"] *= 0.45                                           # the last wound heals a little
    st["scar"] *= 0.66
    if st["far"]:                                                # struck again before the iron was through: it lands now
        burn(st, *st["far"][:2], 1.0)
    for side, sign in places:
        burn(st, side, sign, power)
    # Floor or roof: the iron it came down on is left standing in it, so the cube never goes hollow between them
    st["shaft"] = None
    if SIDES[places[0][0]][0] == 1 and not far:
        st["shaft"] = st["sides"][places[0][0]]["legs"][1 + st["count"] % 2][0]
        st["heat"][st["shaft"]] = power
    st.update(struck=places, blow=power, big=big, far=far, q=0.0)
    st["count"] += 1


def slam(st, s):
    """The one big blow of a drop, different each time. It comes back every eight bars later on."""
    n = s.scene
    if s.drops == 1:
        press(st, [(0, 0)], 1.0, True)
        prongs, _ = between(st["sides"][0]["legs"][0], 0, 0.36)  # the head of the iron, still standing in the wound
        st["heat"][prongs] = 1.0
    elif s.drops == 2:                                           # hammer and anvil
        a, b = ((3, 5), (1, 4), (0, 2))[n % 3]
        press(st, [(a, 0), (b, 3)], 1.0, True)
    else:                                                        # right through and out of the other side
        a, b = ((1, 4), (3, 5), (2, 0))[n % 3]
        press(st, [(a, 0)], 1.0, True, (b, 0, (0, 1, 2)[n % 3]))


def render(f, rgb):
    st, h, c, k = f.state, f.state["hero"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    metal = tuple(map(float, np.concatenate([c[name] for name in ("iron", "forge", "straw", "white")])))
    if st["metal"] != metal:                                     # only when a swatch is changed
        st["metal"], st["hot"] = metal, forge(c)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        for name in ("heat", "char", "scar"):
            st[name][:] = 0
        st.update(q=9.0, count=0, blow=0.0, tap=9.0, calm=0.0, embers=[], shaft=None, far=None, big=False)
        st["fire"][:] = 0
    st["q"] += step
    st["tap"] += step
    st["rise"] += step
    st["blow"] *= np.exp(-step / 1.6)
    st["calm"] += (float(s.drive < 0.5) - st["calm"]) * (1 - np.exp(-step / 2.0))
    st["glow"] += (h.level - st["glow"]) * (1 - np.exp(-step / 0.12))
    calm, heat, char = st["calm"], st["heat"], st["char"]
    branding = s.drops > 0 and s.drive > 0.4 and s.light > 0.5
    chorus = s.storm > 0.7
    dark = 1.0 if s.since < 1 else s.light                       # black before a drop, all of it at once on the beat
    bar = ear.beats - s._began

    # --- the blow: on the drop, then on every second beat, which is the snare
    if s.drop:
        st["count"] = 0
        st["char"][:] = 0
        st["heat"][:] = 0
        st["embers"].clear()
        st["calm"] = calm = 0.0                                  # the hanging iron is gone: it's the one that strikes
        slam(st, s)
    elif branding and chorus and s.drops > 1 and ear.beat and bar and bar % 32 == 0:
        slam(st, s)
    elif f.pad["brand"].pressed or branding and ear.beat and st["q"] > (0.6 if st["big"] else 1.4) and bar % 2:
        side, sign = aim(st, s)
        press(st, [(side, sign)], 1.0 if chorus else 0.8)
    if st["far"]:                                                # the iron on its way through
        side, sign, pair = st["far"]
        shaft, _ = between(st["sides"][st["struck"][0][0]]["legs"][pair], 0, 0.1 + st["q"] * 1.3)
        heat[shaft] = 1.0
        if st["q"] > 0.7:
            burn(st, side, sign, 1.0)
            st["struck"], st["far"] = st["struck"] + [(side, sign)], None
    if s.drops and s.since < 999:
        fresh = np.exp(-max(0.0, st["q"] - 2) / 3)
        # The skin flinches: lit right out, then the light closes in around the burnt black edge of the wound
        reach = 0.20 + 1.1 * np.exp(-st["q"] / 0.75)
        glow = (0.35 + 0.75 * st["blow"]) * k["skin"] * alive * fresh * (1.0 if chorus else 0.35)
        if st["big"] and s.drops == 1:
            glow *= 1.0 + 0.6 * np.exp(-st["q"] / 1.5)           # one side alone, so its skin screams louder
        # In the crowded blows, right through or later in a chorus, only the side hit first flinches
        for side, sign in st["struck"][:1 if st["big"] and (s.drops > 2 or s.scene) else 2]:
            if glow > 0.001:
                flesh, _ = between(st["sides"][side]["flesh"][sign], 0.09, reach)
                rgb[flesh] += ((1 - char[flesh]) * np.float32(glow))[:, None] * c["skin"].astype(np.float32)
        # Steam: a thin cold ring thrown back up the edges the iron came down
        if st["q"] < 2.5 and chorus and not st["far"]:
            front = 0.16 + 0.75 * (1 - np.exp(-st["q"] / 0.7))
            puff, _ = between(st["sides"][st["struck"][0][0]]["steam"], front - 0.028, front + 0.028)
            rgb[puff] += c["steam"] * (np.exp(-st["q"] / 0.9) * k["steam"] * alive)

    # --- the fire: rods heated by the kicks before the first drop, and after the last
    if not s.drops or s.storm < 0.25 and calm < 0.5:
        lit = 2 if s.opened >= 32 else 1
        if ear.beat and s.drive > 0.4:
            st["fire"][:lit] = np.minimum(st["fire"][:lit] + 0.024, 0.92)
            if ear.beats % 4 == 0:
                st["tap"] = 0.0
        for r in range(lit):
            where, along = st["rods"][r]
            far = 0.22 + st["fire"][r] + 0.05 * ear.thump
            warm = np.clip((far - along) / 0.45, 0, 1) * (along < far)
            level = warm * (0.50 + 0.5 * st["glow"]) * alive * (1 - calm)
            rgb[where] += hot(st, level * k["heat"])
            # Every bar a spark runs off the hot end to the cold one
            spark = np.abs(along - st["tap"] / 2) < 0.022
            rgb[where] += c["steam"] * (spark * alive * 0.9 * (1 - calm))[:, None]

    # --- the breakdown: the iron hangs over the fire, turning
    if calm > 0.02:
        st["turn"] += step * (1 - 2 * f.reverse) * 0.045
        near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.0
        ripe = 0.38 + 0.20 * st["glow"] + 0.45 * near
        where, iron = hanging(st["xyz"], st)
        # The trough: a hard waterline that rises and falls, drains before a drop, and rises for good in a long rest
        to = (0.40 + 0.22 * np.sin(st["rise"] * np.pi / 16)) * (1 - near) + 0.62 * np.clip(s.calm / 40 - 1, 0, 1) * (s.togo > 90)
        st["water"] += (min(to, 0.97) - st["water"]) * (1 - np.exp(-step / 4))
        level = st["water"]
        under = st["up"][where] < level
        rgb[where[~under]] += hot(st, iron[~under] * (ripe * calm * alive * k["heat"]))
        rgb[where[under]] += (iron[under] * np.float32((0.30 + 0.45 * st["glow"]) * calm * alive * k["steam"]))[:, None] * c["cold"].astype(np.float32)
        for post in st["posts"]:
            line, _ = between(post, level - 0.016, level + 0.016)
            rgb[line] += c["steam"] * (0.9 * calm * alive * k["steam"])
        # and it boils: one bead at a time, up the posts from the water
        y = (st["from"] + st["rise"] * st["speed"] * 0.05) % 1.0
        for j in range(18):
            top = level + (1 - level) * y[j]
            bead, _ = between(st["posts"][j % 4], top - 0.012, top + 0.012)
            rgb[bead] += c["steam"] * (0.65 * calm * alive * k["steam"] * (1 - y[j]) ** 0.5)
    if dark < 1:
        rgb *= dark

    # --- the iron on its way in: slugs on the edges that lead to the next place
    if branding or f.pad["brand"].active:
        side, sign = aim(st, s)
        q = min(st["q"], 2.0)
        come = 1 - np.clip((q - 0.9) / 1.1, 0, 1) ** 2.2
        both = sign in (0, 1) and chorus
        if q > 0.9:
            legs = st["sides"][side]["legs"][0 if both else 1 + st["count"] % 2]
            back = come * 0.9
            slug, w = between(legs, back - 0.02, back + 0.17 + 0.12 * (1 - come))
            rgb[slug] += hot(st, (0.9 - 2.2 * np.clip(w - back, 0, 1)) * (alive * dark * k["heat"]))

    # --- the hero: the bass is the heat in the wound
    if s.drops and st["q"] < 6:
        stay = np.exp(-max(0.0, st["q"] - 0.9) / 0.5)            # burnt out by the next blow
        flare = st["glow"] * (0.50 + 0.35 * h.pitch) * (0.35 + 0.65 * stay) * (s.drive > 0.3)
        for side, sign in st["struck"]:
            wound = st["sides"][side]["wounds"][sign]
            heat[wound] = np.maximum(heat[wound], flare)
        if st["shaft"] is not None:                              # never below a full orange until the next blow
            stand = max(flare, 0.55 * alive * (s.drive > 0.3))
            heat[st["shaft"]] = np.maximum(heat[st["shaft"]], stand)
    if h.note and branding and s.since > 1:                      # each note throws an ember, one edge further round
        st["notes"] += 1
        st["embers"] = st["embers"][-5:] + [[st["struck"][0][0], st["notes"] % 4, 0.10, 0.75 + 0.25 * h.pitch]]
    for ember in st["embers"]:
        ember[2] += step * 0.6
        dash, w = between(st["sides"][ember[0]]["four"][ember[1]], ember[2] - 0.20, ember[2])
        rgb[dash] += hot(st, (ember[3] - 2.2 * (ember[2] - w)) * (alive * k["heat"])) * dark
    st["embers"] = [e for e in st["embers"] if e[2] < 1.2]
    if s.drops >= 3 or s.drops == 1 and s.scene >= 2 or f.pad["scars"].held:  # the last few signs won't close
        old = np.flatnonzero(st["scar"] > 0.25)
        rgb[old] += hot(st, st["scar"][old] * ((0.20 + 0.36 * st["glow"]) * alive * (1 - calm))) * dark
    if f.pad["scars"].held:                                      # the pad tears two facing sides open, wherever the song is
        if st["open"] is None:
            a, b = (1, 4) if SIDES[st["struck"][0][0]][0] == 2 else (0, 2)
            st["open"] = np.union1d(st["sides"][a]["wounds"][0], st["sides"][b]["wounds"][3])
        rgb[st["open"]] += hot(st, np.float32((0.58 + 0.30 * st["glow"]) * k["heat"])) * dark
    else:
        st["open"] = None
    warm = np.flatnonzero(heat)
    rgb[warm] += hot(st, heat[warm].clip(0, 1) * k["heat"]) * (dark * alive)
    if not st["big"] or st["q"] > 0.9:                           # the big blow stays white for its whole beat
        heat *= np.exp(-step / 0.95)
    heat[heat < 0.02] = 0
    char *= np.exp(-step / 24)
