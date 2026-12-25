"""A branding iron and a hide. One side of the cube is skin, and the iron is a set of glowing
slugs that slide down the edges leading to it. They land on the snare and burn in a sign (a cross,
a ring, bars, a slash). The sign goes white, cools through straw and orange to dull red, then stays
as a black hole in bruised violet skin that closes up around the wound. Cold steam hisses back out.

Intro: two iron rods lie in the fire, and each kick drives the heat further along them. Breakdown:
the iron hangs, a tilted slowly turning box that gets hotter as the drop comes near. First drop: one
side is branded over and over. Second: the iron is hammered between two opposite sides. Third:
every side gets it in turn, and the last few signs stay open, glowing red across the cube. The bass is the hero: it's the
heat in the wound, so every growl makes the fresh sign flare up again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Stigma", "artist": "Noisia", "bpm": 171.99, "seconds": 205}
SWATCHES = {"iron": "#7a0800", "forge": "#ff4300", "straw": "#ffb030", "white": "#fff0d0",
            "skin": "#6a1f9c", "steam": "#8fe4f2"}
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
        legs = [np.flatnonzero(leg > 0), np.flatnonzero(leg == 1), np.flatnonzero(leg == 2)]
        sides.append({"skin": side_, "wounds": wounds, "flesh": flesh, "steam": ranked(cold, w[cold]),
                      "legs": [ranked(i, w[i]) for i in legs]})  # the edges leading in: all four, or as two pairs
    posts = [np.flatnonzero(at.post & (at.quarter == q)) for q in range(4)]
    posts = [ranked(i, at.up[i]) for i in posts]
    rods = [cube.route(1, 5), cube.route(7, 6)]                  # low across the front, high down one side
    return {"hero": Hero("bass", 60, 260), "score": Score(), "sides": sides, "posts": posts,
            "xyz": np.asarray(cube.xyz, np.float32), "hot": None, "metal": None,
            "rods": rods, "heat": np.zeros(n, np.float32), "char": np.zeros(n, np.float32),
            "scar": np.zeros(n, np.float32), "side": 0, "sign": 0, "last": 0, "q": 9.0, "count": 0,
            "blow": 0.0, "fire": np.zeros(2), "tap": 9.0, "turn": 0.0, "calm": 0.0, "glow": 0.0,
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
        side = ((0, 2), (1, 4), (3, 5), (0, 2))[s.scene % 4][n % 2]
    else:
        side = (0, 1, 3, 4)[s.scene % 4]
    return side, (n + n // 6 if act >= 2 else n // 2) % SIGNS  # a new sign each time a side comes round


def press(st, side, sign, power):
    mark = st["sides"][side]["wounds"][sign]
    st["heat"][mark] = np.maximum(st["heat"][mark], 1.25 * power)
    st["char"] *= 0.45                                           # the last wound heals a little
    st["char"][mark] = 1.0
    st["scar"] *= 0.66
    st["scar"][st["sides"][side]["skin"]] = 0                    # one sign to a side, so each stays readable
    st["scar"][mark] = 1.0
    st["last"], st["lastsign"], st["blow"] = side, sign, power
    st["q"] = 0.0
    st["count"] += 1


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
        st.update(q=9.0, count=0, blow=0.0, tap=9.0, calm=0.0)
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

    # --- the blow: on the drop, then on every second beat, which is the snare
    if s.drop:
        st["count"] = 0
        st["char"][:] = 0
        side, _ = aim(st, s)
        press(st, side, 0, 1.0)
    elif f.pad["brand"].pressed or branding and ear.beat and st["q"] > 1.4 and (ear.beats - s._began) % 2:
        side, sign = aim(st, s)
        press(st, side, sign, 1.0 if chorus else 0.8)
    if s.drops and s.since < 999:
        side, sign = st["last"], st.get("lastsign", 0)
        fresh = np.exp(-max(0.0, st["q"] - 2) / 3)
        # The skin flinches: lit right out, then the light closes in around the wound
        reach = 0.08 + 1.1 * np.exp(-st["q"] / 0.75)
        glow = (0.35 + 0.75 * st["blow"]) * k["skin"] * alive * fresh * (1.0 if chorus else 0.35)
        if glow > 0.001:
            flesh, _ = between(st["sides"][side]["flesh"][sign], 0, reach)
            rgb[flesh] += ((1 - char[flesh]) * np.float32(glow))[:, None] * c["skin"].astype(np.float32)
        # Steam: a thin cold ring thrown back up the edges the iron came down
        if st["q"] < 2.5 and chorus:
            front = 0.16 + 0.75 * (1 - np.exp(-st["q"] / 0.7))
            puff, _ = between(st["sides"][side]["steam"], front - 0.028, front + 0.028)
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
        rgb[where] += hot(st, iron * (ripe * calm * alive * k["heat"]))
        # and lets go of steam, one bead at a time, up the posts
        y = (st["from"] + st["rise"] * st["speed"] * 0.05) % 1.0
        for j in range(18):
            bead, _ = between(st["posts"][j % 4], y[j] - 0.012, y[j] + 0.012)
            rgb[bead] += c["steam"] * (0.65 * calm * alive * k["steam"] * (1 - y[j]) ** 0.5)
    if s.light < 1:
        rgb *= s.light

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
            rgb[slug] += hot(st, (0.9 - 2.2 * np.clip(w - back, 0, 1)) * (alive * k["heat"]))

    # --- the hero: the bass is the heat in the wound
    if s.drops and st["q"] < 6:
        wound = st["sides"][st["last"]]["wounds"][st.get("lastsign", 0)]
        stay = np.exp(-max(0.0, st["q"] - 0.9) / 0.5)            # burnt out by the next blow
        flare = st["glow"] * (0.50 + 0.35 * h.pitch) * (0.35 + 0.65 * stay) * (s.drive > 0.3)
        heat[wound] = np.maximum(heat[wound], flare)
    if s.drops >= 3 or f.pad["scars"].held:                      # the last few signs won't close
        old = np.flatnonzero(st["scar"] > 0.25)
        rgb[old] += hot(st, st["scar"][old] * ((0.20 + 0.36 * st["glow"]) * alive * (1 - calm))) * s.hero_light
    warm = np.flatnonzero(heat)
    rgb[warm] += hot(st, heat[warm].clip(0, 1) * k["heat"]) * (s.hero_light * alive)
    heat *= np.exp(-step / 0.95)
    heat[heat < 0.02] = 0
    char *= np.exp(-step / 24)
