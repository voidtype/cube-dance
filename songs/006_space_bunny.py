"""A luminous rabbit loose on the moon. Four ideas: the hop, the crater, the ears and the crescent.

The hop: each note of the lead throws a mint-white rabbit off a bottom corner. It shoots up a post,
hangs almost weightless along the top rail, then falls down the next post, two long ears trailing.
The crater: where it lands the corner glows carrot-hot, a rim opens along the three edges, and the
rock cools to violet for bars afterwards. Kicks are smaller footfalls that raise moondust.
The ears: in the breakdown two neighbouring posts are giant ears, pink inside, pricking up on notes
and flopping over the top rail, while a blue Earth rises behind. Then black, and the big landing.
The drop is one huge impact: a hard ball of rabbit-white bites a corner off the cube, burns down to
carrot, and ejecta fly along the edges, hang and fall back. The second drop bites two opposite corners.
In the third the rabbit itself erupts: all four posts shoot up as pink ears out of four craters. Long
drops pass through an eclipse, where a moon and an earth roll through each other and burn carrot where
they overlap, a warren where all four posts are ears, a crescent moon carved out of the frame, and eight
bars of no gravity, when the rabbits hop off the ceiling among orbiting moonlets. Most lights are
off most of the time. Everything follows what's heard and is measured in beats.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5. Stoto - Space Bunny  [GBKQU2032666]", "artist": "", "bpm": 123.02, "seconds": 472}
SWATCHES = {"rabbit": "#dcfff2", "mint": "#20f0b0", "carrot": "#ff4a08", "cool": "#5a14c8",
            "ear": "#ff2f86", "moon": "#8fa8dc", "earth": "#0a55ff"}
KNOBS = {"rabbit": Knob(1.0, 0, 1.4), "craters": Knob(1.0, 0, 1.4), "moon": Knob(1.0, 0, 1.4)}
PADS = {"land": Pad("fire", "carrot"), "hop": Pad("fire", "rabbit"), "flip": Pad("toggle", "mint")}
FLOOR = (0, 1, 5, 4)  # bottom corners, going round. Add 2 for the one above.


def setup(cube):
    at = Place(cube)
    path = {}
    for flip in (0, 1):
        for i in range(4):
            for way in (1, -1):
                a, b = FLOOR[i], FLOOR[(i + way) % 4]
                lo, hi = (2, 0) if flip else (0, 2)
                walk = (a + lo, a + hi, b + hi, b + lo)
                legs = [cube.route(walk[j], walk[j + 1]) for j in range(3)]
                path[flip, i, way] = walk, [(idx, s + j) for j, (idx, s) in enumerate(legs)]
    ears = []
    for c in FLOOR:  # an ear is a post, and the bit of rail its tip flops over
        ears.append((cube.route(c, c + 2), [cube.route(c + 2, (c + 2) ^ 4), cube.route(c + 2, (c + 2) ^ 1)]))
    return {"hero": Hero("lead", 290, 900), "score": Score(), "at": at, "path": path, "ears": ears,
            "gaps": at.gaps.astype(np.float32), "close": [np.flatnonzero(d < 0.95) for d in at.gaps.T], "heat": np.zeros(8), "hops": [], "rims": [], "corner": 0, "way": 1,
            "foot": 0, "quiet": 0.0, "impact": 9.0, "hit": (0,), "kind": 0, "prick": np.zeros(4), "turn": 0.0,
            "earth": 0.0, "float": 0.0, "count": 0}


def _where(p):
    """Along a hop, 0 to 3: quick up a post, a long hang on the rail, quick down again."""
    if p < 0.22:
        q = p / 0.22
        return q * (1.7 - 0.7 * q)
    if p > 0.78:
        q = (p - 0.78) / 0.22
        return 2 + q * (0.3 + 0.7 * q)
    return 1 + (p - 0.22) / 0.56


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, gaps = s.ear, st["gaps"]
    if f.discontinuity:
        st["hops"].clear(), st["rims"].clear()
        st["heat"][:] = 0
        st.update(impact=9.0, earth=0.0, float=0.0, quiet=0.0)
    beats = float(f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    second = s.drops % 2 == 0 and s.drops > 0
    kind = max(0, s.drops - 1) % 3
    scene = (s.scene + (0, 2, 3)[kind]) % 4 if storm > 0.4 else -1
    flip = int(f.pad["flip"].active) ^ int(storm > 0.4 and (scene == 1 or second and scene == 0))
    st["float"] += ((s.calm > 3) * (1 - storm) * alive - st["float"]) * (1 - np.exp(-beats / 2.5))
    floating = st["float"]
    st["heat"] *= np.exp(-beats / (2.4 if storm > 0.4 else 2.0))  # only the freshest ones glow

    # --- the big landing
    if s.drop or f.pad["land"].pressed:
        st["impact"] = 0.0
        spot = FLOOR[st["corner"]]
        st["kind"] = kind
        st["hit"] = ((spot,), (spot, 7 - spot), FLOOR)[kind]
        st["hops"].clear(), st["rims"].clear()
        for one in st["hit"]:
            st["heat"][one] = 1.6
    st["impact"] += beats

    # --- footfalls: each kick presses a small crater, one corner then the one across from it
    if ear.beat and drive > 0.35 and st["impact"] > 3:
        n = st["foot"] = st["foot"] + 1
        spot = FLOOR[(0, 2, 1, 3)[n % 4]] + 2 * flip
        st["rims"] = st["rims"][-5:] + [[0.0, spot, 0.5 + 0.2 * storm]]
        if storm > 0.4 or s.opened > 64:
            st["rims"].append([0.0, spot ^ 5, 0.45])
    for rim in st["rims"]:
        rim[0] += beats
        age, spot, power = rim
        r = float(0.62 * power * (1 - np.exp(-age / 0.55)) + 0.04)
        idx = st["close"][spot]
        d = gaps[idx, spot]
        ring = (np.abs(d - r) < 0.03) * np.exp(-age / 0.8)
        dust = (g.grain[idx] > 0.955) * (d < r + 0.2) * np.exp(-age / 0.8) * 0.8
        rgb[idx] += c["moon"] * ((0.95 * ring + dust) * min(1, 1.7 * power) * alive * k["moon"])[:, None]
    st["rims"] = [r for r in st["rims"] if r[0] < 3.5]

    # --- craters: carrot-hot, cooling through violet
    if st["heat"].max() > 0.02:
        for i in np.flatnonzero(st["heat"] > 0.1):
            hot = float(st["heat"][i])
            idx = st["close"][i]
            bowl = np.clip((0.07 + 0.13 * hot - gaps[idx, i]) * 40, 0, 1)  # a hard-edged bowl, shrinking as it cools
            warm = min(1.0, hot**1.3)
            tone = c["carrot"] * warm + c["cool"] * (1 - warm)
            rgb[idx] += tone * (bowl * min(1.0, 0.18 + 1.0 * hot) * min(1, 8 * (hot - 0.1)) * alive * k["craters"])[:, None]

    # --- a long drop goes through four places
    st["turn"] += beats / 32 * (-1 if f.reverse else 1)
    if storm > 0.02:
        if scene == 2:  # a crescent moon as big as the cube: a ball with a shadow bitten out of it
            a = 2 * np.pi * st["turn"] * 2
            ux, uz = float(np.cos(a)), float(np.sin(a))
            high = 0.5 * float(np.sin(2 * a))
            away = np.square(g.x - 0.8 * ux) + np.square(g.y - high) + np.square(g.z - 0.8 * uz)
            bite = np.square(g.x - 0.25 * ux) + np.square(g.y - high - 0.35) + np.square(g.z - 0.25 * uz)
            lit = (away < 1.05) & (bite > 1.42)
            rgb += c["moon"] * (lit * (0.55 + 0.45 * ear.thump) * storm * k["moon"])[:, None]
        elif scene == 1:  # moonlets orbit while gravity is off: three blue balls, lit where they cut the frame
            for j in range(3):
                a = 2 * np.pi * (st["turn"] * 3 + j / 3)
                lit = np.square(g.x - np.cos(a)) + np.square(g.y - 0.8 * np.sin(2 * a + j)) + np.square(g.z - np.sin(a)) < 0.16
                rgb += c["earth"] * (lit * storm * (0.6 + 0.4 * ear.thump))[:, None]

        elif scene == 0:  # an eclipse: a moon and an earth roll opposite ways, and burn where they overlap
            size = 0.54 + 0.10 * kind + 0.10 * ear.thump
            a = 2 * np.pi * st["turn"] * 2
            moon = np.square(g.x - np.cos(a)) + np.square(g.y + 0.45) + np.square(g.z - np.sin(a)) < size
            earth = np.square(g.x - np.cos(a)) + np.square(g.y - 0.45) + np.square(g.z + np.sin(a)) < size
            both = moon & earth
            rgb += c["moon"] * ((moon & ~both) * 0.6 * storm * k["moon"])[:, None]
            rgb += c["earth"] * ((earth & ~both) * 0.8 * storm * k["moon"])[:, None]
            rgb += c["carrot"] * (both * storm * k["craters"])[:, None]

    # --- the ears: two posts in a breakdown, all four in the warren
    warren = storm * (scene == 3)
    # the sky and the ears change places every eight bars, sinking away first
    turn = st["turn"] % 1.0
    sink = min(1.0, 14 * turn, 14 * (1 - turn))
    floating = floating * sink
    show = max(floating, warren)
    st["prick"] *= np.exp(-beats / 1.6)
    if show > 0.02:
        front = int(st["turn"] * 1.0) % 4
        for i, ((idx, up), tips) in enumerate(st["ears"]):
            if warren < 0.05 and i not in (front, (front + 1) % 4):
                continue
            tall = min(1.0, 0.62 + 0.10 * np.sin(2 * np.pi * (st["turn"] * 4 + i * 0.37)) + 0.5 * st["prick"][i]
                       + (0.25 * ear.thump if warren > 0.1 else 0))
            tall *= show
            inside = (up < tall - 0.07) & (up > (0.28 if warren < 0.05 else tall - 0.36))
            core = np.sqrt(np.abs(np.sin(np.pi * np.clip(up / max(tall, 0.05), 0, 1))))
            tip = np.abs(up - tall) < 0.045
            rgb[idx] += c["ear"] * (inside * (0.10 + 0.65 * core) * show)[:, None]
            rgb[idx] += c["rabbit"] * (tip * show * (0.45 + 0.6 * st["prick"][i]))[:, None]
            bend = np.clip((tall - 0.80) * 2.2, 0, 0.45)  # pricked right up, the tip flops along the rail
            if bend > 0.02:
                idx, along = tips[i % 2]
                rgb[idx] += (c["ear"] * 0.7 + c["rabbit"] * 0.2) * (np.clip((bend - along) * 12, 0, 1) * show)[:, None]

    # --- earthrise behind them, and a few hard stars
    goal = floating * min(1.0, s.calm / 40)
    st["earth"] += (goal - st["earth"]) * (1 - np.exp(-beats / 3))
    if floating > 0.02:
        a = np.pi / 4 + int(st["turn"]) % 4 * np.pi / 2
        far = np.sqrt(np.square(g.x + 0.9 * np.cos(a)) + np.square(g.z + 0.9 * np.sin(a))
                      + np.square(2 * g.up - 1 + 1.7 - 2.1 * st["earth"]))
        disc = np.clip((0.85 - far) * 25, 0, 1)
        rgb += c["earth"] * (disc * (0.35 + 0.4 * far) * floating)[:, None]
        star = (g.grain > 0.982) * (0.3 + 0.7 * np.square(np.sin(0.25 * np.pi * st["turn"] * 32 + 40 * g.lane)))
        rgb += c["moon"] * (star * floating * 0.8)[:, None]

    # --- the impact: the rim races out, slows, and the ejecta hang before they fall back
    age = st["impact"]
    if age < 9:
        d = gaps[:, list(st["hit"])].min(axis=1)
        rgb *= 0.05 + 0.95 * min(1.0, age / 5) ** 1.5  # everything else goes dark around it
        # a hard ball bites the corner off the cube: white for the first beat, then it burns down
        big = (1.0, 0.72, 0.30)[st["kind"]]
        ball = d < big * (0.42 + 0.58 * np.exp(-max(0.0, age - 0.75) / 0.8)) * min(1.0, 0.6 + 4 * age)
        white = float(np.exp(-max(0.0, age - 0.4) / 0.35))
        fire = float(np.exp(-max(0.0, age - 1.0) / 1.6))
        tone = c["rabbit"] * white + c["carrot"] * (1 - white)
        rgb += tone * (ball * fire * (0.55 + 0.45 * white))[:, None] * k["craters"]
        # the ejecta: hard clods, each strip throwing its own distance, that hang and drop back
        arc = np.clip(age / 8, 0, 1)
        reach = big * 0.4 + (0.5 + 1.5 * g.lane) * 4 * arc * (1 - arc)
        flung = (np.abs(d - reach) < 0.05) & ~ball
        rgb += c["carrot"] * (flung * (1 - age / 9) * min(1.0, 2 * age))[:, None]
        if st["kind"] == 2:  # the rabbit itself: four ears shoot out of the ground, then sink
            tall = min(1.0, 0.55 + 1.2 * age) * float(np.clip((8 - age) / 4, 0, 1))
            for n, (idx, up) in enumerate(e[0] for e in st["ears"]):
                top = tall * (1.0 if n % 2 == 0 else 0.78)
                rgb[idx] = (c["ear"] * ((up > 0.2) & (up < top - 0.16))[:, None]
                            + c["rabbit"] * (np.abs(up - top + 0.07) < 0.07)[:, None]
                            + rgb[idx] * ((up <= 0.2) | (up > top))[:, None])

    rgb *= (1 - 0.35 * h.shine) * (1.0 if age < 2 else s.light)

    # --- the rabbit: every note is a hop. If the lead rests, it still lopes along on the beat.
    st["quiet"] += beats
    last = st["hops"][-1][0] if st["hops"] else 9.0
    gap = 0.9 if storm > 0.4 else 1.9 if s.opened < 32 else 0.9  # one lone rabbit at first
    lope = ear.beat and st["quiet"] > 3.5
    if (h.note and last > gap or lope or f.pad["hop"].pressed) and alive > 0.12:
        st["quiet"] = 0.0
        st["count"] += 1
        if st["count"] % 7 == 0:
            st["way"] = -st["way"]  # it doubles back now and then, as rabbits do
        way = -st["way"] if f.reverse else st["way"]
        long = 4.0 if st["float"] > 0.5 else 2.0 if storm > 0.4 else 3.0
        st["hops"] = st["hops"][-2:] + [[0.0, long, (flip, st["corner"], way), False, h.pitch]]
        st["corner"] = (st["corner"] + way) % 4
        st["prick"][st["count"] % 4] = st["prick"][(st["count"] + 2) % 4] = 1.0
        st["prick"][(st["count"] + 1) % 4] *= 0.5
    body = np.zeros(g.n, np.float32)
    tail = np.zeros(g.n, np.float32)
    twin = storm > 0.4  # in the drop a second rabbit mirrors it from the far corner
    for hop in st["hops"]:
        hop[0] += beats
        p = hop[0] / hop[1]
        if hop is st["hops"][-1] and h.on:
            hop[4] += (h.pitch - hop[4]) * min(1.0, 4 * beats)
        ear_long = 0.08 + 0.20 * float(np.clip(hop[4], 0, 1))  # a higher note, longer ears
        (fl, start, way), newest = hop[2], hop is st["hops"][-1]
        for other in ((0, 2) if twin else (0,)):
            walk, legs = st["path"][fl, (start + other) % 4, way]
            if p >= 1 and not hop[3]:
                st["heat"][walk[3]] = max(st["heat"][walk[3]], 1.0)
            head = float(_where(min(p, 1.0)) + max(0, p - 1) * 5)
            power = (1.0 if newest else 0.6) * (1 if other == 0 else 0.75)
            size = float(0.10 * f.size * (1 + 0.5 * h.level * newest))
            for j, (idx, along) in enumerate(legs):
                if head < j - 0.4 or head > j + 3.2:
                    continue
                back = head - along
                # hard-sided: the body, then two ears streaming out behind it with dark between
                blob = (np.abs(back) < size) & (p < 1)
                ears = ((back > size + 0.07) & (back < size + 0.07 + ear_long)
                        | (back > size + 0.14 + ear_long) & (back < size + 0.14 + 1.8 * ear_long))
                body[idx] = np.maximum(body[idx], blob * power * 1.3)
                tail[idx] = np.maximum(tail[idx], ears * power * 0.85)
        hop[3] = hop[3] or p >= 1
    st["hops"] = [x for x in st["hops"] if x[0] < x[1] * 1.35]
    lit = k["rabbit"] * alive * s.hero_light
    rgb *= (1 - 0.8 * np.minimum(1, body + tail))[:, None]
    rgb += c["mint"] * (tail * lit * (0.7 + 0.5 * h.level))[:, None]
    rgb += c["rabbit"] * (body * lit)[:, None]
    f.light("hop", c["rabbit"], 0.2 + 0.8 * h.level)
    f.light("land", c["carrot"], min(1.0, 0.2 + st["heat"].max()))
