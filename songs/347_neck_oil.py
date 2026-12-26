"""A pint, pulled and drunk. In the intro a thin gold stream falls down one post from the tap and beer climbs
all four posts, with a cream head riding on top, bubbles going up inside and cold beads clinging to the glass above it.
Every bass note is a swallow: a bright bulge that sinks from the surface to the floor. The first drop is the drinking:
four big gulps, the glass tipping towards a new corner each time, the level falling a quarter and a ring of foam
left behind at every mark. In the second drop it's a round of four: each post is its own glass at its own level,
they drink in turn, and two of them clink along the top rail before each gulp. A breakdown is a pint settling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Neck Oil", "artist": "InsideInfo/Echo Nine", "bpm": 172, "seconds": 234}
SWATCHES = {"gold": "#ffb01c", "amber": "#f26a00", "copper": "#7a2000", "cream": "#fff0cf", "cold": "#8fd4ff"}
FULL = 0.90  # with the glass full, the head is on the top rails


def setup(cube):
    g = Place(cube)
    diagonal = np.zeros(cube.n, bool)
    diagonal[np.flatnonzero(cube.diagonals)] = True
    runs, rng = len(cube.runs), cube.rng
    glass = np.flatnonzero((g.post | g.corner) & ~diagonal)  # the beer is only ever here
    post = np.flatnonzero(g.post)  # beads, bubbles and rings
    head = np.flatnonzero(~diagonal)  # the foam may also lie along the rails
    single = lambda v, idx: np.asarray(v[idx], np.float32)
    part = {}
    for name, idx in (("glass", glass), ("post", post), ("head", head)):
        part[name] = {"idx": idx, "up": single(g.up, idx), "q": g.quarter[idx], "x": single(g.x, idx),
                      "z": single(g.z, idx), "ripple": single(np.sin(4 * np.pi * g.around), idx)}
    rail = ~g.post & ~g.corner
    return {"hero": Hero("bass", 45, 260), "score": Score(), **part,
            "grain": single(0.55 + 0.45 * (g.grain > 0.3), head), "post_grain": single(0.55 + 0.45 * (g.grain > 0.3), post),
            "crook": single(0.02 * np.sin(5 * g.lane), post), "run": g.run[post], "tap": g.lane[post] < 0.5,
            "pace": single((0.7 + 0.6 * rng.random(runs))[g.run], post), "lane": single(g.lane, post),
            "rail": np.flatnonzero(rail & (g.up > 0.8)), "rail_around": single(g.around, rail & (g.up > 0.8)),
            "bead": rng.random(runs), "slow": 0.2 + 0.8 * rng.random(runs),
            "level": np.full(4, 0.06), "clock": 0.0, "gulp": -1, "tip": 0.0, "to": 0.0, "rise": 0.0,
            "marks": [], "gulps": [], "clink": 9.0, "pair": 0}


def surface(st, p, wave):
    """How high the beer stands at each light of this part, level and tipped."""
    lean = 0.17 * st["tip"] * np.sin(np.pi * min(1.0, (1 - st["tip"]) * 1.6 + 0.12))
    a, b = np.float32(lean * np.cos(st["to"])), np.float32(lean * np.sin(st["to"]))
    return st["level"].astype(np.float32)[p["q"]] + a * p["x"] + b * p["z"] + np.float32(wave) * p["ripple"]


def render(f, rgb):
    st = f.state
    h, c = st["hero"], f.colour
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["marks"], st["gulps"], st["clink"], st["gulp"] = [], [], 9.0, -1

    # --- how full each glass is
    drinking = s.storm > 0.62
    if s.drop:
        st["clock"], st["gulp"], st["marks"] = 0.0, -1, []
    elif drinking:
        st["clock"] += beats
    round_ = s.drops >= 2  # a round of four instead of one pint
    q = np.arange(4)
    if drinking:
        k = (st["clock"] + (8 * q if round_ else 0 * q)) % 32
        sip = np.clip((k % 8) / 2.2, 0, 1)
        goal = 1 - 0.235 * (k // 8 + sip * sip * (3 - 2 * sip))
        refill = np.clip((k - 29) / 3, 0, 1)
        goal = FULL * (goal + (1 - goal) * refill)
        quick = 1.0 if s.drop else 1 - np.exp(-beats / 0.25)
        st["level"] = st["level"] + (goal - st["level"]) * quick
        n = int(st["clock"] // 8)
        if n != st["gulp"]:  # the glass tips and leaves its foam where it was
            st["gulp"], st["tip"], st["to"] = n, 1.0, (n % 4 + 0.5) * np.pi / 2
            st["clink"], st["pair"] = 0.0, n % 4
            if not round_ and n % 4 == 0:
                st["marks"] = []
            st["marks"] = st["marks"][-7:] + [[st["level"].copy(), 0.0]]
    else:
        flow = beats / 260 * np.clip(3 * f.energy, 0, 1) * (1 + 0.6 * h.level)
        st["level"] = np.minimum(st["level"] + flow, FULL - 0.03)
        st["gulp"] = -1
    st["tip"] *= np.exp(-beats / 1.6)
    st["clink"] += beats
    st["rise"] += beats * (0.10 + 0.14 * s.drive)
    wave = 0.008 * h.level * np.sin(9 * st["rise"])
    glass, post, head = st["glass"], st["post"], st["head"]
    spill = float(np.exp(-s.since / 3))  # the drop lands with the head running over

    # --- the beer: glowing gold just under the head, copper at the bottom
    up = glass["up"]
    deep = surface(st, glass, wave) - up
    beer = np.clip(deep * 60, 0, 1)
    near = np.exp(np.minimum(-deep, 0) / np.float32(0.26 if drinking else 0.13))
    body = 0.075 + 0.10 * drinking + 0.35 * spill + (0.60 if drinking else 0.34) * near * (0.55 + 0.45 * s.ear.thump)
    if s.drive < 0.5:  # settling: fine bands sink through it
        bands = np.sin(34 * up + 7 * np.float32(st["rise"] % (2 * np.pi))) > 0.55
        body = body * (0.35 + bands) + 0.12 * bands
    ale = (c["copper"] + (c["amber"] - c["copper"]) * near[:, None]) * (beer * body)[:, None]

    # --- bubbles in it, and cold beads on the glass above it, sliding a little at a time
    pup = post["up"]
    pdeep = surface(st, post, wave) - pup
    bubble = ((pup * 2.6 - np.float32(st["rise"] * 2.2) * st["pace"] + st["lane"]) % 1.0 < 0.035) & (pdeep > 0.02)
    st["bead"] = (st["bead"] - beats * 0.012 * st["slow"] * (1 + 5 * s.ear.crack)) % 1.0
    bead = (np.abs(pup - st["bead"][st["run"]].astype(np.float32)) < 0.010) & (pdeep < -0.12)
    rgb[glass["idx"]] += ale
    small = c["gold"] * (bubble * np.float32(0.35 + 0.5 * s.ear.air))[:, None] + c["cold"] * (np.float32(0.42) * bead)[:, None]

    # --- foam: rings left behind, then the head itself
    rings = np.zeros(len(pup), np.float32)
    for mark in st["marks"]:
        mark[1] += beats
        gap = np.abs(pup - mark[0].astype(np.float32)[post["q"]] + np.float32(0.0012 * mark[1]) - st["crook"])
        rings += np.clip(1.6 - gap / np.float32(0.012), 0, 1) * np.float32(0.5 * max(0.0, 1 - mark[1] / 34))
    st["marks"] = [m for m in st["marks"] if m[1] < 34]
    rgb[post["idx"]] += small + c["cream"] * (rings * (pdeep < 0) * st["post_grain"])[:, None]
    over = head["up"] - surface(st, head, wave)
    thick = 0.075 + 0.03 * s.ear.thump + 0.16 * spill
    foam = np.clip(over * 60 + 0.5, 0, 1) * np.clip((thick - over) * 60 + 0.5, 0, 1)
    rgb[head["idx"]] = (rgb[head["idx"]] * (1 - foam)[:, None]
                        + c["cream"] * (foam * st["grain"] * (0.50 + 0.30 * s.ear.thump + 0.2 * spill))[:, None])

    # --- a round of four: two glasses clink along the top rail
    if round_ and st["clink"] < 1.6:
        a = (st["pair"] + 0.5) / 4
        off = np.abs((st["rail_around"] - a - 0.125 + 0.5) % 1.0 - 0.5) * 8  # 0 half way between them, 1 at each
        run = min(1.0, st["clink"] / 0.5)
        spark = np.clip(1.5 - np.abs(off - (1 - run)) / 0.10, 0, 1) * np.exp(-max(0.0, st["clink"] - 0.5) / 0.3)
        rgb[st["rail"]] += c["cream"] * spark[:, None]
    rgb *= s.light

    # --- the tap: one stream, moving to the next glass every 32 beats
    if not drinking:
        fall = 0.45 + 0.55 * (np.sin(40 * pup + np.float32(22 * st["rise"] % (2 * np.pi))) > -0.2)
        stream = st["tap"] * (post["q"] == (s.opened // 32) % 4) * (pdeep < -0.05) * fall
        rgb[post["idx"]] += c["gold"] * (stream * (0.10 + 0.75 * h.level) * s.light)[:, None]

    # --- the hero: every bass note is swallowed
    if h.note:
        st["gulps"] = st["gulps"][-4:] + [[0.0, h.pitch]]
    swallow = np.zeros(len(up), np.float32)
    for one in st["gulps"]:
        one[0] += beats
        far = np.abs(deep - np.float32(0.05 + 0.30 * one[0]))
        swallow = np.maximum(swallow, np.clip(1.5 - far / np.float32(0.035 + 0.055 * one[1]), 0, 1) * np.float32(np.exp(-one[0] / 1.5)))
    st["gulps"] = [one for one in st["gulps"] if one[0] < 4]
    lit = np.maximum(swallow, (0.60 if drinking else 0.35) * h.level * near) * beer * s.hero_light
    rgb[glass["idx"]] += (c["gold"] + (c["cream"] - c["gold"]) * (0.45 * swallow)[:, None]) * (1.25 * lit)[:, None]
