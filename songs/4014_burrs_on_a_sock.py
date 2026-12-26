"""Burrs on a woolly sock after a walk through long dry grass. The front left post and the rail at its
foot are a ribbed oatmeal sock with green hooked burrs on it. Every guitar strum flicks one off, it flies
round the front face and grabs on again, and more come back than left. The kick stamps the grass, the snare
makes every burr bristle. At the drop he runs for it: the sock tears across the paddock and wherever it has
been there's no wool left, only burrs, shaking side to side in time. The next drop he runs back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "(Baby I've Got You) On My Mind", "artist": "Powderfinger", "bpm": 146.65, "seconds": 200}
SWATCHES = {"wool": "#ffdca8", "burr": "#2fae14", "hook": "#d8ff4a", "grass": "#d98a1e", "mud": "#6a2406"}
H = 1.3
# Round the front face from the top of the sock: down, across the grass, up the far post, home along the top
LOOP = np.array([[-H, H, H], [-H, -H, H], [H, -H, H], [H, H, H]], np.float32)


def on_loop(u):
    i = int(np.floor(u)) % 4
    return LOOP[i] + (LOOP[(i + 1) % 4] - LOOP[i]) * (u % 1.0)


def setup(cube):
    at, p = Place(cube), cube.xyz.astype(np.float32)
    sites = []
    c = cube.corner_xyz
    for a in range(8):
        for bit in (4, 2, 1):
            b = a | bit
            if b == a:
                continue
            front = (a & 1) and (b & 1)
            for t in ((0.0, 1 / 3, 2 / 3) if front and a in (1, 3) or front and (a, b) == (5, 7) else (0.5,)):
                sites.append(c[a] + (c[b] - c[a]) * t)
    sites = np.unique(np.round(np.array(sites + [c[7], c[0], c[2], c[4], c[6]], np.float32), 3), axis=0)
    gap = np.linalg.norm(p[:, None] - sites[None], axis=2)
    k = gap.argmin(1)
    line = p.sum(1)
    # The nearer a place is to the sock, the sooner a burr settles there
    far = np.linalg.norm((sites - [-H, 0, H]) * [1, 0.45, 1.3], axis=1)
    foot = (at.x < -0.8) & (at.z > 0.8) | (at.x < -0.15) & (at.y < -0.8) & (at.z > 0.8)
    blade = np.sin(9.1 * p[:, 0] + 5.3 * p[:, 2]) * 0.5 + np.sin(23.0 * p[:, 0] - 17.0 * p[:, 2]) * 0.5
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "p": p, "k": k,
            "d": gap[np.arange(cube.n), k].astype(np.float32), "way": np.where(line > sites[k].sum(1), 1, -1).astype(np.float32),
            "rank": np.argsort(np.argsort(far)), "sites": sites, "size": np.zeros(len(sites)), "mine": cube.rng.random(len(sites)),
            "comb": (line * 13) % 1.0 < 0.5, "rib": (at.y * 7 + 0.0) % 1.0, "foot": foot, "blade": blade.astype(np.float32), "deep": np.where(at.z > -0.6, 1.0, 0.25).astype(np.float32),
            "got": 4.0, "fly": [], "wait": 9.0, "turn": 0, "puff": np.ones(len(sites)), "shake": 0.0, "wind": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, p = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["fly"].clear()
        st["got"] = 4.0
    alive = min(1.0, 3 * f.energy)
    on, storm = max(s.drive, s.storm), s.storm
    run = s.since < 9
    hold = float(np.clip(1 - s.togo / 5, 0, 1)) if s.togo < 5 else 0.0  # he stops and looks at the paddock
    left_to_right = s.drops % 2 == 1

    # --- the grass: stalks up from the ground, trodden down by each kick
    st["wind"] += beats * (0.35 + 0.5 * on)
    tall = 0.10 + on * (0.20 + 0.16 * ear.rumble + 0.12 * ear.thump) + 0.10 * (1 - on)
    tall = tall * (1 - 0.6 * hold)
    sway = st["blade"] + 0.45 * np.sin(st["wind"] * 1.57 + 2.2 * p[:, 0])
    top = tall * (1 + 0.45 * sway)
    stalk = np.clip((top - g.up) * 14, 0, 1) * (0.12 + 0.88 * (st["blade"] > 0.0)) * st["deep"]
    # the kick stamps: a dent of light runs out from the toe
    stamp = np.exp(-np.square((np.abs(p[:, 0] + 0.5) - 2.4 * (1 - ear.thump)) / 0.4)) * ear.thump * (g.up < 0.35)
    rgb += c["grass"] * (alive * (stalk * (0.40 + 0.25 * ear.thump * on) + 0.7 * stamp * on))[:, None]

    # --- the burrs that have grabbed on
    n = len(st["sites"])
    goal = 4 if on < 0.4 else 9 + 0.05 * s.opened
    st["got"] += (np.clip(goal, 4, n) - st["got"]) * (1 - np.exp(-beats / 6))
    want = (st["rank"] < st["got"]).astype(float)
    if s.since < 900 and storm > 0.4:
        want = np.maximum(want, storm)
    wool = 1.0
    if run:  # he's off, through the thick of them
        way = 1 if left_to_right else -1
        front = way * (-1.7 + 3.6 * s.since / 6)
        been = (front - st["sites"][:, 0] * 1.0) * way > 0
        want = np.where(been, 1.25, 0.0)
        ahead = (p[:, 0] - front) * way
        shin = np.clip(1.2 - np.abs(ahead) / 0.42, 0, 1) * np.clip((6.6 - s.since), 0, 1)
        # Ahead of him the grass stands head high
        rgb += c["grass"] * ((ahead > 0.3) * (st["blade"] > -0.35) * (g.up < 0.95) * st["deep"] * 0.8)[:, None]
        rgb += c["wool"] * (shin * (0.45 + 0.75 * (st["rib"] < 0.6)))[:, None]
        wool = 0.0
    elif storm > 0.6 and s.drops:
        wool = 0.0
    st["size"] += (want - st["size"]) * (1 - np.exp(-beats / (0.25 if run else 0.7)))
    if ear.beat:
        st["turn"] += 1
    to = (1 if st["turn"] % 2 else -1) * (0.035 + 0.075 * storm) * on
    st["shake"] += (to - st["shake"]) * (1 - np.exp(-dt / 0.035))
    each = np.where(np.arange(n) % 2, 1, -1) * st["shake"]
    k = st["k"]
    d = np.abs(st["d"] * st["way"] - each[k])
    # On every beat half the burrs swell and the other half pull in. Eight bars on, the halves are others
    half = np.arange(n) if s.scene % 2 else np.floor((st["sites"][:, 0] + st["sites"][:, 1]) * 1.2 + 9).astype(int)
    pick = (half + st["turn"]) % 2 == 0
    puff = 1 + on * (0.45 * pick - 0.30 * ~pick) * (0.55 + 0.45 * storm)
    st["puff"] += (puff - st["puff"]) * (1 - np.exp(-dt / 0.04))
    big = st["size"] * (0.175 + 0.05 * st["mine"]) * st["puff"] * (1 - 0.5 * hold)
    r = big[k]
    core = np.clip((r - d) / 0.03, 0, 1)
    spike = (0.05 + 0.13 * ear.crack * on + 0.03 * storm) * np.minimum(1, st["size"][k])
    hooks = st["comb"] * np.clip((r + spike - d) / 0.03, 0, 1) * (1 - core)
    bright = (0.50 + 0.25 * on + 0.35 * on * pick[k] * ear.thump) * alive
    if wool > 0:  # the sock itself: ribs of wool, with the toe on the ground
        rib = np.where((st["rib"] + 0.0) % 1.0 < 0.62, 1.0, 0.22)
        sock = st["foot"] * rib * (0.40 + 0.30 * h.level) * alive * (1 - core)
        rgb += c["wool"] * sock[:, None]
    rgb += c["burr"] * (core * bright * (1.0 + 0.3 * ear.crack))[:, None]
    rgb += c["mud"] * (core * (st["mine"][k] > 0.7) * 0.6)[:, None]
    rgb += c["hook"] * (hooks * (0.45 + 0.55 * ear.crack) * alive)[:, None]
    rgb *= s.light

    # --- each strum flicks one off, and it hangs in the air on its way round
    st["wait"] += beats
    if h.note and st["wait"] > 0.9 and alive > 0.3:
        st["wait"] = 0.0
        m = len(st["fly"])
        side = 1 if (st["turn"] // 2 + m) % 2 else -1
        st["fly"] = st["fly"][-3:] + [[0.0, 0.25 + 0.5 * h.pitch, side]]
        if storm > 0.5:  # from both posts at once
            st["fly"] = st["fly"][-3:] + [[0.0, 2.25 + 0.5 * h.pitch, side]]
    st["fly"] = [b for b in st["fly"] if b[0] < 1]
    for b in st["fly"]:
        b[0] += beats / (4.0 if storm < 0.5 else 3.0)
        u = 1 - (1 - min(1, b[0])) ** 1.7  # a hard flick, then it drifts in
        head = on_loop(b[1] + b[2] * 3.75 * u)
        off = p - head
        off = np.einsum("ij,ij->i", off, off)
        i = np.flatnonzero(off < 0.25)
        off, fade = np.sqrt(off[i]), min(1.0, 5 * (1 - b[0]))
        body = np.clip((0.21 - off) / 0.03, 0, 1)
        barb = st["comb"][i] * np.clip((0.36 - off) / 0.04, 0, 1)
        rgb[i] *= (1 - 0.9 * np.clip((0.48 - off) / 0.05, 0, 1) * fade)[:, None]  # it flies in its own dark
        rgb[i] += c["hook"] * ((1.0 * body + 0.6 * barb) * fade * alive * s.hero_light)[:, None]
