"""The night a baby comes, seen from across the valley. Slate roofs sleep along the bottom rails, and one square
window at the front goes on, soft butter. A shadow crosses it, crosses back, sits down. Stars wait along the top
with one gap between them, and each clear note lights one. Before the strings lift everything hushes, and a
crumb of light slips out over the sill, floats up the front post and takes the empty place right on the beat.
From there wide rings of night colour open over the whole sky. Every chorus brings another star, another
colour, and more windows on in the town.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "New Star in the Sky", "artist": "Air", "bpm": 129.77, "seconds": 340}
SWATCHES = {"slate": "#2f5570", "butter": "#ffc05a", "star": "#fff3d6", "violet": "#5a22e0", "teal": "#0c9a94",
            "rose": "#c4317f", "blue": "#1f49e6"}
SKIES = ("violet", "teal", "rose", "blue")
GAPS = (-0.36, 0.30, -0.02, -0.58, 0.56)    # the empty places on the front top rail, one for each chorus


def setup(cube):
    at = Place(cube)
    x, y, z = (getattr(at, k).astype(np.float32) for k in ("x", "y", "z"))
    top, low, front = y > 0.7, y < -0.7, z > 0.7
    side = np.where(np.abs(z) > 0.72, x, z)                # how far along whichever side it's on
    wall = np.where(z > 0.72, 0, np.where(z < -0.72, 1, np.where(x > 0, 2, 3)))
    # Houses: blocks of rail with a dark lane between them, each with its own roof height on the posts
    n = np.floor((side + 1) * 3.5).astype(int)
    house = np.clip(n, 0, 6) + 7 * wall
    lane = ((side + 1) * 3.5) % 1.0
    roof = (low & (lane > 0.42) & (z > -0.7)) | (at.post & (y < -0.42 - 0.2 * (at.quarter % 2)) & (at.grain < 0.6))
    lit_order = cube.rng.permutation(28)[house].astype(np.float32)
    pane = low & (z > -0.7) & (lane > 0.5) & (lane < 0.75)
    # Old stars, kept clear of the gaps
    spots = [(-0.70, 0), (-0.18, 0), (0.14, 0), (0.44, 0), (0.70, 0), (-0.4, 2), (0.2, 2), (0.1, 3), (0.6, 3), (-0.3, 1), (0.4, 1)]
    old = np.full(cube.n, -1)
    for k, (where, w) in enumerate(spots):
        old[top & (wall == w) & (np.abs(side - where) < 0.045)] = k
    new = [np.sqrt((x - g) ** 2 + (y - 0.86) ** 2 + (z - 0.86) ** 2).astype(np.float32) for g in GAPS]
    pick = np.zeros(cube.n, bool)
    pick[cube.corner[5]] = True
    twin = np.zeros(cube.n, bool)
    twin[cube.corner[1]] = True
    fi = np.flatnonzero(front)
    return {"fi": fi, "xf": x[fi], "yf": y[fi], "newf": [v[fi] for v in new], "windowf": pick[fi], "twinf": twin[fi],
            "hero": Hero("lead", 300, 1100), "score": Score(fade=False), "n": cube.n, "y": y,
            "house": house, "roof": roof.astype(np.float32), "order": lit_order, "pane": pane, "awake": np.where((z > 0.7) & (lit_order % 5 != 4) | (lit_order < 5), 1.0, 0.2).astype(np.float32), 
            "old": old, "new": new, "shine": np.zeros(12, np.float32), "next": 0,
            "sky": 0.0, "drift": 0.0, "hush": 1.0, "walk": 0.0, "born": 99.0, "warm": np.zeros(28, np.float32), "door": 0,
            "wait": 9.0, "crumbs": [], "towns": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, level = s.ear, dt / s.span, float(h.level)
    y = st["y"]
    if f.discontinuity:
        st["crumbs"], st["born"] = [], 99.0
        st["shine"][:] = 0
    alive = min(1.0, 4 * f.energy)
    if s.drop:
        st["born"] = 0.0
    st["born"] += beats
    which = max(0, s.drops - 1)
    coming = s.togo < 8 and s.since > 20

    def ease(name, to, up, down=None):      # in beats
        st[name] += (float(to) - st[name]) * (1 - float(np.exp(-beats / (up if to > st[name] else down or up))))

    ease("hush", 0.22 if coming else 1.0, 0.25 if s.since < 2 else 3.0, 2.0)
    ease("sky", max(s.storm, 0.42 * s.drive) if s.drops else 0.42 * s.drive, 0.3 if s.since < 2 else 4.0)
    hush, sky = st["hush"], st["sky"]
    st["drift"] += beats / 9

    # --- the sky: wide rings of night colour, opening from the newest star ---
    d = st["new"][which % len(GAPS)]
    ring = (0.95 * d - st["drift"]) % 1.0
    band = np.clip((ring - 0.62) * 9, 0, 1) * np.clip((1.0 - ring) * 7, 0, 1)
    down = 0.55 - 1.35 * sky                # how low the sky reaches
    over = np.clip((y - down) * 4, 0, 1)
    reach = np.clip((0.55 * st["born"] + 0.2 - d) * 5, 0, 1) if st["born"] < 8 else 1.0
    here = c[SKIES[which % 4]]
    then = c[SKIES[(which + 1) % 4]]
    show = band * over * reach * (0.34 + 0.62 * sky) * (0.8 + 0.3 * float(ear.voice))
    fade = 0.6 * show * np.clip(d / 2.6, 0, 1)
    rgb += here * (show - fade)[:, None]
    rgb += then * fade[:, None]

    # --- the town: roofs, breathing with the bass, and a few windows ---
    st["warm"] *= float(np.exp(-beats / 3.0))
    st["wait"] += beats
    if ear.kick and st["wait"] > 0.9 and alive > 0.2:
        st["wait"] = 0.0
        st["door"] = (st["door"] + 3) % 7   # round the houses at the front, then the rest join in
        st["warm"][[st["door"], 6 - st["door"], 14 + st["door"], 21 + st["door"]]] = 1.0
    warm = st["warm"][st["house"]]
    rgb += c["slate"] * (st["roof"] * ((0.40 + 0.22 * float(ear.rumble)) * st["awake"] + 0.9 * warm))[:, None]
    ease("towns", min(20.0, 3.0 + 5.0 * s.drops), 6.0)
    homes = st["pane"] * np.clip(st["towns"] - st["order"], 0, 1)
    rgb += c["butter"] * (homes * (0.45 + 0.4 * warm))[:, None]
    rgb *= hush

    # --- the stars: every clear note lights the next one, and sends a crumb up a post ---
    if h.note and alive > 0.2:
        st["next"] = (st["next"] + 1) % 11
        st["shine"][st["next"]] = 1.0
        if not st["crumbs"] or st["crumbs"][-1][0] > 0.9:
            st["crumbs"] = st["crumbs"][-5:] + [[0.0, 1 if st["next"] % 2 else -1]]
    st["shine"][:11] *= float(np.exp(-beats / 2.5))
    far = st["shine"][st["old"]] * (st["old"] >= 0)
    rgb += c["star"] * ((0.38 * (st["old"] >= 0) + 0.9 * far) * (0.3 + 0.7 * hush) * alive)[:, None]
    # From here on it's all on the front
    fi, x, y = st["fi"], st["xf"], st["yf"]
    near = rgb[fi]
    # --- the window: a shadow crosses it, crosses back, sits down ---
    st["walk"] = (st["walk"] + beats / 40) % 1.0
    w = st["walk"] * 40
    at = 0.62 + 0.10 * w if w < 5 else 1.12 if w < 10 else 1.12 - 0.05 * (w - 10) if w < 15 else 0.87
    seat = 1.0 if w < 15 else 0.0
    glow = 0.80 + 0.20 * level
    for mask, sign, on in ((st["windowf"], 1, 1.0), (st["twinf"], -1, min(1.0, s.drops / 2) * 0.8)):
        if on <= 0:
            continue
        gap = np.abs(sign * x - at)
        shadow = (gap < 0.055) * (seat + (1 - seat) * (y < -0.88))
        near[mask] = 0
        near += c["butter"] * (mask * (1 - 0.9 * shadow) * glow * on)[:, None]
        # what falls out of it: up the post and along the sill, with a hard end
        out = np.hypot(sign * x - 0.87, y + 0.87)
        spill = ~mask * np.clip((0.48 + 0.25 * level - out) * 9, 0, 1) * np.clip(1.1 - out, 0, 1)
        near += c["butter"] * (0.75 * spill * glow * on * (0.4 + 0.6 * hush))[:, None]

    keep = []
    for one in st["crumbs"]:
        one[0] += beats
        if one[0] < 6:
            keep.append(one)
            up = -0.7 + 0.26 * one[0]
            lit = np.clip(1.5 - np.abs(y - up) / 0.06, 0, 1) * (one[1] * x > 0.7)
            near += c["butter"] * (lit * min(1.0, (6 - one[0]) / 2) * hush)[:, None]
    st["crumbs"] = keep

    # --- the ones that have been born ---
    for k in range(min(s.drops, len(GAPS))):
        size = 0.09 + (0.10 * float(np.exp(-st["born"] / 5)) + 0.05 * level if k == which else 0.0)
        near += c["star"] * (np.clip(1.6 - st["newf"][k] / size, 0, 1))[:, None]
    if st["born"] < 7:                       # it was as if there had always been a gap there
        t = st["born"]
        halo = np.clip(1.4 - np.abs(st["newf"][which % len(GAPS)] - 0.42 * t) / 0.10, 0, 1) * (1 - t / 7)
        near += c["star"] * (0.9 * halo)[:, None]

    # --- the crumb, out over the sill and up to its place by the time the strings lift ---
    if coming:
        go = 1 - max(0.0, float(s.togo)) / 8
        goal = GAPS[s.drops % len(GAPS)]
        tail = np.zeros(len(fi), np.float32)
        for back in range(4):
            g = max(0.0, go - 0.026 * back)
            if g < 0.62:
                gap = np.where(x > 0.7, np.abs(y + 0.86 - 1.72 * g / 0.62), 9)
            else:
                gap = np.where(y > 0.7, np.abs(x - 0.87 - (goal - 0.87) * (g - 0.62) / 0.38), 9)
            tail = np.maximum(tail, (1 - 0.23 * back) * np.clip(1.6 - gap / 0.075, 0, 1))
        near += c["star"] * tail[:, None]
    rgb[fi] = near
    rgb *= alive
    np.clip(rgb, 0, 1, out=rgb)
