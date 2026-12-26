"""Rain on a window at night. Silver beads hang in a row under the top edges and slowly fatten. On the
posts others run down in jerks, stopping, waiting, swallowing the smaller beads in their way and going
on fatter and faster, with a wet line behind them. Each note lets one go: it falls through the empty
middle, and a beat later you see it land as a ring on the bottom rail.

The drop turns the rain upside down. Long beads shoot up the posts and every one bursts on the ceiling
into a blue crown, points and all. After the second drop the crowns run on along the top edges until
they crash into each other in the middle and drip.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Raindrops", "artist": "Culture Shock", "bpm": 174, "seconds": 249}
SWATCHES = {"silver": "#dce8ff", "wet": "#3a5a86", "crown": "#0a5cff", "ice": "#58d0ff"}
ROUND = (0, 3, 1, 2)  # posts in the order the second drop climbs them


def setup(cube):
    p = Place(cube)
    ax, ay, az = np.abs(cube.xyz).T
    xz = (cube.xyz[:, 0] > 0) * 2 + (cube.xyz[:, 2] > 0)
    # four wet lines on each post, one down each of its own corners
    column = (ax > 0.93) & (az > 0.93) & (np.minimum(np.abs(ax - 1.0), np.abs(ax - 1.3)) < 0.055) \
        & (np.minimum(np.abs(az - 1.0), np.abs(az - 1.3)) < 0.055)
    lane = xz * 4 + (ax > 1.15) * 2 + (az > 1.15)
    col = np.flatnonzero(column)
    flat = (ay > 0.93) & ((ax < 0.93) | (az < 0.93) | (p.arm < 0.3))
    top, low = (np.flatnonzero(flat & (cube.xyz[:, 1] * way > 0)) for way in (1, -1))
    # beads hanging under the top edges, three to an edge, and where each one lands
    along = np.where(ax < az, cube.xyz[:, 0], cube.xyz[:, 2])
    rail = np.where(ax < az, 0, 2) + (np.where(ax < az, cube.xyz[:, 2], cube.xyz[:, 0]) > 0)
    k = np.clip(np.round(along / 0.55), -1, 1).astype(int)
    off = np.abs(along - 0.55 * k)
    under = np.flatnonzero((ay > 0.93) & (np.minimum(ax, az) < 0.93) & (cube.xyz[:, 1] > 0) & (ay < 1.06))
    floor = np.flatnonzero((ay > 0.93) & (np.minimum(ax, az) < 0.93) & (cube.xyz[:, 1] < 0))
    bead = rail * 3 + k + 1
    rng = cube.rng
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "rng": rng,
            "col": col, "lane": lane[col], "y": p.y[col], "post": xz[col],
            "top": top, "top_post": xz[top], "top_arm": p.arm[top], "low": low, "low_post": xz[low], "low_arm": p.arm[low],
            "point": (cube.xyz[top, 1] < 1.2) | (np.floor(p.arm[top] * 7) % 2 == 0),
            "under": under, "u_bead": bead[under], "u_off": off[under], "floor": floor, "f_bead": bead[floor], "f_off": off[floor],
            "at": rng.uniform(-0.8, 1.0, 16), "mass": rng.uniform(0.05, 0.09, 16), "speed": np.zeros(16), "stick": rng.uniform(0, 4, 16),
            "from": np.ones(16), "spot": rng.uniform(-0.8, 0.8, (3, 16)), "small": rng.uniform(0.02, 0.05, (3, 16)),
            "hang": rng.uniform(0.03, 0.08, 12), "fall": np.full(12, 9.0),
            "up": np.full(4, 9.0), "splash": np.full(4, 9.0), "land": np.full(4, 9.0), "was": False, "turn": 0, "half": 0.0}


def render(f, rgb):
    g, c, dt = f.state, f.colour, f.dt
    h, rng = g["hero"], g["rng"]
    s = g["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    running = s.storm > 0.5
    if f.discontinuity or s.drop:
        for name in ("up", "splash", "land", "fall"):
            g[name][:] = 9.0
    lane, y, col = g["lane"], g["y"], g["col"]
    shade = np.zeros((len(col), 3), np.float32)
    hot = np.zeros(4)
    if running:
        # --- upwards: beads climb for one beat and burst on the next ----------------
        second = s.drops >= 2
        if s.drop:
            g["splash"][:] = 0.0                                 # all four at once, this one time
            g["turn"], g["half"] = 0, 0.0
        g["half"] += beats
        n = (ear.beats - s._began) if ear.beat else -1
        if ear.beat:
            g["half"] = 0.0
            if second:
                g["up"][ROUND[n % 4]] = 0.0
            else:                                                # two across from each other, then the other two
                g["up"][[0, 3] if n % 2 == 0 else [1, 2]] = 0.0
        if second and g["half"] >= 0.5 > g["half"] - beats:
            g["up"][ROUND[(ear.beats - s._began + 2) % 4]] = 0.0
        was = g["up"].copy()
        g["up"] += beats
        burst = (was < 0.96) & (g["up"] >= 0.96)
        g["splash"][burst] = 0.0
        climb = np.clip(g["up"] / 0.96, 0, 1.6)
        head = -1.05 + 2.1 * climb**1.25
        tail = -1.05 + 2.1 * np.clip(climb - 0.42, 0, 1.2) ** 1.25
        a, b = head[g["post"]], tail[g["post"]]
        on = (y < a) & (y > b)
        shade[on] = c["silver"] * 0.95
        shade[on & (y < a - 0.28)] = c["crown"]
        # points of the crown hang down from the ceiling
        fresh = np.exp(-g["splash"] / 1.3) * (g["splash"] < 2.5)
        depth = 0.85 * np.sin(np.pi * np.clip(g["splash"] / 1.5, 0, 1)) ** 0.6
        deep = depth[g["post"]] * np.where((lane % 4 == 1) | (lane % 4 == 2), 1.0, 0.40)
        tip = y > 1.02 - deep
        shade[tip] = np.maximum(shade[tip], c["ice"] * (0.9 * fresh[g["post"][tip]] + 0.08)[:, None])
        g["at"][:] = 1.0
        hot = fresh
    else:
        # --- downwards, in jerks -----------------------------------------------------
        if g["was"]:
            g["at"], g["stick"], g["speed"][:] = rng.uniform(0.6, 1.0, 16), rng.uniform(0, 5, 16), 0
            g["mass"], g["from"] = rng.uniform(0.05, 0.08, 16), np.ones(16)
        g["stick"] -= beats
        g["mass"] += 0.0022 * beats * (0.5 + f.energy)
        go = g["stick"] < 0
        if ear.kick or h.note:
            go[rng.integers(0, 16, 2)] = True
        g["speed"][go] = 0.5 + 5.0 * g["mass"][go]               # half the cube's height a beat, fatter is faster
        g["stick"][go] = rng.uniform(1.5, 6.0, int(go.sum())) * (1.5 - 5 * np.clip(g["mass"][go], 0, 0.2))
        g["speed"] *= np.exp(-beats / 0.55)
        g["at"] -= g["speed"] * beats * (g["speed"] > 0.07)
        ate = (g["spot"] > g["at"] - 0.02) & (g["spot"] < g["from"]) & (g["small"] > 0.012)
        g["mass"] = np.minimum(0.21, g["mass"] + 0.45 * (g["small"] * ate).sum(axis=0))
        g["speed"] += 0.5 * ate.any(axis=0)
        g["small"][ate] = 0.0
        g["small"] = np.minimum(0.05, g["small"] + 0.0011 * beats)
        gone = g["at"] < -1.12
        for i in np.flatnonzero(gone):
            g["land"][i // 4] = 0.0
            g["at"][i], g["from"][i], g["mass"][i], g["stick"][i], g["speed"][i] = 1.0, 1.0, 0.045, rng.uniform(1, 6), 0.0
        d = y - g["at"][lane]
        size = g["mass"][lane]
        wet = (d > 0) & (y < g["from"][lane]) & (lane % 4 == 3)
        shade[wet] = c["wet"] * (0.55 * np.exp(-d[wet] / 0.5))[:, None]
        for j in range(3):
            dot = np.abs(y - g["spot"][j][lane]) < g["small"][j][lane] * 0.8
            shade[dot & (lane % 4 != 0)] = c["silver"] * 0.30
        on = (d > -size) & (d < size * 1.6)
        shade[on] = c["silver"] * (0.6 + 0.35 * np.clip(g["speed"][lane[on]], 0, 1))[:, None]
    g["was"] = running
    rgb[col] += shade

    # --- crowns on the ceiling, and rings where something lands on the floor ---------
    if running:
        far = 1.06 if s.drops >= 2 else 0.72
        age = g["splash"][g["top_post"]]
        reach = far * (1 - np.exp(-age / 0.32)) / (1 - np.exp(-1.6 / 0.32))
        arm, bright = g["top_arm"], hot[g["top_post"]]
        body = (arm < reach) & g["point"] & (age < 2.5)
        rim = (np.abs(arm - reach) < 0.10) & (age < 1.6)
        lit = c["crown"] * (1.0 * body * bright)[:, None] + c["silver"] * (rim * np.clip(1.25 - age / 1.6, 0, 1))[:, None]
        rgb[g["top"]] = np.maximum(rgb[g["top"]], lit)
        g["splash"] += beats
    ring = 0.9 * np.minimum(1, g["land"] / 1.6)[g["low_post"]]
    rim = (np.abs(g["low_arm"] - ring) < 0.05) * np.clip(1 - g["land"] / 1.6, 0, 1)[g["low_post"]]
    rgb[g["low"]] = np.maximum(rgb[g["low"]], c["ice"] * (0.8 * rim)[:, None])
    g["land"] += beats
    rgb *= s.light

    # --- the notes: a bead lets go of the top edge, and lands ---------------------------
    if h.note or (s.drops >= 2 and running and ear.snap):
        i = int(np.argmax(g["hang"] + 0.02 * rng.random(12)))
        g["fall"][i], g["hang"][i] = 0.0, 0.0
    g["hang"] = np.minimum(0.15, g["hang"] + 0.010 * beats)
    size, sway = g["hang"][g["u_bead"]], 0.45 + 0.35 * h.level
    if not running:
        rgb[g["under"][g["u_off"] < size]] = c["silver"] * sway * s.hero_light
    age = g["fall"][g["f_bead"]] - 0.85                          # nearly a beat in the air
    out = np.abs(g["f_off"] - 0.34 * np.sqrt(np.clip(age, 0, 1))) < 0.035
    hit = out & (age > 0) & (age < 1.2)
    rgb[g["floor"][hit]] = c["silver"] * ((1.2 - age[hit]) / 1.2)[:, None] * s.hero_light
    g["fall"] += beats
    np.clip(rgb, 0, 1, out=rgb)
