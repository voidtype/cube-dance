"""An eye test. The frame is a dim, milky smear of rose that swims with the bass, and on every snare a
heavy round lens drops into a holder at one corner of it, clack: inside a good one the lines are white and
sharp, inside a bad one they swim double. At the drop the right pair falls in, one red lens and one cyan,
and only where they overlap is there pure white. Each kick knocks them apart and they slide back together,
wiping white across the front. Later scenes ask "one, or two?", peer through two pinholes, and turn the
whole front into a chart whose bars shrink row by row. The lead reads tumbling Es down the front posts."""
import math

import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "18. Rms - Back To Reality", "artist": "", "bpm": 175, "seconds": 311}
SWATCHES = {"rose": "#ff4f86", "milk": "#a78fc0", "white": "#ffffff", "red": "#ff1424", "cyan": "#00d8ff",
            "mint": "#7dffc4"}
ROWS = np.array([0.0, 0.66, 1.20, 1.64, 1.98, 2.24])  # the chart: each letter smaller than the last


def setup(cube):
    use = np.flatnonzero(cube.xyz[:, 2] > -0.2)  # the far side stays dark
    xyz = cube.xyz[use].astype(np.float32)
    x, y, z = xyz.T
    front = z > 0.85
    chart = front & (np.abs(x) > 0.85) & (np.abs(y) < 1.14)
    down = 1.12 - y
    row = np.clip(np.searchsorted(ROWS, down, side="right") - 1, 0, 4)
    v = np.clip((down - ROWS[row]) / np.diff(ROWS)[row], 0, 1)
    u = np.clip((np.abs(x) - 0.97) / 0.36, 0, 1)
    solid = v < 0.86  # a gap under each letter
    v = v / 0.86
    bars = (v < 0.22) | (np.abs(v - 0.5) < 0.11) | (v > 0.78)
    # an E facing either way, on its back, and on its face
    letters = [chart & solid & w for w in (bars | (u < 0.3), bars | (u > 0.7), (v > 0.7) | (u < 0.3) | (u > 0.7),
                                           (v < 0.3) | (u < 0.3) | (u > 0.7))]
    # the outermost strips only: the thinnest line this frame can draw
    off = np.square(1.31 - np.abs(xyz))
    thin = (np.sqrt(off.sum(1) - off.max(1)) < 0.12).astype(np.float32)
    return {"use": use, "draw": np.zeros((len(use), 3), np.float32), "thin": np.maximum(thin, 0.10), "spots": np.flatnonzero(chart), "gap": solid,
            "hero": Hero("lead", 330, 1500), "score": Score(), "x": x, "y": y,
            "depth": np.where(front, 1.0, 0.45).astype(np.float32), "front": front,
            "chart": chart, "row": row, "letters": np.array(letters), "face": np.zeros(5, int), "read": np.zeros(5),
            "at_row": 0, "kick": 0.0, "swim": 0.0, "lens": [], "count": 0, "clack": 0.0, "turn": 0.0,
            "swap": 0}


def add(rgb, amount, colour):
    rgb += amount[:, None] * colour


def render(f, out):
    st, c = f.state, f.colour
    rgb = st["draw"]
    rgb.fill(0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, float(f.dt / s.span)
    x, y, depth, front = st["x"], st["y"], st["depth"], st["front"]
    if f.discontinuity:
        st["lens"].clear()
        st.update(kick=0.0, clack=0.0)
        st["read"][:] = 0
    alive = float(min(1.0, 4 * f.energy))
    busy = max(s.storm, s.drive)
    storm = s.storm > 0.5 or s.drive > 0.8 and s.drops > 0
    scene = s.scene % 4 if storm else -1
    second = s.drops > 0 and s.drops % 2 == 0

    # --- what's heard
    st["kick"] = 1.0 if ear.kick else st["kick"] * math.exp(-db / 0.7)
    st["clack"] *= math.exp(-db / 0.5)
    st["swim"] += db * (0.10 + 0.25 * float(ear.rumble))
    st["turn"] += db / 8
    st["swap"] += int(ear.beat)
    if ear.snap:
        st["count"] += 1
        st["clack"] = 1.0
        if not storm and (not st["lens"] or st["lens"][-1][0] > 0.9):
            st["lens"].append([0.0, st["count"] % 3 == 2, st["count"] % 4])

    # --- the smear: broad soft patches that slide round the frame and never quite settle
    wave = np.sin(2.0 * x + 1.4 * y - 6.28 * st["swim"]) + np.sin(1.7 * y - 1.1 * x + 4.1 * st["swim"])
    fog = np.clip(0.16 + 0.24 * wave, 0, 1) * (0.5 + 0.5 * float(ear.rumble) + 0.5 * st["kick"]) * depth * alive
    left = np.clip(0.5 + 0.35 * x, 0, 1)[:, None]
    smear = fog[:, None] * (c["rose"] * (1 - left) + c["milk"] * left)

    if not storm:
        # --- lenses fall into the holders at the four corners and drop out again
        rgb += smear * (1.0 if s.drive > 0.5 else 0.8)
        for lens in list(st["lens"]):
            lens[0] += db
            age, bad, spot = lens
            newest = lens is st["lens"][-1]
            gone = 0.0 if newest else min(1.0, st["lens"][-1][0])
            if gone >= 1 or age > 12:
                st["lens"].remove(lens)
                continue
            hx, hy = ((-0.8, 0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, -0.8))[spot]
            go = min(1.0, age / 0.5)
            cy = hy + 2.6 * (1 - go * go) - 3.0 * gone * gone
            r = np.hypot(x - hx, y - cy)
            glass = (r < 0.95) * depth
            rgb *= (1 - 0.95 * (r < 1.12))[:, None]
            if bad:
                swim = 0.5 + 0.5 * np.sin(9 * (x + y) + 12.6 * st["swim"])
                add(rgb, glass * swim * 0.8 * alive, c["rose"])
                add(rgb, glass * (1 - swim) * 0.6 * alive, c["cyan"])
            else:
                add(rgb, glass * st["thin"] * (0.7 + 0.3 * st["clack"]) * alive, c["white"])
            edge = np.clip(1.6 - np.abs(r - 1.02) / 0.05, 0, 1) * depth
            add(rgb, edge * (0.5 + 0.5 * st["clack"]) * alive, c["mint"])
    else:
        # --- two lenses, red and cyan, and white only where they agree
        st["lens"].clear()
        k = st["kick"]
        reach = depth * alive
        rgb += smear * 0.35
        if scene == 0 or s.since < 2:
            apart = 0.25 + 1.0 * k
            way = st["count"] % 4 * math.pi / 4 + (math.pi / 2 if second else 0)
            fall = 2.8 * max(0.0, 1 - s.since / 0.6) ** 2
            dx, dy = apart * math.cos(way), apart * math.sin(way) + fall
            a = np.hypot(x - dx, y - dy) < 1.72
            b = np.hypot(x + dx, y + dy - 2 * fall) < 1.72
        elif scene == 1:  # one, or two?
            v = x if st["swap"] // 8 % 2 == 0 else y
            v = v if st["swap"] % 2 else -v
            a, b = v > 0.05 - 0.75 * k, v > 0.05 + 0.75 * k
        elif scene == 2:  # two pinholes going round, one each way, white as they pass
            t = 6.2832 * st["turn"]
            size = 0.85 + 0.35 * k
            a = np.hypot(x - 1.15 * math.cos(t), y - 1.15 * math.sin(t)) < size
            b = np.hypot(x - 1.15 * math.cos(-t * (2 if second else 1)), y - 1.15 * math.sin(-t * (2 if second else 1))) < size
            far = np.hypot(x + 1.15 * math.cos(t), y + 1.15 * math.sin(t)) < size
            a = a | far
        else:  # the chart: bars that get smaller towards the floor, sliding out of line
            row = st["row"]
            wide = 1.5 - 0.24 * row
            shift = (0.35 + 0.9 * k) * np.where(row % 2, 1, -1) * (1 if st["count"] % 2 else -1)
            on = (st["gap"] | ~st["chart"]) & ((row + st["swap"]) % 5 != 4)
            a, b = on & (np.abs(x - shift) < wide), on & (np.abs(x + shift) < wide)
        both = a & b
        add(rgb, both * st["thin"] * reach * (0.68 + 0.32 * k), c["white"] if not second else 0.6 * c["white"] + 0.4 * c["mint"])
        add(rgb, (a & ~b) * reach * (0.55 + 0.45 * k), c["red"])
        add(rgb, (b & ~a) * reach * (0.55 + 0.45 * k), c["cyan"])
    rgb *= float(s.light)

    # --- the chart of tumbling Es, read by the lead
    read = st["read"]
    read *= math.exp(-db / (0.5 if busy > 0.5 else 1.6))
    if h.note:
        st["at_row"] = (st["at_row"] + 1) % 5
        read[st["at_row"]] = 1.0
        st["face"][st["at_row"]] = (st["face"][st["at_row"]] + 1 + st["count"] % 2) % 4
    row, spots = st["row"], st["spots"]
    lit = read[row[spots]]
    mark = st["letters"][st["face"][row[spots]], spots]
    rgb[spots] *= (1 - np.minimum(1, 1.6 * lit) * s.hero_light)[:, None]
    rgb[spots] += (mark * lit * alive * s.hero_light)[:, None] * c["white"]
    out[st["use"]] = np.clip(rgb, 0, 1)
