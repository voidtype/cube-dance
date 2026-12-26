"""A cube cut dead across its long diagonal is a perfect hexagon, and this is the spell that finds it.
A sheet of sick violet comes in at a front corner as a dot, opens to a triangle whose three points crawl
along the edges, drops back and tries again, deeper. Each snare throws a pale sheet clean through the frame.
On the drop it reaches the middle and stops, and all six sides burn poison green with a mark smoking at each
point. The growl clunks the hexagon over to the next corner, and the violet inside keeps hitting its walls."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "H E X", "artist": "Rezz, 1788-L", "bpm": 180, "seconds": 207}
SWATCHES = {"violet": "#7a12ff", "bruise": "#3a0590", "poison": "#4dff0a", "bile": "#c8ff3a", "pale": "#d9a8ff"}
FRONT = (1, 3, 7, 5)  # the crowd's four corners, going round


def setup(cube):
    # Steps along the edges from a corner: 0 there, 1 at its neighbours, 3 at the far one.
    # A sheet square to the long diagonal is one value of this, and 1 to 2 is exactly six edges.
    depth = [np.abs(cube.xyz - cube.corner_xyz[c]).sum(axis=1).astype(np.float32) / 2.6 for c in FRONT]
    loops = []
    for c in FRONT:
        ring = [c ^ 1, c ^ 3, c ^ 2, c ^ 6, c ^ 4, c ^ 5]
        place = np.full(cube.n, -9.0, np.float32)
        for k in range(6):
            idx, along = cube.route(ring[k], ring[(k + 1) % 6])
            new = place[idx] < -5
            place[idx[new]] = k + along[new]
        loops.append(place)
    return {"hero": Hero("bass", 60, 320), "score": Score(), "u": depth, "loop": loops,
            "y": cube.xyz01[:, 1], "lane": cube.rng.random(cube.n).astype(np.float32),
            "at": 0, "was": 0, "turn": 9.0, "deep": 0.1, "goal": 0.1, "try": 0, "wide": 0.0, "mark": 0.0,
            "throws": [], "smoke": 0.0, "push": 0.0, "hit": 0.0, "sway": 0.0}


def band(u, at, half, edge=0.03):
    return np.clip((half - np.abs(u - at)) / edge + 0.5, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["throws"].clear()
        st.update(deep=0.1, goal=0.1, turn=9.0, wide=0.0)
    alive = min(1.0, 3 * f.energy)
    ease = lambda name, to, time: st.__setitem__(name, st[name] + (to - st[name]) * (1 - np.exp(-beats / time)))
    storm = s.storm > 0.6
    drive = s.drive
    squeeze = float(np.clip(1 - s.togo / 8, 0, 1))  # the last two bars before a drop close it down
    st["turn"] += beats
    st["smoke"] += beats
    st["sway"] += beats / 16
    st["hit"] *= np.exp(-beats / 0.6)
    if s.drop:
        st.update(wide=0.02, turn=9.0, mark=0.0)
        st["throws"].clear()

    # --- what each sound does -------------------------------------------------
    if ear.beat:
        st["hit"] = 1.0
        st["mark"] += 1
        st["push"] = 1.0
        if not storm:
            st["try"] += 1
            step = st["try"] % 8
            if step == 0:
                st["was"], st["at"], st["turn"] = st["at"], (st["at"] + 1) % 4, 0.0
            deeper = min(1.0, s.opened / 48)
            reach = (0.45, 0.75, 0.3, 0.95, 0.5, 1.05, 0.7, 1.35)[step]
            st["goal"] = reach * (0.7 + 0.3 * deeper)
    if storm and h.note and st["turn"] > 1.9 and s.since > 3:
        st["was"], st["at"], st["turn"] = st["at"], (st["at"] + (1 if s.drops % 2 else 3)) % 4, 0.0
    if ear.snap and drive > 0.4 and (not st["throws"] or st["throws"][-1][0] > 1.4):
        st["throws"] = st["throws"][-1:] + [[0.0, (st["at"] + 2) % 4]]
    st["push"] *= np.exp(-beats / 0.7)

    u = st["u"][st["at"]]
    if storm:
        # --- the hexagon ------------------------------------------------------
        ease("wide", 0.36, 0.3)  # each side stops short of its points
        clunk = min(1.0, st["turn"] / 0.3)
        loop = st["loop"][st["at"]]
        six = band(u, 1.5, st["wide"])
        if clunk < 1:
            six = np.maximum(six * clunk, band(st["u"][st["was"]], 1.5, st["wide"]) * (1 - clunk))
        scene = (s.scene + 2 * (s.drops > 1)) % 4
        side = np.floor(loop)
        if scene == 1:    # the sides take turns, three and three
            six = six * np.where((side + st["mark"] // 2) % 2 < 1, 1.0, 0.1)
        elif scene == 2:  # a bright side walks round the other five
            six = six * np.where((side - st["mark"]) % 6 < 3, 1.0, 0.1)
        elif scene == 3:  # its opposite number, laced through it
            other = band(st["u"][(st["at"] + 2) % 4], 1.5, st["wide"])
            rgb += c["violet"] * (0.55 * other * (six < 0.05) * (np.floor(st["loop"][(st["at"] + 2) % 4]) % 2 < 1))[:, None]
        glow = 0.65 + 0.25 * st["hit"] + 0.2 * h.level
        rgb += c["poison"] * (six * glow)[:, None]
        # a mark on every point, moving round a step at a time
        near = np.abs((loop + 0.5) % 1.0 - 0.5)
        rgb += c["bile"] * (np.clip(1.6 - near / 0.06, 0, 1) * (loop > -5) * (0.5 + 0.5 * st["hit"]))[:, None]
        # violet shut inside, throwing itself at the wall on each kick
        pen = band(u, 0.2 + 0.62 * st["push"], 0.12)
        rgb += c["violet"] * (pen * (0.45 + 0.55 * ear.rumble))[:, None]
    else:
        # --- the sheet that keeps trying ----------------------------------------
        st["wide"] = 0.02
        if drive < 0.4:  # a breakdown: one slow breath
            st["goal"] = 0.65 + 0.55 * np.sin(2 * np.pi * st["sway"])
        ease("deep", st["goal"] * (1 - 0.8 * squeeze), 0.22 if drive > 0.4 else 2.0)
        deep = st["deep"]
        loud = float(np.clip((s.opened - 24) / 16, 0, 1)) * drive
        thick = 0.07 + 0.07 * st["hit"] * drive
        for turn, much in ((0, 1.0), (2, loud)):
            if much < 0.05:
                continue
            v = st["u"][(st["at"] + turn) % 4]
            sheet = band(v, deep, thick)
            body = np.clip((deep - v) / 0.04, 0, 1) * (v > deep - (0.42 if turn == 0 else 0.2))
            rgb += c["violet"] * (body * much * (0.24 + 0.5 * ear.rumble * drive))[:, None]
            rgb += c["pale"] * (sheet * much * (0.75 + 0.25 * h.level))[:, None]
        if loud > 0.05:  # the hexagon nearly there: three sides of six, swapped on the backbeat
            loop = st["loop"][st["at"]]
            half = (np.floor(loop) + st["mark"] // 2) % 2 < 1
            rgb += c["poison"] * (half * (loop > -5) * loud * (np.abs(loop % 1.0 - 0.5) < 0.3) * (0.03 + 0.55 * st["hit"]))[:, None]

    # --- a sheet thrown right through on the snare ------------------------------------
    for one in st["throws"]:
        one[0] += beats
        rgb += c["pale"] * (band(st["u"][one[1]], 2.6 * one[0], 0.13) * 0.9 * (one[0] < 1.3))[:, None]
    # --- smoke off the points, up the posts -------------------------------------------
    curl = (st["y"] * 3 - st["smoke"] * 0.35 + 0.25 * np.sin(9 * st["y"] + st["smoke"])) % 1.0
    wisp = np.clip(1 - curl / 0.4, 0, 1) * (st["lane"] < 0.2)
    rgb += c["bruise"] * (wisp * (0.55 if drive < 0.4 else 0.35))[:, None]
    rgb *= alive * s.light * (1 - 0.6 * squeeze)
    # The hero goes last: its point is still there in the dark
    rgb += c["pale"] * (np.clip((0.12 - u) / 0.03, 0, 1) * (1 - s.light) * s.hero_light * 0.8 * alive)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
