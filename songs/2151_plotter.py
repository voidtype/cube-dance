"""A pen plotter that starts work at six, before anyone's up. A pale arm slides along the front of the
cube and a carriage rides up and down it, so two lines always cross where the coral nib is. The nib
goes down, rules one straight blue-black line along an edge, lifts, crosses the empty page, thinks.

Paper shows only where the arm has just been, night grey at first and cream by the time it's light.
Notes are written on the spot as short blue ticks. With the beat it rules a line and moves on every
beat. The drop gives it the whole page: arm and nib whip from corner to corner, two lines a beat, the
strokes run off the front into the depth of the cube, and every two bars the sheet is torn away.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "-  -  - 12562649_6am (Ready to Write)_(Original Mix)", "artist": "", "bpm": 125.0, "seconds": 168}
SWATCHES = {"night": "#34406e", "cream": "#ffd996", "ink": "#0a34ff", "wet": "#8fb4ff", "nib": "#ff3a22"}
IN = 0.86  # the middle of the truss
CORNERS = np.array([[-IN, IN], [IN, IN], [IN, -IN], [-IN, -IN]])  # clockwise from top left


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("lead", 290, 1000), "score": Score(), "at": g,
            "x": g.x.astype(np.float32), "y": g.y.astype(np.float32),
            "near": np.where(g.z > 0.70, 1.0, np.where(g.z < -0.70, 0.45, 0.0)).astype(np.float32),
            "depth": (np.abs(g.z) <= 0.70) & (np.abs(g.x) > 0.70), "back": ((1 - g.z) / 2).astype(np.float32),
            "line": (np.maximum(np.abs(g.x), np.abs(g.y)) > 0.88) & (g.z > 0.70),  # a ruled line is thin: the outside only
            "rail": np.abs(g.y) > 0.70, "post": np.abs(g.x) > 0.70,
            "ink": np.zeros(cube.n, np.float32), "paper": np.zeros(cube.n, np.float32),
            "pos": CORNERS[3].copy(), "path": [], "corner": 3, "turn": 0, "down": 0.0, "count": 0,
            "runs": [], "dawn": 0.0, "stamp": 0.0, "full": 0.0, "kick": 0.0, "clap": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, ink, paper = st["x"], st["y"], st["ink"], st["paper"]
    if f.discontinuity:
        ink[:] = 0
        paper[:] = 0
        st["path"].clear()
        st["runs"].clear()
    alive = min(1.0, 3 * f.energy)
    flat_out = s.storm > 0.6 and s.drive > 0.4 or s.since < 16
    st["full"] += (flat_out - st["full"]) * (1 - np.exp(-beats / 0.6))
    full = st["full"]
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.4)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["dawn"] = min(1.0, st["dawn"] + 1 / 160)

    # --- the machine's orders: [corner to go to, pen down, beats to take] ---------------
    if s.drop:
        ink[:] = 0
        paper[:] = 0
        st["path"].clear()
    if ear.beat:
        st["count"] += 1
        n, at = st["count"], st["corner"]
        working = s.drive > 0.5
        if flat_out:
            if n % 8 == 0:  # tear the sheet off
                ink *= 0.15
                st["turn"] += 1
            step = 1 if st["turn"] % 2 == 0 else -1
            st["path"] = [[(at + step) % 4, True, 0.46], [(at + 2 * step) % 4, True, 0.46]]
            if n % 4 == 3:  # straight across the page and back along an edge
                st["path"] = [[(at + 2) % 4, False, 0.40], [(at + 2 + step) % 4, True, 0.50]]
        elif working and (n % 2 == 0 or not st["path"]) and s.togo > 4:
            step = (1, 1, -1, 1, -1, -1)[n // 2 % 6]
            st["path"] = [[(at + step) % 4, True, 0.9], [(at + step + 2) % 4, False, 0.7]]
        elif not working and n % 4 == 0 and s.togo > 4:
            step = (1, -1, -1)[n // 4 % 3]
            st["path"] = [[(at + step) % 4, True, 1.9], [(at + step + (2 if n % 8 else 1)) % 4, False, 1.1]]
    was = st["pos"].copy()
    pen = False
    if st["path"] and not f.freeze:
        order = st["path"][0]
        if len(order) == 3:
            order += [0.0, st["pos"].copy()]
        order[3] = min(1.0, order[3] + beats / order[2])
        e = order[3] * order[3] * (3 - 2 * order[3])
        st["pos"] = order[4] + (CORNERS[order[0]] - order[4]) * e
        pen = order[1]
        if order[3] >= 1:
            st["corner"] = order[0]
            if pen and (flat_out or order[0] % 2 == 0):
                st["runs"] = st["runs"][-3:] + [[0.0, CORNERS[order[0]].copy()]]
            st["path"].pop(0)
    px, py = st["pos"]
    st["down"] += (pen - st["down"]) * (1 - np.exp(-beats / 0.1))

    # --- ink and paper ------------------------------------------------------------------
    ink -= np.float32(beats / (7 if not flat_out else 3.5))  # dries from bright to dark, then it's gone
    np.maximum(ink, 0, out=ink)
    paper -= np.float32(beats / (1.8 + 0.5 * full))
    np.maximum(paper, 0, out=paper)
    x0, x1, y0, y1 = min(was[0], px), max(was[0], px), min(was[1], py), max(was[1], py)
    if x1 - x0 > 1e-4:
        swept = (x > x0 - 0.02) & (x < x1 + 0.02) & st["rail"] & ~st["line"] & (st["near"] > 0.9 - 0.5 * full)
        paper[swept] = 1
    if full > 0.5 and y1 - y0 > 1e-4:  # the whole page: the carriage bares the posts too
        paper[(y > y0 - 0.02) & (y < y1 + 0.02) & st["post"] & ~st["line"] & (st["near"] > 0.9)] = 1
    if pen:
        ink[(x > x0 - 0.03) & (x < x1 + 0.03) & (np.abs(y - py) < 0.18 + abs(y1 - y0)) & (y > y0 - 0.18)
            & (y < y1 + 0.18) & (np.abs(x - px) < 0.18 + abs(x1 - x0)) & st["line"]] = 1
    for run in st["runs"]:  # a stroke that runs off the front and into the depth
        run[0] += beats
        if run[0] < 1.2:
            ink[st["depth"] & (np.abs(x - run[1][0]) < 0.2) & (np.abs(y - run[1][1]) < 0.2) & (st["back"] < run[0])] = 0.8
    st["runs"] = [run for run in st["runs"] if run[0] < 1.2]
    # Notes: short ticks written where the arm and the carriage are, higher notes further up
    st["stamp"] *= np.exp(-beats / 0.5)
    if h.note:
        st["stamp"] = 1.0
        tall = -0.6 + 1.2 * h.pitch
        ink[(np.abs(x - px * 0.75) < 0.05) & st["rail"] & (st["near"] > 0.9)] = 1
        ink[(np.abs(y - tall) < 0.045) & st["post"] & (st["near"] > 0.9)] = 1

    page = c["night"] * 0.8 + (c["cream"] - c["night"] * 0.8) * st["dawn"]
    clear = 1 - np.minimum(1, ink * 1.6)
    rgb += page * (paper * clear * st["near"] * (0.36 + 0.26 * full + 0.14 * st["kick"] * s.drive) * alive)[:, None]
    wet = np.clip(ink * 5 - 4, 0, 1)[:, None]
    shade = np.where(st["near"] > 0, st["near"], 0.7)
    rgb += (c["ink"] + (c["wet"] - c["ink"]) * wet) * (
        ink * shade * (0.60 + 0.25 * full + 0.20 * ear.rumble * s.drive) * alive)[:, None]
    # Ruler marks up the front posts jump on the snare
    marks = (np.abs((y * 5) % 1 - 0.5) < 0.09) & st["post"] & (st["near"] > 0.9)
    rgb += page * (marks * clear * st["clap"] * 0.8 * s.drive * alive)[:, None]
    rgb *= s.light

    # --- arm, carriage and nib --------------------------------------------------------------
    thick = 0.045 + 0.02 * st["kick"] * s.drive
    arm = (np.abs(x - px * (1.0 if abs(px) < 0.72 else 1.14)) < thick + 0.02) & (st["near"] > 0) & (st["rail"] | st["post"])
    ride = (np.abs(y - py) < thick) & st["post"] & (st["near"] > 0)
    bar = (arm | ride) * st["near"]
    glow = (0.42 + 0.20 * full + 0.25 * st["kick"] * s.drive) * alive * s.hero_light
    rgb *= (1 - 0.7 * (bar > 0))[:, None]
    rgb += c["cream"] * (bar * glow)[:, None]
    gap = np.maximum(np.abs(x - px), np.abs(y - py))
    size = (0.17 + 0.08 * st["stamp"] + 0.03 * st["down"]) * f.size
    # Out over the empty page the nib shows on the rails above and below it, and on the posts beside it
    ghost = np.minimum(np.abs(x - px) + 9.0 * ~st["rail"], np.abs(y - py) + 9.0 * ~st["post"]) < 0.035 + 0.05 * st["stamp"]
    spot = ((gap < size) | ghost) & (st["near"] > 0.9)
    rgb *= (1 - 0.85 * spot)[:, None]
    rgb += c["nib"] * (spot * (0.65 + 0.45 * max(h.level, st["stamp"])) * alive * s.hero_light)[:, None]
