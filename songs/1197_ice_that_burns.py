"""Gas locked in ice at the bottom of the sea. Small white cells are stacked in one dark corner of the
frame, two hard walls each, with a warm coral speck pacing between them. Kicks groan outwards through the
walls, and a snare melts one cell, which slowly seals itself again. Her voice is on the roof: each note is a
pale bar that opens from the middle of a top edge for as long as she holds it, then lets go and slides off
down the posts. The breakdown is only the lattice, the specks and her. At the drop the ice is suddenly
everywhere, and it breaks from the top down: the walls go, the specks pour out of the corner by the hundred
and an apricot flame stands on the lump that's left. Later the flame moves house, and in the second drop two
lumps burn at once, one of them hanging from the roof, while the ice snaps from both sides to the middle.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Get Free (feat. Amber Coffman) - Andy C Remix", "artist": "Major Lazer/Amber Coffman/Andy C",
        "bpm": 176.0, "seconds": 321}
SWATCHES = {"ice": "#cfeaff", "deep": "#1c5cff", "coral": "#ff4a30", "apricot": "#ff9a2e", "breath": "#ffd9c4"}
CELLS = 7  # along each edge


def setup(cube):
    g = Place(cube)
    n = np.arange(cube.n)
    p01 = np.clip(cube.xyz01, 0, 1).astype(np.float32)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    u = p01[n, axis]
    place = np.minimum((u * CELLS).astype(int), CELLS - 1)
    cell = g.edge * CELLS + place
    count = 12 * CELLS
    home = np.zeros((count, 3), np.float32)
    size = np.maximum(np.bincount(cell, minlength=count), 1)
    for k in range(3):
        home[:, k] = np.bincount(cell, p01[:, k], minlength=count) / size
    signs = (cube.corner_xyz > 0).astype(np.float32)
    # Walking distance along the frame from each corner, in edges
    far = np.abs(p01[None] - signs[:, None]).sum(axis=2).astype(np.float32)
    cell_far = np.abs(home[None] - signs[:, None]).sum(axis=2)
    # Once round the roof, 0 to 4, and how far below it each light is
    x, z = p01[:, 0], p01[:, 2]
    side = np.stack((1 - z, 1 - x, z, x), 1).argmin(axis=1)  # front, right, back, left
    ring = np.choose(side, (x, 1 + (1 - z), 2 + (1 - x), 3 + z)).astype(np.float32)
    up = axis == 1
    post = np.where(x > 0.5, np.where(z > 0.5, 1.0, 2.0), np.where(z > 0.5, 0.0, 3.0))
    ring = np.where(up, post, ring).astype(np.float32)
    below = np.where(up, 1 - p01[:, 1], np.where(p01[:, 1] > 0.5, 0.0, 9.0)).astype(np.float32)
    aside = [np.abs((ring - k - 0.5 + 2) % 4 - 2) + below for k in range(4)]  # from the middle of each top edge
    lane = g.lane.astype(np.float32)
    lean = [d + 0.7 * (d - np.abs(p01[:, 1] - (k >> 1 & 1))) for k, d in enumerate(far)]  # flames are tall
    return {
        "hero": Hero("voice", 300, 1000), "score": Score(), "at": g, "cell": cell,
        "frac": (u * CELLS - place).astype(np.float32), "far": far, "cell_far": cell_far, "home": home,
        "aside": aside, "lean": lean, "some": lane * 7.3 % 1.0, "y": p01[:, 1], "x": p01[:, 0],
        "lane": g.lane.astype(np.float32), "pace": (0.7 + 0.6 * g.lane).astype(np.float32),
        "stride": cube.rng.random(count), "ice": np.zeros(count), "melt": np.zeros(count),
        "beat": 0.0, "pour": 0.0, "groans": [], "notes": [], "side": 0, "hit": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["groans"].clear(), st["notes"].clear()
        st["melt"][:] = 0
    step = dt / s.span
    st["beat"] += step
    beat, cell = st["beat"], st["cell"]
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-step / 0.5)
    alive = min(1.0, 4 * f.energy)
    storm, since, second = s.storm, s.since, s.drops >= 2
    raging = storm > 0.3 and s.drops > 0
    scene = s.scene % 3 if raging else 0

    # Which corners hold the ice
    seat, other = 1, 6
    if raging and scene == 1:  # the flame moves house every four bars
        seat = (1, 5, 4, 0)[int(since // 16) % 4]
    seats = (seat, other) if raging and second else (seat,)

    # --- the ice ---------------------------------------------------------------------
    reach = 0.62 + 0.16 * min(4, s.opened // 32) if not s.drops else 0.95
    if s.togo < 32:
        reach += 0.5 * (1 - s.togo / 32)
    goal = np.zeros(len(st["ice"]))
    for k in seats:
        goal = np.maximum(goal, st["cell_far"][k] < (0.75 if raging else reach))
    # Broken from the top down, or from both sides to the middle
    front, crack = 2.0, None
    loop = since if since < 32 else since % 16 if scene == 2 and raging else 99.0
    if loop < 7:
        front = 1.08 - max(0.0, loop - 0.5) / 4.0
        height = 1 - 2 * np.abs(st["home"][:, 0] - 0.5) if second else 1 - st["home"][:, 1]
        whole = (1 - height) < front
        goal = np.maximum(goal, whole)
        line = 2 * np.abs(st["x"] - 0.5) if second else st["y"]
        crack = np.clip(1.6 - np.abs(line - front) / 0.05, 0, 1) * (front > -0.05)
    rate = np.where(goal > st["ice"], 1.5 if s.since > 1 else 0.02, 0.25 if raging else 1.5)
    st["ice"] += (goal - st["ice"]) * (1 - np.exp(-step / rate))
    if ear.snap and alive > 0.3:
        full = np.flatnonzero((st["ice"] > 0.6) & (st["melt"] < 0.2))
        if len(full):
            st["melt"][full[int(st["stride"][int(ear.beats) % 84] * len(full))]] = 1.0
    st["melt"] *= np.exp(-step / 2.5)
    if ear.kick:
        st["groans"] = st["groans"][-2:] + [0.0]
    st["groans"] = [v + 0.9 * step for v in st["groans"] if v < 3]
    ice, melt = (st[k].astype(np.float32)[cell] for k in ("ice", "melt"))
    frac, far = st["frac"], st["far"][seat]
    wall = (np.abs(frac - 0.5) > 0.40).astype(np.float32) * ice * (1 - 0.92 * melt)
    shove = np.zeros(len(far), np.float32)
    for v in st["groans"]:
        shove += np.clip(1.5 - np.abs(far - v) / 0.12, 0, 1) * np.exp(-v / 1.2)
    rgb += c["ice"] * (wall * (0.40 + 0.6 * np.minimum(shove, 1)) * alive)[:, None]
    rgb += c["deep"] * (wall * 0.35 * alive)[:, None]

    # The speck in each cell paces wall to wall. A melted cell lets it swell.
    walk = np.abs((beat * 0.25 * (0.7 + 0.6 * st["stride"]) + 7 * st["stride"]) % 2 - 1)
    spot = np.abs(frac - (0.2 + 0.6 * walk).astype(np.float32)[cell])
    speck = np.clip(1.6 - spot / (0.075 + 0.2 * melt), 0, 1) * ice
    rgb += c["coral"] * (speck * (0.75 + 0.45 * h.shine) * alive)[:, None]

    # --- the pour and the flame ----------------------------------------------------
    st["pour"] += step * (0.45 + 0.8 * ear.rumble)
    if raging:
        for j, k in enumerate(seats):
            away = st["far"][k]
            if scene != 1 or second:
                run = away * 4.5 - float(st["pour"]) * st["pace"] + 9.7 * st["lane"]
                run -= np.floor(run)
                some = st["some"] < (0.5 if len(seats) > 1 else 0.85)
                opened = away < 0.7 * since  # they come out of the corner first
                bits = np.clip(3 - np.abs(run - 0.5) * 26, 0, 1) * some * opened
                rgb += c["coral"] * (bits * 1.0 * storm)[:, None]
            lean = st["lean"][k]
            lick = (0.80 + 0.42 * ear.rumble + 0.16 * st["hit"] + 0.20 * np.sin(2.6 * beat + 40 * st["lane"])
                    + 0.12 * np.sin(4.3 * beat + 23 * st["lane"]))
            lick = lick * (1.25 if scene == 1 else 1.0) * min(1.0, since / 1.5)
            inside = np.clip((lick - lean) * 14, 0, 1)
            hot = np.clip(1 - lean / np.maximum(lick, 0.1), 0, 1)[:, None]
            flame = c["coral"] * (1 - hot) + c["apricot"] * hot
            rgb += flame * (inside * (1 - 0.75 * (wall > 0.2)) * (0.6 + 0.4 * st["hit"]) * storm)[:, None]
    if crack is not None:
        rgb += c["ice"] * (crack * 1.0)[:, None]
    rgb *= s.light * (1 - 0.35 * h.shine)

    # --- her voice, on the roof --------------------------------------------------
    if h.note:
        st["side"] = (st["side"] + 1) % 4
        st["notes"] = st["notes"][-2:] + [[0.0, 0.0, (0, 2, 1, 3)[st["side"]]]]
    for i, note in enumerate(st["notes"]):
        held = h.on and i == len(st["notes"]) - 1
        note[0] = min(note[0] + step * (0.55 if held else 0.9), 1.6)
        note[1] += 0.0 if held else step * 1.1
        if note[1] > 1.55:
            continue
        gap = st["aside"][note[2]]
        bar = np.clip((0.14 + note[0] - gap) * 25, 0, 1) * np.clip((gap - note[1]) * 25 + (note[1] == 0), 0, 1)
        glow = (0.75 + 0.45 * h.level) if held else 0.75 * (1 - note[1] / 1.6)
        tone = c["breath"] if held else c["coral"] * 0.5 + c["breath"] * 0.5
        rgb *= (1 - 0.8 * bar)[:, None]
        rgb += tone * (bar * glow * alive * s.hero_light)[:, None]
    st["notes"] = [v for v in st["notes"] if v[1] <= 1.55]
