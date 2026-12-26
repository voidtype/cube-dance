"""A giant gobstopper sits in the front of the frame. Every lick is a wet, wavy, shining edge that slurps up it on a slant and
takes the coat off, so bands of aniseed, mint, custard, blueberry, liquorice and rose climb the posts. The bass sucks on it and it
shrinks before each drop. Then the bite: a white crack, and it's all in pieces. Hard shards of every old coat rattle along the
edges, thrown by each kick and changing flavour on the snare, then roll round the mouth together, then get licked again, fast.
When the song goes quiet a tiny white seed rolls about on the floor."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Lick the Rainbow (Miles Dyson Breakfest edit)", "artist": "Mord Fustang", "bpm": 130.0, "seconds": 364}
SWATCHES = {"aniseed": "#f0102c", "mint": "#4cf0a8", "custard": "#ffc928", "blueberry": "#1c58ff", "liquorice": "#5a10a0",
            "rose": "#ff4fa0", "gloss": "#ffffff"}
COATS = ("aniseed", "mint", "custard", "blueberry", "rose", "liquorice")


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    axis = np.abs(xyz).argmin(axis=1)
    edges, order = [], []  # each edge: its lights, how far along they are, and how far across the truss
    # the four front edges first, going round, then the four side rails, then the back
    for ax, one, two in ((0, 1, 1), (1, 1, 1), (0, -1, 1), (1, -1, 1), (2, 1, 1), (2, -1, 1), (2, -1, -1), (2, 1, -1),
                         (0, 1, -1), (1, 1, -1), (0, -1, -1), (1, -1, -1)):
        a, b = [j for j in range(3) if j != ax]
        idx = np.flatnonzero((axis == ax) & (xyz[:, a] * one > 0) & (xyz[:, b] * two > 0))
        edges.append((idx, xyz[idx, ax], xyz[idx, a] - 1.2 * one))
    for e, many in enumerate((4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1)):
        order += [(e, -1.0 + 2.0 * (k + 0.5) / many) for k in range(many)]
    n, rng = len(order), cube.rng
    return {"hero": Hero("bass", 50, 260), "score": Score(), "at": Place(cube), "x": x, "y": y, "front": z > 0.98,
            "r": np.hypot(x, y), "wave": 0.09 * np.sin(7 * x + 1.0) + 0.05 * np.sin(15 * x),
            "edges": edges, "on": np.array([e for e, _ in order]), "home": np.array([p for _, p in order]),
            "pos": np.array([p for _, p in order]), "vel": np.zeros(n), "size": rng.uniform(0.17, 0.30, n),
            "slant": rng.uniform(-1.2, 1.2, n), "coat": np.arange(n) % 6, "licks": [[9.0, 0, 0.0]], "count": 0,
            "suck": 0.0, "snare": 0.0, "kick": 0.0, "roll": 0.0, "wait": 9.0, "seed": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    h, ear, beats = st["hero"], s.ear, f.dt / s.span
    x, y, r, front = st["x"], st["y"], st["r"], st["front"]
    coats = [c[k] for k in COATS]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["licks"] = [[9.0, 0, 0.0]]
    win = s.storm > 0.5 or s.drops > 0 and s.drive > 0.85 and s.togo > 32
    second = s.drops > 0 and s.drops % 2 == 0
    scene = (s.scene + 2 * second) % 3 if win else -1
    st["kick"] = 1.0 if ear.beat and s.drive > 0.3 or ear.kick else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.35)
    st["suck"] += (h.level - st["suck"]) * min(1.0, beats / 0.12)
    st["wait"] += beats

    ball = scene in (-1, 2)
    if ball:
        # --- licking -------------------------------------------------------------------
        gap = 1 if win else 2
        if ear.beat and ear.beats % gap == 0 or st["wait"] > 4 and alive > 0.2:
            st["count"] += 1
            tilt = (0.42, -0.42, 0.0)[st["count"] % 3]
            st["licks"] = st["licks"][-4:] + [[0.0, st["count"] % 6, tilt]]
            st["wait"] = 0.0
        size = 1.86 - 0.22 * st["suck"] + 0.08 * st["kick"] * s.drive
        if s.togo < 32:
            size -= 0.40 * (1 - s.togo / 32)  # nearly sucked away
        size = max(size, 1.36)
        body = front & (r < size)
        tone = np.zeros((f.cube.n, 3), np.float32)
        wet = np.zeros(f.cube.n, np.float32)
        for lick in st["licks"]:
            lick[0] += beats / (2.2 if win else 3.4)
            line = -1.75 + 3.6 * lick[0]
            below = line - y + lick[2] * x + st["wave"]
            done = below > 0
            tone[done] = coats[lick[1]]
            wet = np.where(done, np.clip(1 - below / 0.17, 0, 1) > 0.3, wet)
        dusk = 0.35 + 0.65 * float(np.clip((s.togo - 1) / 10, 0, 1)) if s.togo < 90 else 1.0
        level = (0.34 + 0.24 * st["suck"] + 0.30 * st["kick"] * s.drive + 0.2 * win) * alive * dusk
        rgb[body] = tone[body] * level
        rgb[body & (wet > 0)] = c["gloss"] * (0.95 * alive * dusk)
        # the shine on a hard round thing, high on the left
        shine = body & (np.abs(np.hypot(x + 0.75, y - 1.0) - 0.45) < 0.10 + 0.08 * st["snare"]) & (y - x > 1.6)
        rgb[shine] = c["gloss"] * ((0.45 + 0.5 * st["snare"]) * alive * dusk)

    # --- the bite: shards of every coat ------------------------------------------------------
    if s.drop:
        st["vel"][:] = np.where(st["pos"] >= 0, 5.0, -5.0)
        st["pos"][:] = st["home"] * 0.25
    if win:
        pos, vel, rng = st["pos"], st["vel"], f.cube.rng
        if ear.kick or ear.beat:
            vel += rng.choice((-1.0, 1.0), len(pos)) * rng.uniform(1.6, 3.6, len(pos))
        if ear.snap:
            st["coat"] = (st["coat"] + 1) % 6
        if scene == 1:  # rolled round the mouth, a lurch on every beat
            st["roll"] += beats * (0.10 + 0.75 * st["kick"]) * (-1 if second else 1)
            shown = st["home"] * 1.3
        else:
            vel *= np.exp(-beats / 0.45)
            pos += vel * beats
            for wall in (-1.0, 1.0):
                hit = pos * wall > 1.22
                vel[hit] *= -0.8
                pos[hit] = 2.44 * wall - pos[hit]
            np.clip(pos, -1.3, 1.3, out=pos)
            shown = pos
        glint = 0.05 + 0.07 * st["snare"]
        bright = (0.50 + 0.35 * st["kick"] + 0.2 * st["suck"]) * alive
        for i, e in enumerate(st["on"]):
            if ball and e < 4:
                continue  # the front is being licked
            idx, along, across = st["edges"][e]
            half = st["size"][i] * (0.85 + 0.45 * st["suck"])
            at = shown[i]
            if scene == 1:
                way = 1 if e in (0, 3) else -1
                at = (at + way * st["roll"] + 1.3) % 2.6 - 1.3
            off = np.abs(along - at + st["slant"][i] * across)
            if scene == 1:
                off = np.minimum(off, 2.6 - off)
            on = off < half
            hit = idx[on]
            rgb[hit] = coats[st["coat"][i]] * bright
            rgb[idx[on & (off > half - glint)]] = c["gloss"] * (0.85 * alive)
        if s.since < 1:  # the crack, from the middle of each front edge to the corners
            crack = front & (np.abs(np.minimum(np.abs(x), np.abs(y)) - 1.35 * s.since**0.7) < 0.16)
            rgb[crack] = c["gloss"]
    rgb *= s.light

    # What's left in the end: the seed
    quiet = float(np.clip((0.35 - s.drive) / 0.2, 0, 1)) * (s.calm > 4) * (s.drops > 0)
    if quiet > 0:
        st["seed"] += beats / 16
        spot = 0.9 * np.sin(TAU * st["seed"])
        near = np.abs(x - spot)
        floor = front & (y < -0.98)
        rgb[floor & (near < 0.3)] = 0
        rgb[floor & (near < 0.12)] = c["gloss"] * (quiet * alive * s.hero_light)
