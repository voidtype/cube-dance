"""The hitchhiker's shadow. It's raining, slate-violet, and every few bars a car goes by: its weak cream beams light
the far side of the cube and throw one long black figure across it, arm out. The shadow is really worked out from the
lamps, so it stretches as they come, slides round the wrong way and shrinks as the red tail-lamps go, and each car
starts a post further on and closer in. Each note of the electric piano is a raindrop landing on a post, high notes
high. The chorus is the car that stops: the beams glare and die, dashboard green comes up from the floor with a needle
on it, and the shadow is sitting inside, not moving, while a curtain of rain walks round. The next car that stops has
two shadows in it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Riders on the Storm", "artist": "The Doors", "bpm": 104.12, "seconds": 432}
SWATCHES = {"beam": "#ffe2a0", "rain": "#6a62d8", "slate": "#2a2458", "tail": "#ff0c08", "dash": "#12ff7c", "drop": "#cfd4ff"}
PASS = 16  # beats from one car to the next


def setup(cube):
    g = Place(cube)
    diagonal = np.zeros(cube.n, bool)
    diagonal[np.flatnonzero(cube.diagonals)] = True
    runs, rng = len(cube.runs), cube.rng
    post = np.flatnonzero(g.post)
    around = np.arctan2(g.z, g.x)
    return {"hero": Hero("lead", 350, 1500), "score": Score(fade=False), "xyz": np.asarray(cube.xyz, np.float32),
            "plain": (~diagonal).astype(np.float32), "floor": np.flatnonzero((g.up < 0.16) & ~diagonal),
            "up": g.up.astype(np.float32), "post": post, "pup": g.up[post].astype(np.float32), "quarter": g.quarter[post],
            "run": g.run[post], "lane": rng.random(runs).astype(np.float32), "pace": (0.42 + 0.3 * rng.random(runs)).astype(np.float32),
            "way": np.array([around[cube.runs[i]].mean() for i in range(runs)], np.float32), "around": around.astype(np.float32),
            "road": 0.0, "car": 0, "fall": 0.0, "drops": [], "count": 0, "inside": 0.0, "stops": 0, "needle": 0.0, "from": 0.8,
            "calm": 1.0}


def cast(xyz, angle, away, height):
    """Where the ray from a lamp to each light crosses the upright sheet the figure stands in."""
    towards = np.array([-np.cos(angle), 0, -np.sin(angle)], np.float32)
    side = np.array([towards[2], 0, -towards[0]], np.float32)
    deep = xyz @ towards + np.float32(away)
    t = np.float32(away) / np.maximum(deep, 0.2)
    across = xyz @ side
    return across * t, height + (xyz[:, 1] - np.float32(height)) * t, deep > away * 0.97, across


def standing(u, v):
    """Long coat, hat, one arm out with the thumb up."""
    coat = (np.abs(u) < 0.27 - 0.07 * np.clip(v, -1, 1)) & (v < 0.52)
    head = (u * u + np.square(v - 0.68) < 0.034) | (np.abs(u) < 0.32) & (np.abs(v - 0.80) < 0.045)
    arm = (u > 0) & (u < 1.02) & (np.abs(v - 0.28 - 0.10 * u) < 0.085)
    thumb = (np.abs(u - 0.97) < 0.05) & (v > 0.3) & (v < 0.62)
    return coat | head | arm | thumb


def sitting(u, v):
    """Shoulders, a head and the hat still on."""
    return (np.abs(u) < 0.27) & (v < -0.22) | (u * u + np.square(v + 0.06) < 0.030) | (np.abs(u) < 0.29) & (np.abs(v - 0.05) < 0.045)


def render(f, rgb):
    st, c = f.state, f.colour
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(drops=[], inside=0.0, road=0.0)
    if s.drop:
        st["stops"] += 1
        st["inside"], st["from"] = 1.0, (3 * np.pi / 4 if st["stops"] % 2 else -np.pi / 4)
    elif st["inside"] and s.since > 16 and s.storm < 0.62:
        st.update(inside=0.0, road=0.70 * PASS)  # it pulls away, tail-lamps first
        st["car"] += 1
    st["calm"] += (s.drive - st["calm"]) * (1 - np.exp(-beats / 3))
    st["fall"] += beats
    parked = bool(st["inside"])
    light = np.zeros(f.cube.n, np.float32)
    post, pup = st["post"], st["pup"]

    # --- rain down the posts, in the car a curtain of it that walks round outside
    lane = st["lane"]
    fall = (pup + np.float32(st["fall"]) * st["pace"][st["run"]] + lane[st["run"]]) % 1.0
    wet = np.clip(1 - fall / 0.10, 0, 1) * (0.16 + 0.30 * s.ear.air)
    if parked:
        off = np.abs((st["way"] - st["fall"] * np.pi / 8 + np.pi) % (2 * np.pi) - np.pi)
        wet = wet * np.where(off < 0.6, 2.4, 0.15).astype(np.float32)[st["run"]]
    rgb[post] += c["rain"] * wet[:, None].astype(np.float32) + c["slate"] * 0.10

    if not parked:
        # --- a car goes by
        st["road"] += beats
        if st["road"] >= PASS:
            st["road"] -= PASS
            st["car"] += 1
        p = st["road"] / PASS
        n, swing = st["car"], 2 * p - 1
        angle = np.pi / 4 + np.pi / 2 * n + 1.35 * swing
        away = 2.35 - 0.12 * (n % 4) + 5.0 * abs(swing) ** 1.6
        power = np.clip(1.25 - 1.5 * abs(swing), 0, 1) * (0.45 + 0.55 * st["calm"])
        u, v, beyond, across = cast(xyz, angle, away, -0.55)
        if power > 0.01:
            beam = np.clip((1.30 - np.abs(u)) * 6, 0, 1) * beyond
            light = beam * (0.35 + 0.65 * np.clip(1.4 - np.abs(u), 0, 1)) * ~standing(u, v)
            rgb += c["beam"] * (light * st["plain"] * np.float32(0.80 * power))[:, None]
        # Two lamps low on the near side: cream while it comes, red once it's gone past
        floor = st["floor"]
        lamps = np.clip(1.5 - np.abs(np.abs(across[floor]) - 0.42) / 0.07, 0, 1) * ~beyond[floor]
        coming, going = np.clip(4 * p, 0, 1) * np.clip(5 * (0.5 - p), 0, 1), np.clip(8 * (p - 0.60), 0, 1) * np.clip(3.2 * (1 - p), 0, 1)
        rgb[floor] += (c["beam"] * np.float32(0.7 * coming) + c["tail"] * np.float32(1.0 * going)) * lamps[:, None].astype(np.float32)
    else:
        # --- the car that stopped
        t = s.since
        glare = np.clip(1.3 - t / 2.2, 0, 1)
        angle = st["from"]
        if glare > 0:
            u, v, beyond, _ = cast(xyz, angle, 2.1, -0.55)
            hot = np.clip((1.5 - np.abs(u)) * 6, 0, 1) * beyond * ~standing(u, v)
            rgb += c["beam"] * (hot * st["plain"] * np.float32(glare))[:, None]
        rise = 1 - np.exp(-t / 1.5)
        u, v, beyond, _ = cast(xyz, angle, 1.75, -1.0)
        if st["stops"] % 2:
            seat = sitting(u, v)
        else:  # somebody else was in there already
            seat = sitting(u - 0.42, v) | sitting(u + 0.42, v)
        up = st["up"]
        glow = np.clip(1.02 - up / np.float32(0.05 + 0.60 * rise), 0, 1)
        glow = np.where(up < 0.16, 0.42, 0.85 * glow) * ~(seat & beyond)
        rgb += c["dash"] * (glow * st["plain"] * np.float32(rise * (0.62 + 0.25 * s.ear.thump)))[:, None]
        # The needle swings along the floor on the shadow's side of the car
        st["needle"] += (h.level - st["needle"]) * (1 - np.exp(-beats / 0.5))
        floor = st["floor"]
        spot = angle - 0.9 + 1.8 * st["needle"]
        gap = np.abs((st["around"][floor] - np.float32(spot) + np.pi) % (2 * np.pi) - np.pi)
        rgb[floor] += c["drop"] * (np.clip(1.5 - gap / 0.045, 0, 1) * np.float32(rise))[:, None]

    # --- the hero: each note of the piano is a drop that lands and runs down
    if h.note:
        st["count"] += 1
        st["drops"] = st["drops"][-5:] + [[0.0, st["count"] * 3 % 4, 0.22 + 0.66 * float(np.clip(h.pitch, 0, 1))]]
    rgb *= 1 - 0.25 * h.shine
    mark = np.zeros(len(pup), np.float32)
    for one in st["drops"]:
        one[0] += beats
        mine = st["quarter"] == one[1]
        at = one[2] - 0.055 * one[0]
        above = pup - np.float32(at)
        tail = 0.03 + 0.07 * min(1.0, 2 * one[0])
        bead = np.clip((above + 0.018) * 90, 0, 1) * np.clip(1 - above / np.float32(tail), 0, 1)
        ring = np.clip(1.5 - np.abs(np.abs(pup - one[2]) - 0.26 * one[0]) / 0.014, 0, 1) * max(0.0, 1 - 1.6 * one[0])
        mark = np.maximum(mark, mine * np.maximum(bead, 0.8 * ring) * np.float32(np.exp(-one[0] / 1.6)))
    st["drops"] = [one for one in st["drops"] if one[0] < 5]
    rgb[post] = rgb[post] * (1 - mark)[:, None] + c["drop"] * (1.15 * mark)[:, None]
