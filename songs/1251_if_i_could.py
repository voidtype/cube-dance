"""A launch window. A terracotta world rolls round the top square and a sea-green one round the bottom, twice
as fast, each with a small moon on the far side. A little gold dot waits at the foot of a front post and
glows with the singer, who is the hero. Only when the worlds stand in line at the front does a gold path open
between them, up one post: the dot runs for it, and every time the path shuts in its face and it slides back.
Kicks send a wave out of the lower world, snares out of the upper one.
The drop holds the worlds in line for once. The dot goes, all the way up and over, and the path closes in solid
gold behind it. On the second they go up both posts together, and on the third the worlds are let go again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "If I Could", "artist": "Camo & Krooked/Joe Killington", "bpm": 175, "seconds": 231}
SWATCHES = {"clay": "#ff4a1c", "sea": "#00c896", "gold": "#ff9800", "dot": "#fff3cf", "deep": "#3a1470"}
TOP, LOW = 1.22, -1.22


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    ax = np.abs(x)
    front = z > 1.0
    # From the middle of the floor, out, up a front post and back in along the top: 0 to 2
    climb = np.where(y < -1.05, 0.5 * ax / 1.3, np.where(y > 1.05, 2 - 0.5 * ax / 1.3, 0.5 + (y + 1.3) / 2.6))
    lap = np.where(z > 1.05, x / 1.3 * 0.125, np.where(z < -1.05, np.sign(x) * (0.5 - ax / 1.3 * 0.125),
                   np.sign(x) * (0.125 + (1.3 - z) / 2.6 * 0.25)))
    return {"hero": Hero("voice"), "score": Score(), "p": p, "sq": np.square(p).sum(axis=1), "y": y, "front": front, "left": x < 0,
            "climb": climb.astype(np.float32), "lap": lap.astype(np.float32), "top": y > 1.05, "low": y < -1.05,
            "w": np.where(front, 1.0, 0.34 + 0.12 * (z + 1.3)).astype(np.float32),
            "go": 0.45, "waves": [9.0, 9.0], "hit": [0.0, 0.0], "size": [0.6, 0.6], "launch": 999.0, "launches": 0,
            "dot": 0.5, "side": 0, "shut": 0.0, "wake": np.zeros((2, 81), np.float32), "line": 0.0, "was": 0.0}


def _linger(turn):
    """Where a world is after so many laps, from the middle of the front. It takes its time there."""
    turn = (turn + 0.5) % 1.0 - 0.5
    return turn - 0.65 * np.sin(2 * np.pi * turn) / (2 * np.pi)


def _spot(lap, y):
    """That place in metres."""
    a = abs(lap) * 8  # 0 front middle, 1 front corner, 3 back corner, 4 back middle
    s = 1.0 if lap >= 0 else -1.0
    if a < 1:
        return np.array((s * a * 1.22, y, 1.22), np.float32)
    if a < 3:
        return np.array((s * 1.22, y, (2 - a) * 1.22), np.float32)
    return np.array((s * (4 - a) * 1.22, y, -1.22), np.float32)


def _up(climb, left):
    """Where the dot is on its way up."""
    s = -1.0 if left else 1.0
    if climb < 0.5:
        return np.array((s * climb * 2 * 1.22, LOW, 1.22), np.float32)
    if climb < 1.5:
        return np.array((s * 1.22, LOW + (climb - 0.5) * 2.44, 1.22), np.float32)
    return np.array((s * (2 - climb) * 2 * 1.22, TOP, 1.22), np.float32)


def _far(st, spot):
    """Metres from every light to a spot."""
    return np.sqrt(np.maximum(st["sq"] - st["p"] @ (2 * spot) + float(spot @ spot), 0))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    level, drive = float(h.level), float(s.drive)  # plain floats keep the arrays small and quick
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(launch=999.0, waves=[9.0, 9.0], dot=0.5, shut=0.0)
        st["wake"][:] = 0
    alive = 0.12 + 0.88 * min(1.0, 3 * float(f.energy))
    w = st["w"] * np.float32(alive)
    st["launch"] = min(999.0, st["launch"] + beats)
    if s.drop:
        st["launch"] = 0.0
        st["launches"] += 1
    flying = st["launch"] < 64
    kind = (st["launches"] - 1) % 3
    held = flying and not (kind == 2 and st["launch"] > 16)
    hold = float(np.clip(s.togo / 14, 0, 1))
    for i, hit in enumerate((ear.kick, ear.snap)):
        st["waves"][i] += beats
        st["hit"][i] *= float(np.exp(-beats / 0.4))
        if hit and drive > 0.3 and st["waves"][i] > 0.7:
            st["waves"][i], st["hit"][i] = 0.0, 1.0

    # --- the two worlds ---------------------------------------------------------------------
    if held:
        near = round(st["go"])
        st["go"] += (near - st["go"]) * (1 - np.exp(-beats / 0.12))
    else:
        st["go"] = (st["go"] + beats / 16 * (0.6 + 0.4 * drive)) % 64
    go = float(st["go"])
    worlds = np.zeros_like(st["y"])
    for i, (tone, laps, y, ring) in enumerate((("sea", 2 * go, LOW, "low"), ("clay", go, TOP, "top"))):
        here = _linger(laps)
        want = (0.62 + 0.20 * flying) * (0.45 + 0.55 * hold)
        st["size"][i] += (want - st["size"][i]) * (1 - float(np.exp(-beats / 0.3)))
        r = float(st["size"][i] + 0.20 * st["hit"][i])
        far = _far(st, _spot(here, y))
        # cloud bands turn on the world, so it can be seen to roll
        bands = 0.55 + 0.45 * (((st["lap"] - here) * 14 + go * 6) % 1.0 > 0.35)
        disc = np.clip((r - far) / 0.03, 0, 1) * bands
        moon = np.clip((0.34 + 0.12 * st["hit"][i] - _far(st, _spot(_linger(laps + 0.5), y))) / 0.03, 0, 1)
        # the tail each one drags round its square
        behind = (here - st["lap"]) % 1.0
        tail = st[ring] * np.clip(1 - behind / 0.24, 0, 1) ** 2 * (not held) * 0.55 * hold
        reach = st["waves"][i] * 1.7 + r
        shell = np.clip(1.5 - 1.5 * np.abs(far - reach) / 0.17, 0, 1) * float(np.exp(-st["waves"][i] / 1.1)) * drive * hold
        body = np.maximum(np.maximum(disc * (0.75 + 0.25 * st["hit"][i]), 0.7 * moon), np.maximum(tail, shell))
        worlds = np.maximum(worlds, np.clip((r + 0.06 - far) / 0.03, 0, 1))
        rgb += c[tone] * (body * w * (0.4 + 0.6 * hold))[:, None]

    # --- the path and the dot ---------------------------------------------------------------------
    climb, left = st["climb"], st["left"]
    wake = st["wake"]
    wake *= np.exp(-beats / (5.0 if flying else 0.6))
    st["shut"] *= np.exp(-beats / 0.6)
    dots = []
    if flying:
        # one goes every two bars at first, then every bar
        every = 8 if st["launch"] < 32 else 4
        at = 2.0 * min(1.0, (st["launch"] % every) / 3.2)
        side = int(st["launch"] // every) % 2
        dots = [(at, side)] if kind == 0 and st["launch"] < 32 else [(at, 0), (at, 1)]
        cells = np.arange(81) / 40
        for d, k in dots:
            wake[k] = np.where((cells <= d) & (cells > d - 0.3), 1.0, wake[k])
        dots = dots if at < 2 else []
        st["dot"] = 0.5
        chevron = ((climb * 5 - st["launch"] * 0.8) % 1.0) < 0.62  # the gold keeps climbing
        path = np.where(left, wake[1][(climb * 40).astype(int)], wake[0][(climb * 40).astype(int)]) * (0.35 + 0.65 * chevron)
        path = np.maximum(path, 0.30 + 0.4 * float(np.exp(-st["launch"] / 3)) + 0.4 * st["hit"][0] * chevron) * st["front"]  # open, and waiting
    else:
        t = ((go + 0.5) % 1.0 - 0.5) * 16  # beats from being in line
        if st["was"] > 4 and t < 0:
            st["side"] = 1 - st["side"]
        st["was"] = t
        mine = st["front"] & (left == bool(st["side"]))
        path = 0.0
        if -4 < t < 1.6:
            opened = min(1.0, (t + 4) / 3)
            seam = np.abs(climb - 1.0) >= 1.0 - opened  # it grows from both worlds
            lid = 2.0 if t < 0 else 2.0 - 0.75 * t / 1.6
            path = mine * seam * (climb < lid) * 0.75
        goal = 0.5
        if -1 < t < 1.6:
            goal = 0.5 + 0.75 * (t + 1) / 2.6
            st["dot"] = goal
        else:
            if 1.6 <= t < 1.9 and st["dot"] > 1.0 and st["shut"] < 0.3:
                st["shut"] = 1.0  # in its face
            st["dot"] += (0.5 - st["dot"]) * (1 - np.exp(-beats / 0.9))
        lid = mine * np.clip(1.5 - np.abs(climb - 1.32) / 0.07, 0, 1) * st["shut"]
        rgb += c["clay"] * (lid * alive)[:, None]
        dots = [(st["dot"], st["side"])]
        # both posts carry the runway lights, brighter as the singer holds a note
        runway = (np.abs((climb * 8 - 0.25 * ear.beats) % 1.0 - 0.5) < 0.13) & st["front"] & ~st["top"] & ~st["low"]
        path = np.maximum(path, runway * (0.22 + 0.5 * level) * (0.3 + 0.7 * hold))
    path = (np.broadcast_to(path, climb.shape) * (1 - worlds)).astype(np.float32)  # it runs from world to world, never over them
    rgb *= (1 - 0.85 * np.clip(path, 0, 1))[:, None]
    rgb += c["gold"] * (path * alive)[:, None]
    rgb *= s.light
    for d, k in dots:
        far = _far(st, _up(d, k))
        glow = np.clip(1 - far / (0.22 + 0.55 * level), 0, 1)
        core = np.clip(1.5 - far / (0.26 if flying else 0.15), 0, 1)
        lit = (0.9 * glow * alive * s.hero_light)
        rgb *= (1 - core * s.hero_light)[:, None]
        rgb += c["gold"] * lit[:, None] + c["dot"] * (core * alive * s.hero_light)[:, None]
    np.minimum(rgb, 1, out=rgb)
