"""A launch window. A terracotta world rolls round the top square and a sea-green one round the bottom, twice
as fast, each with a small moon on the far side. A little gold dot waits at the foot of a front post and
glows with the singer, who is the hero. Only when the worlds stand in line at the front does a gold path open
between them, up one post: the dot runs for it, and every time the path shuts in its face and it slides back.
Kicks send a wave out of the lower world, snares out of the upper one.
The drop holds the worlds in line for once. The dot goes, big and white, and wide gold blocks follow it up the
posts and over, a step on every beat with black between. On the second drop the worlds have changed places, green
on top, and the gold pours down. On the third they leave their squares: both travel the front posts, pass
through each other half way, and there is only gold where they touch.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "If I Could", "artist": "Camo & Krooked/Joe Killington", "bpm": 175, "seconds": 231}
SWATCHES = {"clay": "#ff4a1c", "sea": "#00c896", "gold": "#ff9800", "dot": "#fffaf0", "deep": "#3a1470"}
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
            "go": 0.45, "waves": [9.0, 9.0], "hit": [0.0, 0.0], "size": [0.6, 0.6], "dot": 0.5, "side": 0, "shut": 0.0, "was": 0.0,
            "song": None, "starts": ()}


def _marked(f, s, st):
    """Beats to the next chorus and since the last, which one that was, and whether it's still going."""
    song = f.track if f.track and f.track.phrase else None
    if song:
        parts = song.phrases
        if st["song"] != (song.id, len(parts)):
            st["song"] = (song.id, len(parts))
            st["starts"] = [b.time for a, b in zip(parts, parts[1:]) if b.kind == "chorus" != a.kind]
        starts, here = st["starts"], song.elapsed
        if starts:
            n = sum(t <= here for t in starts)
            return ((starts[n] - here) / s.span if n < len(starts) else 99.0,
                    (here - starts[n - 1]) / s.span if n else 999.0, n, song.phrase.kind == "chorus")
    return s.togo, s.since, s.drops, s.storm > 0.5


def _snap(beat):
    """Counts beats, but jumps to each new one instead of gliding there."""
    q = min(1.0, (beat % 1.0) / 0.35)
    return np.floor(beat) + q * q * (3 - 2 * q)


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
        st.update(waves=[9.0, 9.0], dot=0.5, shut=0.0)
    alive = 0.12 + 0.88 * min(1.0, 3 * float(f.energy))
    w = st["w"] * np.float32(alive)
    togo, since, nth, chorus = _marked(f, s, st)
    flying = nth > 0 and (chorus or since < 64) and togo > 8 and (drive > 0.2 or since < 8)
    kind = (max(nth, 1) - 1) % 3
    launch = min(since, 999.0)
    roam = flying and kind == 2                        # the third drop: they leave their squares
    swap = flying and kind == 1                        # the second: they've changed places
    hold = float(np.clip((togo - 1) / 14, 0, 1)) if not flying else 1.0
    for i, hit in enumerate((ear.kick, ear.snap)):
        st["waves"][i] += beats
        st["hit"][i] *= float(np.exp(-beats / 0.4))
        if hit and drive > 0.3 and st["waves"][i] > 0.7:
            st["waves"][i], st["hit"][i] = 0.0, 1.0

    # --- the two worlds ---------------------------------------------------------------------
    if flying:
        near = round(st["go"])
        st["go"] += (near - st["go"]) * (1 - np.exp(-beats / 0.12))
    else:
        st["go"] = (st["go"] + beats / 16 * (0.6 + 0.4 * drive)) % 64
    go = float(st["go"])
    worlds = np.zeros_like(st["y"])
    for i, (tone, laps, y, ring) in enumerate((("sea", 2 * go, TOP if swap else LOW, "top" if swap else "low"),
                                               ("clay", go, LOW if swap else TOP, "low" if swap else "top"))):
        if roam:
            break
        here = _linger(laps)
        want = (0.62 + 0.28 * flying) * (0.45 + 0.55 * hold)
        st["size"][i] += (want - st["size"][i]) * (1 - float(np.exp(-beats / 0.3)))
        r = float(st["size"][i] + 0.20 * st["hit"][i])
        far = _far(st, _spot(here, y))
        # cloud bands turn on the world, so it can be seen to roll
        bands = 0.55 + 0.45 * (((st["lap"] - here) * 14 + go * 6) % 1.0 > 0.35)
        disc = np.clip((r - far) / 0.03, 0, 1) * (1.0 if flying else bands)
        moon = np.clip((0.34 + 0.12 * st["hit"][i] - _far(st, _spot(_linger(laps + 0.5), y))) / 0.03, 0, 1)
        # the tail each one drags round its square
        behind = (here - st["lap"]) % 1.0
        tail = st[ring] * np.clip(1 - behind / 0.24, 0, 1) ** 2 * (not flying) * 0.55 * hold
        reach = st["waves"][i] * 1.7 + r
        shell = np.clip(1.5 - 1.5 * np.abs(far - reach) / 0.17, 0, 1) * float(np.exp(-st["waves"][i] / 1.1)) * drive * hold
        body = np.maximum(np.maximum(disc * (0.75 + 0.25 * st["hit"][i]), 0.7 * moon), np.maximum(tail, shell))
        worlds = np.maximum(worlds, np.clip((r + 0.06 - far) / 0.03, 0, 1))
        rgb += c[tone] * (body * w * (0.4 + 0.6 * hold))[:, None]

    # --- the path and the dot ---------------------------------------------------------------------
    climb, left = st["climb"], st["left"]
    st["shut"] *= np.exp(-beats / 0.6)
    dots = []
    if flying:
        # Every step lands on the beat. A block is a metre of solid gold, and so is the gap behind it.
        st["dot"] = 0.5
        front, act = st["front"], int(launch // 32) % 2
        if roam:
            # From rail to rail along both posts in four beats, meeting half way
            q = (launch / 4 + 0.32) % 2.0
            q = q if q < 1 else 2 - q
            q = q * q * (3 - 2 * q)
            where = {"sea": 2 * q, "clay": 2 - 2 * q}
            half = 0.40 + 0.05 * st["hit"][0]
            on = {k: front & (np.abs(climb - v) < half) for k, v in where.items()}
            for k in ("sea", "clay"):
                rgb[on[k]] = c[k] * 0.95 * alive
                # each leaves its square glowing round the back
                rgb += c[k] * ((~front & st["low" if k == "sea" else "top"]) * (0.30 + 0.30 * st["hit"][k == "clay"]) * alive)[:, None]
            path = on["sea"] & on["clay"]
            worlds = np.zeros_like(worlds)
            dots = [(1.0, 0), (1.0, 1)] if abs(where["sea"] - 1) < half else [(v, k) for v in where.values() for k in (0, 1)]
        else:
            beat = _snap(launch)
            way = climb if kind == 0 else 2 - climb                # up and over, or pouring down
            wide, gap = (0.36, 0.72) if kind == 0 else (0.62, 0.93)
            lane = np.where(left & bool(act == 0) & (kind == 0), 0.5 * gap, 0.0)   # posts take turns, then go as one
            moved = (0.36 if kind == 0 else 0.31) * beat
            path = front & (((moved - way + lane) % gap) < wide)
            if launch < 1 and kind == 0:                          # the launch itself: the gold shuts behind the dot
                path = front & (way < 2.2 * launch)
            path = path * (0.78 + 0.22 * st["hit"][0])
            for k in (0, 1):
                d = ((launch / 4 + 0.5 * k * (act == 0)) % 1.0) * 2.2
                if d < 2:
                    dots.append((d if kind == 0 else 2 - d, k))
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
    lit = 1.0 if flying and launch < 4 else s.light
    if togo < 1:
        lit = 0.0
    rgb *= lit
    for d, k in dots:
        far = _far(st, _up(d, k))
        shown = float(max(s.hero_light, flying))
        core = np.clip(((0.32 if roam else 0.42) - far) / 0.05, 0, 1) if flying else np.clip(1.5 - far / 0.18, 0, 1)
        rgb *= (1 - core * shown)[:, None]
        if not flying:
            rgb += c["gold"] * (np.clip(1 - far / (0.22 + 0.55 * level), 0, 1) * (0.9 * alive * shown))[:, None]
        rgb += c["dot"] * (core * alive * shown)[:, None]
    np.minimum(rgb, 1, out=rgb)
