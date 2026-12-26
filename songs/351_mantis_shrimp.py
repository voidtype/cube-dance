"""A mantis shrimp at the glass. Two folded orange clubs, one on the front beam and one on the
right post, take turns to punch the same top corner on every stab: the club is there at once and
folds back slowly. Each blow leaves a white-hot bubble that swells, caves in and flashes a second
time, and a turquoise crack creeps a little further from that corner round the pane. When the
music rests its two swivelling eyes look out from the top beam. At the drop the pane gives way:
splinters fall down the posts and the blows land on every front corner at once, then in crossed
pairs, then in a barrage round the frame. The second drop cracks in magenta.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Incessant - IMANU Remix", "artist": "Noisia/IMANU", "bpm": 172, "seconds": 217}
SWATCHES = {"club": "#ff4a06", "bubble": "#fff6ff", "crack": "#00f0c8", "deep": "#0634c8",
            "hurt": "#ff20c0", "eye": "#a8ff20"}
SPOTS = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * 1.3   # the front corners, clockwise from top right


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    at = Place(cube)
    f, b = np.flatnonzero(p[:, 2] > 0.8), np.flatnonzero(p[:, 2] <= 0.8)
    x, y, z = p[f].T
    dx, dy = np.abs(x[:, None] - SPOTS[:, 0]), np.abs(y[:, None] - SPOTS[:, 1])
    # Splinters: every strip is broken into short pieces, some of them missing
    along = p[np.arange(cube.n), np.abs(p).argmin(axis=1)]
    piece = (at.run * 7919 + np.floor((along + 1.4) / 0.14).astype(int) * 104729) % 1009
    grain = cube.rng.random(1009)[piece].astype(np.float32)
    corner = cube.corner_xyz[1::2]
    far = np.abs(p[b][:, None] - corner[None]).sum(axis=2).min(axis=1)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "f": f, "b": b, "x": x, "y": y,
            "path": (dx + dy).astype(np.float32), "ball": np.sqrt(dx**2 + dy**2 + (z[:, None] - 1.3)**2).astype(np.float32),
            "beam": np.abs(y) > 1.0, "post": np.abs(x) > 1.0, "side": np.stack([dx < 0.35, dy < 0.35], 1),
            "grain": grain[f], "far": far.astype(np.float32), "far_grain": grain[b], "lane": at.lane[f],
            "age": np.full(4, 99.0), "arm": np.zeros(4, int), "hurt": np.full(4, 0.2), "turn": 0, "round": 0,
            "rest": 9.0, "clock": 0.0, "look": np.array([-0.5, 0.5]), "look_to": np.array([-0.5, 0.5])}


def block(d, half, soft=0.03):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    m, c = f.state, f.colour
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = max(0.25, min(1.0, 3 * f.energy))
    age, hurt = m["age"], m["hurt"]
    m["clock"] += step
    m["rest"] += step
    clock = m["clock"]
    age += step
    if f.discontinuity:
        age[:] = 99
        hurt[:] = 0.6
    storm = s.storm > 0.45 and s.drops > 0
    calm = 1 - s.drive
    act = s.scene % 4
    # --- who gets hit
    hit = ()
    if s.drop:
        hit = (0, 1, 2, 3)
        hurt[:] = 0.5
    elif (h.note or ear.snap) and m["rest"] > (0.95 if storm and act in (0, 3) else 0.45):
        if not storm:
            hit = (0,)
        elif act == 0 or act == 3:
            hit = (0, 1, 2, 3)
        elif act == 1:
            hit = (0, 2) if m["round"] % 2 else (1, 3)
        else:
            hit = (m["round"] % 4,)
    if hit:
        m["rest"] = 0.0
        m["round"] += 1
        for k in hit:
            age[k], m["arm"][k] = 0.0, m["round"] % 2
            hurt[k] += ((2.4 if storm else 5.0) - hurt[k]) * (0.06 if storm else 0.025)
    hurt *= np.exp(-step * (0.012 if storm else 0.004))
    if not storm:
        hurt[1:] *= np.exp(-step / 2)  # the other corners heal

    x, y, path = m["x"], m["y"], m["path"]
    out = np.zeros((len(x), 3), np.float32)
    colour = c["hurt"] if s.drops >= 2 and storm else c["crack"]
    # --- light through water, a few glints wandering over the pane
    glint = np.sin(5.1 * x + 0.45 * clock) * np.sin(4.3 * y - 0.37 * clock + 2 * m["lane"]) > 0.72
    out += (glint * 0.42 * alive)[:, None] * c["deep"]
    # --- the cracks: broken lines that glow again as each blow runs down them
    for k in range(4):
        if hurt[k] < 0.25 and age[k] > 6:
            continue
        d = path[:, k]
        line = (m["grain"] > 0.30 + 0.10 * d) * (d < hurt[k])
        run = np.clip(1.5 - np.abs(d - 5.5 * age[k]) / 0.22, 0, 1)
        glow = 0.24 + 0.5 * np.exp(-age[k] / 0.6) + 0.6 * run
        out = np.maximum(out, (line * np.minimum(glow, 1) * alive)[:, None] * colour)
    if storm and act == 3:  # shock waves off every corner, meeting halfway
        wave = block(np.min(path, axis=1) - 1.35 * min(1.0, age[0] / 0.9), 0.10) * np.clip(1.3 - age[0], 0, 1)
        out = np.maximum(out, wave[:, None] * colour)
    # --- the pane coming down
    if s.since < 12:
        fall = 0.10 * s.since**2 * (0.6 + 0.8 * m["lane"]) + 0.5 * s.since
        chip = ((y + fall + m["lane"]) % 0.62 < 0.17) * m["post"] + (m["grain"] > 0.72) * ~m["post"] * (s.since < 2)
        out = np.maximum(out, (np.clip(chip, 0, 1) * np.exp(-s.since / 4) * 0.9)[:, None] * (0.5 * c["crack"] + 0.5 * c["bubble"]))
    # --- its eyes, up on stalks, each looking its own way
    if calm > 0.5 and s.since > 8:
        if ear.beat and m["round"] % 2 == 0 or int(clock / 4) != int((clock - step) / 4):
            m["look_to"] = np.array([-0.5, 0.5]) + 0.22 * np.sin(np.array([1.9, 2.7]) * np.floor(clock))
        m["look"] += (m["look_to"] - m["look"]) * (1 - np.exp(-step / 0.5))
        show = min(1.0, (calm - 0.5) * 3) * alive
        for home, pupil in zip((-0.5, 0.5), m["look"]):
            eye = block(x - home, 0.34) * (1 - block(x - pupil, 0.075)) * (y > 1.0)
            out = np.maximum(out, (eye * 0.75 * show)[:, None] * c["eye"])
    # --- the clubs: there at once, folding back slowly
    out *= s.light
    home = 1.0 if storm else 1.75
    for k in range(4) if storm else (0,):
        a = age[k]
        d = path[:, k]
        for arm in (0, 1):  # 0 comes along the beam, 1 along the post
            on = m["side"][:, 1, k] if arm == 0 else m["side"][:, 0, k]
            q = home * (1 - np.exp(-max(0.0, a - 0.12) / 0.35)) if m["arm"][k] == arm else home
            club = block(d - q - 0.16, 0.17)
            limb = (d > q + 0.3) * (d < home + 0.35) * 0.30
            swing = (d < home) * np.exp(-a / 0.10) if m["arm"][k] == arm else 0.0
            power = (0.45 + 0.55 * np.exp(-a / 0.5)) if m["arm"][k] == arm else 0.45
            blow = on * np.clip(club * power + limb * power + swing * 0.8, 0, 1) * alive * s.hero_light
            out *= (1 - on * club)[:, None]
            out = np.maximum(out, blow[:, None] * c["club"])
    # --- the bubble: swells, caves in, and flashes again as it goes
    for k in np.flatnonzero(age < 0.8):
        a = age[k]
        size = 0.52 * np.sin(np.pi * min(1.0, (a + 0.12) / 0.62)) if a < 0.5 else 0.20
        heat = 1.0 if a < 0.5 else np.clip((0.8 - a) / 0.2, 0, 1)
        pop = block(m["ball"][:, k], size, 0.04) * heat * (0.55 + 0.45 * alive) * s.hero_light
        out = out * (1 - pop)[:, None] + pop[:, None] * c["bubble"]
    rgb[m["f"]] = out
    # Behind the pane only the cracks carry on, faintly
    deep = float(np.max(hurt)) - 0.6 if storm else hurt[0] - 2.6
    rgb[m["b"]] = ((m["far"] < deep) * (m["far_grain"] > 0.6) * 0.2 * s.light * alive)[:, None] * colour
