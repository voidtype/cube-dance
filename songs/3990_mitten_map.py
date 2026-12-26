"""How people from Michigan show you where they live: hold up a hand, it's the map, and point.

The front of the frame is one big ink-blue mitten. Its four fingers stand on the top rail, its thumb is
the right-hand post, and on every kick it's pumped up out of the floor. One hot orange dot goes tap, tap
at the root of the thumb: that's Detroit, and each tap runs out along the frame. The riff flicks the
fingers one after another. Eight bars at a time more hands go up behind it: one at the back that answers,
then a wave of four, then all of them held high. When the kick comes back after a gap every hand is thrown
clean off the top on each beat, and the dots join into one low orange skyline where the wrists were.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Put Your Hands Up For Detroit", "artist": "Fedde Le Grand ", "bpm": 128.01, "seconds": 180}
SWATCHES = {"ink": "#1026ff", "tip": "#58b4ff", "violet": "#6a14e8", "sea": "#0070d8", "city": "#ff5a00", "hot": "#ffc070"}
FINGERS = ((-1.15, 1.18), (-0.55, 1.36), (0.05, 1.32), (0.65, 1.14))  # where along the hand, how tall


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.9, z < -0.9
    side = ~(front | back)
    face = np.where(front, 0, np.where(back, 2, np.where(x > 0, 1, 3)))
    u = np.where(front, x, np.where(back, -x, np.where(x > 0, -z, z))).astype(np.float32)
    finger, tip = np.full(cube.n, -1), np.full(cube.n, -9.0, np.float32)
    for i, (at, tall) in enumerate(FINGERS):
        here = np.abs(u - at) < 0.215
        finger[here], tip[here] = i, tall
    tip = np.maximum(tip, np.where(u < 0.9, 0.3, 0.2)).astype(np.float32)  # the palm, or the thumb
    # The skyline: a building in every 30 cm, and a tower on each post
    lot = np.floor((u + 1.35) / 0.3).astype(int).clip(0, 8)
    low = np.array([0, .34, .16, .40, .24, .12, .40, .28, 0])[lot]
    tower = np.where(x > 0, np.where(z > 0, 0.95, 1.3), np.where(z > 0, 1.3, 0.75))
    roof = np.where(np.abs(u) > 0.94, tower, low) - 1.35
    window = (lot * 7 + np.floor((y + 1.35) / 0.17).astype(int) * 3 + face * 5) % 8
    tap = np.abs(x - 1.15) + np.abs(y + 0.35) + np.abs(z - 1.15)
    return {"hero": Hero("stab", 300, 1800), "score": Score(fade=False), "at": Place(cube), "y": y, "u": u,
            "faces": [np.flatnonzero(face == k) for k in range(4)], "finger": finger, "tip": tip,
            "roof": roof.astype(np.float32), "window": window, "tap": tap.astype(np.float32),
            "dot": (np.abs(y + 0.35) < 0.27) & (x > 0.9) & (z > 0.9),
            "dots": (np.abs(y + 0.35) < 0.2) & (np.abs(x) > 0.9) & (np.abs(z) > 0.9),
            "gone": 9.0, "n": 0, "since": 99.0, "busy": 0.0, "flick": np.zeros(4), "next": 0, "taps": [], "half": False, "blaze": 0.0}


def hand(st, k, off):
    """Which lights of side k the hand covers, moved up by ``off`` metres, and how near its fingertips."""
    i = st["faces"][k]
    y = st["y"][i] - off
    return i, ((y < st["tip"][i]) & (y > -1.4)) * (0.42 + 0.58 * np.clip((y + 0.3) / 1.3, 0, 1)), y


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(gone=9.0, n=0, since=99.0, taps=[], busy=0.0)
        st["flick"][:] = 0
    alive = min(1.0, 3 * f.energy)
    st["gone"] += beats
    st["since"] += beats
    if ear.kick:
        if st["gone"] > 5 and alive > 0.3:
            st["since"], st["n"] = 0.0, 0  # the kick is back: throw them
        st["gone"] = 0.0
    if ear.beat:
        st["n"] += 1
    p = a.beat if a.bpm else min(1.0, st["gone"])
    drums = float(st["gone"] < 3) * min(1.0, 0.3 + s.drive)
    st["busy"] += (drums - st["busy"]) * (1 - np.exp(-beats / (0.15 if drums > st["busy"] else 1.2)))
    busy, n = st["busy"], st["n"]
    thrown = st["since"] < 32
    act = 4 if thrown else (n // 32) % 4
    up = max(1 - p / 0.86, (p - 0.86) / 0.14)  # up on the beat, then sinking

    # Tap, tap: on the beat and on the half
    half = p > 0.5
    if (ear.beat or half and not st["half"]) and (busy > 0.4 or h.level > 0.4) and alive > 0.2:
        st["taps"] = st["taps"][-2:] + [[0.0, 1.0 if ear.beat else 0.6]]
    st["half"] = half
    st["flick"] *= np.exp(-beats / 0.45)
    if h.note:
        st["next"] = (st["next"] + 1) % 4
        st["flick"][st["next"]] = 1.0

    # --- the hands
    level = alive * (0.42 + 0.58 * busy)
    for k, tone in enumerate(("ink", "sea", "violet", "sea")):
        if act == 4:      # all thrown past the top edge
            off, much = -1.5 + 4.1 * p ** 0.8, 1.0
        elif act == 0:    # one hand, the others only as fingertips over the floor
            off, much = (-1.05 * (1 - up), 1.0) if k == 0 else (-2.2 + 0.25 * up, 0.6)
        elif act == 1:    # front and back answer each other
            mine = up if n % 2 == (k == 2) else 0.12
            off, much = -1.5 * (1 - mine) if k in (0, 2) else -2.2, 1.0 if k == 0 else 0.8
        elif act == 2:    # a wave through all four
            turn = (n + p - (0, 1, 2, 1)[k] * 0.5) % 2 / 2
            off, much = -1.7 * (0.5 - 0.5 * np.cos(2 * np.pi * turn)), 1.0 if k == 0 else 0.8
        else:             # held high, shaken by the kick
            off, much = -0.45 * p if k == 0 else -0.45 * (1 - p), 1.0 if k == 0 else 0.7
        off = off * busy + (-0.95 + 0.25 * h.level - 0.9 * (k > 0)) * (1 - busy)
        i, body, y = hand(st, k, off)
        far = np.clip((y - 0.2) / 0.9, 0, 1)[:, None]
        glow = body * (0.75 + 0.45 * ear.thump * busy) * much * level
        if k or act > 1:  # the palm goes hollow, so the shape stays sharp
            glow = glow * np.where(y < -0.35, 0.08, 1.0)
        rgb[i] += (c[tone] + (c["tip"] - c[tone]) * 0.55 * far) * glow[:, None]
        # The riff flicks the fingers
        lit = np.append(st["flick"], 0.0)[st["finger"][i]] * (body > 0) * (y > 0.25)
        rgb[i] += c["hot"] * (lit * (1.0 if k == 0 else 0.5) * (0.4 + 0.6 * busy) * alive)[:, None]

    # --- the city
    want = 1.0 if thrown else 0.75 if act == 3 else 0.0
    st["blaze"] += (want * busy - st["blaze"]) * (1 - np.exp(-beats / 0.12))
    if st["blaze"] > 0.02:
        town = st["y"] < st["roof"] + 0.25 * ear.thump
        shine = np.where((st["window"] + n) % 8 < 4, 1.0, 0.06) * (0.6 + 0.5 * ear.thump)
        rgb *= (1 - 0.85 * town * st["blaze"])[:, None]
        rgb += c["city"] * (town * shine * st["blaze"] * alive)[:, None]
    # --- Detroit, last, so it's always on top
    for one in st["taps"]:
        one[0] += beats
        ring = np.clip(1.4 - np.abs(st["tap"] - 0.3 - 3.4 * one[0]) / 0.12, 0, 1) * np.exp(-one[0] / 0.35) * one[1]
        rgb += c["city"] * (ring * 1.1 * alive * (0.4 + 0.6 * busy))[:, None]
    st["taps"] = [one for one in st["taps"] if one[0] < 1.1]
    hit = max((np.exp(-one[0] / 0.25) * one[1] for one in st["taps"]), default=0.0)
    where = st["dots"] if thrown or act > 1 else st["dot"]
    rgb[where] *= 0.1
    rgb[where] += (c["city"] * (0.55 + 0.45 * hit) + c["hot"] * 0.5 * hit) * alive
    rgb[st["dot"]] = np.maximum(rgb[st["dot"]], c["city"] * (0.7 + 0.3 * hit) * alive)
