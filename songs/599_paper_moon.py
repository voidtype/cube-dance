"""A boy on wires under a paper moon. A silver crescent hangs in one upper corner, and the boy is a bronze streak on
a swing: down one post, along the floor, up the near post and out towards the moon, a little higher each time, always
falling short. A thin silver wire runs from him to the crescent, and cardboard waves shuffle on the floor to the beat.

The chorus is heard, not timed: the synths open up over the bass. Then he kicks off one post after another in slow
motion, over the top of the cube, and every kick throws white powder that hangs and falls in arcs. The fourth jump
lands him on the moon. It rocks like a boat with him in it, and each note of the tune sends a rose-red ring out from
it across the frame. When the verse comes back he drops off. In later choruses more crescents answer, then all four.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, ball, skin

API = 1
SONG = {"title": "This Boys In Love", "artist": "The Presets", "bpm": 122.98, "seconds": 250}
SWATCHES = {"silver": "#dfeaff", "bronze": "#ff7a1a", "rose": "#ff1e6e", "sea": "#2418c8", "powder": "#ffffff"}
SWING = (3, 1, 5, 7, 6)                   # the swing's way: a post, the floor, the near post, the top rail, the moon
ARCH = (5, 7, 3, 1)                       # from post to post over the top
HOME = 6


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    def way(stops, first):
        parts = []
        for i, (a, b) in enumerate(zip(stops, stops[1:])):
            idx, along = cube.route(a, b)
            flat = np.sort(np.abs(cube.xyz[idx]), axis=1)
            parts.append((idx, (along + i + first).astype(np.float32), flat[:, 1] > 1.2))   # the outer lines carry the wire
        return parts
    # Every top corner seen flat: how far along from it, and how far down
    up = np.flatnonzero(y > -0.45)
    a = np.maximum(1.3 - np.abs(x[up]), 1.3 - np.abs(z[up]))
    d = 1.3 - y[up]
    keep = (a < 1.25) & ((a < 0.40) | (d < 0.40))
    up, a, d = up[keep], a[keep], d[keep]
    whose = (x[up] > 0) * 2 + (z[up] > 0)            # corner 6 is number 2
    floor = np.flatnonzero((y < -0.9) & ~np.isin(g.edge, [0, 2, 4, 6]))
    run = np.where(np.abs(np.abs(x[floor]) - 1.15) < 0.25, z[floor], x[floor])
    return {"hero": Hero("voice", 300, 1400), "score": Score(fade=False), "swing": way(SWING, -1), "arch": way(ARCH, 0),
            "up": up, "a": a - 0.70, "d": d - 0.70, "whose": whose, "floor": floor, "run": (run + 1.35) / 0.54,
            "xyz": cube.xyz.astype(np.float32), "corner": np.asarray(cube.corner_xyz, np.float32),
            "far": np.linalg.norm(cube.xyz - cube.corner_xyz[HOME], axis=1).astype(np.float32), "grain": g.grain > 0.40,
            "t": 0.0, "verse": 0.0, "chorus": -1.0, "sung": 0, "low": 1.0, "mid": 0.1, "seen": 0.0,
            "rock": 0.0, "tip": 0.0, "dust": [], "rings": [], "kicks": 0, "wave": 0, "swell": 0.0, "moon": 0.0}


def streak(rgb, parts, head, tail, tint, white):
    """A bar of light from tail to head, white-hot at the front."""
    lo, hi = min(head, tail), max(head, tail)
    for idx, along, _ in parts:
        if along[-1] < lo or along[0] > hi:
            continue
        m = (along >= lo) & (along <= hi)
        i, near = idx[m], np.abs(along[m] - head) / max(hi - lo, 1e-3)
        rgb[i] = np.maximum(rgb[i], (1 - 0.72 * near)[:, None] * tint)
        rgb[i[near < 0.28]] = white


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    b = dt / s.span
    if f.discontinuity:
        st.update(chorus=-1.0, verse=0.0, seen=0.0, low=1.0, mid=0.1, tip=0.0, rock=0.0)
        st["dust"].clear(), st["rings"].clear()
    st["t"] += b
    t, alive = st["t"], min(1.0, 3 * f.energy)

    # --- is it the chorus? The synths stand up over the bass
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64 and dt > 0:
        mono = np.asarray(wave).mean(axis=1)
        power = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 512)))
        k = 1 - np.exp(-dt / 1.3)
        st["low"] += (float(power[3:35].sum()) - st["low"]) * k
        st["mid"] += (float(power[35:225].sum()) - st["mid"]) * k
        st["seen"] += dt
    open_ = st["mid"] / (st["low"] + 1e-9)
    if st["chorus"] < 0:
        st["verse"] += b
        if ear.beat and alive > 0.4 and (st["seen"] > 4 and st["verse"] > 12 and open_ > 0.50 or st["verse"] > 224):
            st["chorus"], st["kicks"] = 0.0, 0
            st["sung"] += 1
    else:
        st["chorus"] += b
        if st["chorus"] > 24 and open_ < 0.41 or st["chorus"] > 230:
            st["chorus"], st["verse"] = -1.0, 0.0
    at = st["chorus"]
    singing, landed = at >= 0, at >= 32
    voice = 0.55 + 0.45 * h.level

    # --- the moon rocks. Each note gives it a push the way it's already going
    if h.note and landed:
        st["tip"] += 0.16 * (1 if st["tip"] >= 0 else -1)
        if not st["rings"] or st["rings"][-1] > 1.0:
            st["rings"] = st["rings"][-3:] + [0.0]
    step = min(b, 0.15)
    st["tip"] += step * (-(TAU / 8) ** 2 * st["rock"] - (0.10 if landed else 0.5) * st["tip"])
    st["rock"] = float(np.clip(st["rock"] + step * st["tip"], -0.62, 0.62))
    rock = st["rock"] + (0.16 * np.sin(t * TAU / 8) if landed else 0.05 * np.sin(t * TAU / 16))

    # --- a cardboard sea: two rows of cut-out waves that shuffle past each other
    if ear.beat:
        st["wave"] += 1
        st["swell"] = 1.0
    st["swell"] *= np.exp(-b / 0.4)
    slot = st["run"] + 0.5 * (st["wave"] - st["swell"] ** 2 * 0.99)
    sea = (slot % 2.0 < 0.62) * ((0.55 if not singing else 0.22) * (0.65 + 0.35 * st["swell"]) * alive)
    rgb[st["floor"]] = sea[:, None] * c["sea"]

    # --- rose rings, out from the moon
    for i in range(len(st["rings"])):
        st["rings"][i] += b
    st["rings"] = [r for r in st["rings"] if r < 5.0]
    for r in st["rings"]:
        on = np.abs(st["far"] - 0.95 * r - 0.3) < 0.10
        rgb[on] = c["rose"] * (0.95 * (1 - r / 5.5))

    # --- powder, hanging in the air and slowly coming down
    def puff(corner_a, corner_b, y):
        where = (st["corner"][corner_a] + st["corner"][corner_b]) / 2
        st["dust"] = st["dust"][-2:] + [[0.0, np.array([where[0], y, where[2]], np.float32)]]
    if singing and st["kicks"] < 5 and at >= 8 * st["kicks"]:
        n = st["kicks"]
        st["kicks"] += 1
        if n == 4:
            puff(HOME, HOME, 1.3)
            st["tip"] = 0.42                          # he lands, and it tips
        else:
            puff(*((5, 7) if n % 2 == 0 else (1, 3)), 0.0)
    for one in st["dust"]:
        one[0] += b
        age, where = one
        shell = ball(st["xyz"] - (where - np.array([0, 0.022 * age * age, 0], np.float32)), 0.2 + 2.3 * (1 - np.exp(-age / 4)))
        glow = skin(shell, 0.17) * st["grain"] * np.exp(-age / 4.5)
        i = np.flatnonzero(glow > 0.03)
        rgb[i] = np.maximum(rgb[i], glow[i, None] * c["powder"])
    st["dust"] = [q for q in st["dust"] if q[0] < 12]

    # --- the crescent: a disc with another disc bitten out of it
    lean = TAU / 8 + rock
    bite = 0.34
    pa, pd = st["a"], st["d"]
    disc = pa * pa + pd * pd < 1.04
    left = np.square(pa - bite * np.cos(lean)) + np.square(pd - bite * np.sin(lean)) > 0.90
    bright = np.zeros(4, np.float32)
    st["moon"] += ((1.0 if landed else 0.5 if singing else 0.30) - st["moon"]) * (1 - np.exp(-b / 0.5))
    bright[2] = st["moon"] * (0.75 + 0.25 * h.level if landed else 1.0)
    if landed and st["sung"] >= 2 and at > 48:        # others answer, later on
        bright[1] = 0.7
        if st["sung"] >= 3 or at > 80:
            bright[[0, 3]] = 0.55
    moon = (disc & left) * bright[st["whose"]] * (0.35 + 0.65 * alive)
    on = moon > 0
    rgb[st["up"][on]] = moon[on, None] * c["silver"]

    # --- the boy
    skin_, hot = c["bronze"] * (voice * (0.4 + 0.6 * alive)), (0.55 * c["bronze"] + 0.45) * (0.5 + 0.5 * alive)
    if landed:                                        # he sits in the belly of it and slides as it tips
        spot = TAU / 8 + 1.5 * rock
        him = np.square(pa + 0.88 * np.cos(spot)) + np.square(pd + 0.88 * np.sin(spot)) < 0.30 ** 2
        rgb[st["up"][him & (st["whose"] == 2)]] = c["bronze"] * voice
        return
    if singing:
        n, e = int(at // 8), at % 8 / 8
        q = 2 * e - 1
        e = 0.5 + 0.5 * (0.45 * q + 0.55 * q ** 3)    # quick off the post, floating over the top
        size = 0.20 + 0.30 * q * q
        if n == 3:                                    # this time he makes it: off the far post, right over to the moon
            path, head, back = ((st["arch"], 2.5 - 2.5 * e, 1) if e < 0.6 else (st["swing"], 2.0 + (e - 0.6) * 2.4, -1))
        else:
            path = st["arch"]
            head, back = (0.5 + 2.0 * e, -1) if n % 2 == 0 else (2.5 - 2.0 * e, 1)
        streak(rgb, path, head, head + back * size, skin_, hot)
        return
    high = 0.95 + 0.40 * min(1.0, st["verse"] / 112)  # higher every time, never enough
    turn = st["verse"] * TAU / 8
    head = 1 + high * np.cos(turn)
    speed = -np.sin(turn)
    for idx, along, outer in st["swing"]:             # the wire
        m = outer & (along > head) & (along < 2.5)
        rgb[idx[m]] = np.maximum(rgb[idx[m]], c["silver"] * (0.13 + 0.17 * h.level * h.shine))
    streak(rgb, st["swing"], head, head - (0.24 + 0.42 * abs(speed)) * (1 if speed >= 0 else -1), skin_, hot)
