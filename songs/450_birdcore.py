"""A dawn chorus gone hardcore. Small yellow beaks, three to an edge, wake one by one in the dark and gape at
every chirp: a solid triangle splits into two halves with a pink throat between them. High notes are answered
from the top of the frame and low ones from the floor, and a thin line of dawn climbs behind them.
A beat before the drop every beak shuts. The drop is woodpeckers, and not one beak: eight red heads draw back and
hammer the eight corners, and long pale chips fly the whole way down the edges. When the hush before it was short the
birds are already up: a skein flies through the cube as three flapping Vs, and the hammering comes after."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Birdcore", "artist": "Jerome Molnar, XEDOX", "bpm": 175.3, "seconds": 129}
SWATCHES = {"beak": "#ffc400", "throat": "#ff2a6a", "head": "#ff1200", "chip": "#ffe2b0", "dawn": "#0b6f8f",
            "blush": "#ff5a4a", "wing": "#39c8ff"}


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    n = cube.n
    beak, off, taper = np.full(n, 36, int), np.full(n, 9.0, np.float32), np.zeros(n, np.float32)
    level = np.zeros(36)
    for e, path in enumerate(cube.paths):
        p = xyz[path]
        axis = int(np.ptp(p, axis=0).argmax())
        side = [j for j in range(3) if j != axis]
        slot = np.clip(((p[:, axis] + 0.96) / 0.64).astype(int), 0, 2)
        centre = (slot - 1) * 0.64
        beak[path] = e * 3 + slot
        off[path] = p[:, axis] - centre
        q = p[:, side] - p[:, side].min(axis=0)
        q = q / np.maximum(q.max(axis=0), 1e-3)
        if p[:, side[0]].mean() < 0:
            q[:, 0] = 1 - q[:, 0]
        taper[path] = 0.65 * q[:, 0] + 0.35 * q[:, 1]  # 0 at the root of the beak, 1 at its point
        for k in range(3):
            level[e * 3 + k] = (k - 1) * 0.64 if axis == 1 else p[:, 1].mean()
    gap = np.abs(xyz - np.asarray(cube.corner_xyz, np.float32)[at.near])
    reach = gap.max(axis=1)  # metres from the nearest corner, along its edge
    return {"hero": Hero("lead", 700, 2050), "score": Score(fade=False), "at": at, "rng": cube.rng, "xyz": xyz,
            "beak": beak, "off": np.abs(off), "taper": 1 - 0.82 * taper, "level": level, "corner": at.near,
            "reach": reach, "lane": at.lane.astype(np.float32), "grain": at.grain,
            "gape": np.zeros(37), "awake": np.zeros(37), "order": cube.rng.permutation(36),
            "pull": np.zeros(8), "hits": np.full(8, 9.0), "hits2": np.full(8, 9.0), "pecks": 0, "tick": 0.0, "dawn": 0.0, "fly": -2.0,
            "up": False, "since": 99.0, "shows": 0, "now": 0.0, "slow": 0.0, "low": 0.0,
            "deep": 0.0, "full": 0.3, "hush": 99.0, "fresh": True, "shut": 1.0, "flock": False}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    x, y, z = st["xyz"].T
    rng = st["rng"]
    if f.discontinuity:
        st["gape"][:] = st["awake"][:] = 0
        st["hits"][:] = st["hits2"][:] = 9.0
        st["dawn"], st["shows"], st["fresh"] = 0.0, 0, True
    ease = lambda b: 1 - np.exp(-beats / b)
    # the lows go missing in every hush and come back all at once: that's the drop, on the very kick
    wave = f.audio.wave
    loud, low = f.energy * 0.5, 0.0
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        loud = float(np.sqrt(np.square(mono).mean()))
        low = float(np.sqrt(np.square((total[20:] - total[:-20]) / 20).mean()))
    if st["fresh"]:
        st.update(now=loud, slow=loud, low=low, deep=low, full=0.3, up=False, since=99.0, hush=99.0, fresh=False, shut=1.0)
    for name, over, value in (("now", 0.5, loud), ("slow", 8, loud), ("low", 0.2, low), ("deep", 1.6, low)):
        st[name] += (value - st[name]) * ease(over)
    st["full"] = max(st["deep"], st["full"] * np.exp(-beats / 900), 0.3)
    st["since"] += beats
    st["hush"] = 0.0 if st["up"] else st["hush"] + beats
    go = not st["up"] and (st["low"] > max(0.26, 0.55 * st["full"]) or s.drop and st["deep"] > 0.3 * st["full"])
    if go:
        st["flock"] = st["shows"] > 0 and st["hush"] < 16
        st["up"], st["since"] = True, 0.0
        st["shows"] += 1
        st["hits"][:], st["hits2"][:] = 0.0, 9.0
        st["pecks"], st["tick"], st["fly"] = 0, 0.0, 0.35
        st["gape"][:] = st["awake"][:] = 0.0
    elif st["up"] and st["since"] > 5 and st["deep"] < 0.35 * st["full"]:
        st["up"] = False
    storm = st["up"]
    # all eight together, then the flock, then trading blows. After a short hush the flock goes first
    scene = (int(st["since"] // 32) + st["flock"]) % 3 if storm else -1
    shut = 1.0 if st["now"] > 0.45 * st["slow"] else 0.0  # everything holds its breath
    st["shut"] += (shut - st["shut"]) * ease(0.12 if shut < st["shut"] else 0.5)

    # --- who opens up: the pitch says how high to look
    want = -1.2 + 2.4 * np.clip(h.pitch, 0, 1)
    if not storm and (h.note or ear.snap and rng.random() < 0.55):
        far = np.abs(st["level"] - want) + rng.random(36) * 0.9
        many = 3 if h.note else 1
        for k in np.argsort(far)[:many]:
            st["gape"][k] = 1.0
            st["awake"][k] = 1.0
    st["gape"][:36] *= np.exp(-beats / (0.45 if h.on else 0.28))
    st["awake"] *= np.exp(-beats / 7.0)
    if not storm:  # the early risers
        up = 2 + min(9, s.opened // 12)
        st["awake"][st["order"][:up]] = np.maximum(st["awake"][st["order"][:up]], 0.45)

    # --- dawn: one thin line, climbing through the quiet
    st["dawn"] = 0.0 if storm else min(1.0, st["dawn"] + beats / 110)
    if not storm:
        high = -1.25 + 2.1 * st["dawn"]
        band = np.abs(y - high - 0.05 * np.sin(3 * x + 2 * z)) < 0.035
        tone = c["dawn"] * (1 - st["dawn"]) + c["blush"] * st["dawn"]
        rgb += tone * (band * 0.55 * alive)[:, None]
        rgb += c["dawn"] * (((high - y) % 0.42 < 0.03) * (y < high) * 0.35 * alive)[:, None]

    # --- the beaks
    if not storm:
        g = st["gape"][st["beak"]]
        size = 0.15 + 0.12 * g
        room = size * st["taper"]
        in_ = st["off"] < room
        notch = st["off"] < room * g * 0.62
        lamp = np.maximum(st["awake"][st["beak"]] * 0.55, g)
        lamp = lamp * st["shut"] * alive
        rgb += c["beak"] * (in_ * ~notch * lamp * 1.15)[:, None]
        rgb += c["throat"] * (notch * lamp * (st["taper"] > 0.45))[:, None]

    if not storm:
        # a lone woodpecker, somewhere off in the trees
        if s.opened > 24 and ear.beat and ear.beats % 16 in (12, 13, 14):
            st["hits"][(ear.beats // 16 * 3) % 8] = 0.0
    st["hits"] += beats
    st["hits2"] += beats

    # --- the woodpeckers
    if storm and scene in (0, 2):
        st["tick"] += beats
        # four strokes in the bar, then a roll on the last beat of every second one
        bar = st["tick"] % 8
        rate = 2 if bar > 7 else 1
        n = int(st["tick"] * 2) if rate == 2 else int(st["tick"]) * 2
        if n != st["pecks"]:
            st["pecks"] = n
            who = np.ones(8, bool)
            if scene == 2 and rate == 1:  # they trade blows, corner against corner
                who = np.array([bin(k).count("1") % 2 == (n // 2) % 2 for k in range(8)])
            st["hits2"][who] = st["hits"][who]
            st["hits"][who] = 0.0
    hits = st["hits"]
    age = hits[st["corner"]]
    hits2 = st["hits2"][st["corner"]]
    reach = st["reach"]
    if storm and scene in (0, 2):
        back = 0.10 + 0.48 * np.clip(hits / 0.7, 0, 1) ** 0.7  # struck, then drawn back along the edges
        d = reach - back[st["corner"]]
        head = (d > 0) & (d < 0.40)
        bill = (d > -0.16) & (d <= 0)
        neck = (d >= 0.46) & (d < 0.53)
        power = alive
        rgb += c["head"] * (head * 1.25 * power)[:, None]
        rgb += c["chip"] * (bill * 1.1 * power)[:, None]
        rgb += c["head"] * (neck * 0.8 * power)[:, None]
    rgb += c["chip"] * ((reach < 0.36) * np.exp(-age / 0.2) * (1.3 if storm else 0.8) * alive)[:, None]
    # chips: each strip throws its own, some fast and some slow, all the way to the far corner
    for old, seed in ((age, 0.0), (hits2, 0.47)) if storm else ((age, 0.0),):
        if old.min() > 2.2:
            continue
        lane = (st["lane"] * 7.3 + seed) % 1.0
        out = np.stack((reach, 2.6 - reach)) if storm else reach[None]  # from this corner, and from the other end
        for way in out:
            chip = np.abs(way - 0.3 - old * (0.9 + 1.0 * lane)) < (0.17 if storm else 0.05)
            rgb += c["chip"] * (chip * (lane > 0.25) * np.clip(2.2 - old, 0, 1) * alive * (1.1 if storm else 0.9))[:, None]

    # --- the skein: a V of birds, wings beating, straight through and round again
    if scene == 1:
        st["fly"] += beats * 0.5
        if st["fly"] > 3.4:
            st["fly"] -= 3.4
        flap = 0.55 * np.cos(np.pi * st["since"])
        for lag, tone in ((0.0, c["wing"]), (0.62, c["beak"]), (1.24, c["wing"])):
            d = z - (st["fly"] - lag) + 0.85 * np.abs(x) - flap * (y / 1.3) * np.abs(x)
            rgb += tone * (np.clip(2.2 - np.abs(d) / 0.08, 0, 1) * 1.25 * alive)[:, None]
