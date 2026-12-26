"""A dawn chorus gone hardcore. Small yellow beaks, three to an edge, wake one by one in the dark and gape at
every chirp: a solid triangle splits into two halves with a pink throat between them. High notes are answered
from the top of the frame and low ones from the floor, and a thin line of dawn climbs behind them.
The drop is woodpeckers: eight red heads draw back and hammer the eight corners, and pale chips fly off down
the edges. After that the nest screams back, then a skein of birds flies through the cube as a flapping V."""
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
            "pull": np.zeros(8), "hits": np.full(8, 9.0), "pecks": 0, "tick": 0.0, "dawn": 0.0, "fly": -2.0,
            "up": False, "since": 99.0, "shows": 0, "now": 0.0, "slow": 0.0, "base": 0.0, "full": 1e-3}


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
        st["hits"][:], st["dawn"], st["shows"] = 9.0, 0.0, 0
    ease = lambda b: 1 - np.exp(-beats / b)
    # how loud it is against itself lately: this song jumps to full weight without much of a hush first
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy
    if f.discontinuity or st["base"] == 0:
        st.update(now=loud, slow=loud, base=loud, full=max(loud, 1e-3), up=False, since=99.0)
    for name, over in (("now", 1.5), ("slow", 6), ("base", 26)):
        st[name] += (loud - st[name]) * ease(over)
    st["full"] = max(st["slow"], st["full"] * np.exp(-beats / 900))
    st["since"] += beats
    leap = st["now"] > 1.45 * st["base"] and st["now"] > 0.7 * st["full"] and s.opened > 16
    go = (s.drop or ear.beat and st["since"] > 24 and (leap or not st["up"] and s.opened > 110)) and not (st["up"] and st["since"] < 24)
    if go:
        st["up"], st["since"] = True, 0.0
        st["shows"] += 1
        st["hits"][:] = 0.0
        st["pecks"], st["tick"] = 0, 0.0
    elif st["up"] and st["since"] > 20 and st["slow"] < 0.6 * st["full"]:
        st["up"] = False
    storm = st["up"]
    scene = int(st["since"] // 32) % 3 if storm else -1
    if storm and st["shows"] % 2 == 0:
        scene = (2, 0, 1)[scene]

    # --- who opens up: the pitch says how high to look
    want = -1.2 + 2.4 * np.clip(h.pitch, 0, 1)
    if h.note or ear.snap and rng.random() < (0.9 if storm else 0.55):
        far = np.abs(st["level"] - want) + rng.random(36) * 0.9
        many = 7 if scene == 1 else 3 if h.note else 1
        for k in np.argsort(far)[:many]:
            st["gape"][k] = 1.0
            st["awake"][k] = 1.0
    st["gape"][:36] *= np.exp(-beats / (0.45 if h.on else 0.28))
    st["awake"] *= np.exp(-beats / (7.0 if not storm else 2.0))
    if not storm:  # the early risers
        up = 2 + min(9, s.opened // 12)
        st["awake"][st["order"][:up]] = np.maximum(st["awake"][st["order"][:up]], 0.45)
    if scene == 1 and ear.beat:  # the whole nest, one half and then the other
        st["gape"][np.arange(37) % 2 == ear.beats % 2] = 1.0

    # --- dawn: one thin line, climbing through the quiet
    st["dawn"] = 0.0 if storm else min(1.0, st["dawn"] + beats / 110)
    if not storm:
        high = -1.25 + 2.1 * st["dawn"]
        band = np.abs(y - high - 0.05 * np.sin(3 * x + 2 * z)) < 0.035
        tone = c["dawn"] * (1 - st["dawn"]) + c["blush"] * st["dawn"]
        rgb += tone * (band * 0.55 * alive)[:, None]
        rgb += c["dawn"] * (((high - y) % 0.42 < 0.03) * (y < high) * 0.35 * alive)[:, None]

    # --- the beaks
    if scene != 2:
        g = st["gape"][st["beak"]]
        size = 0.15 + 0.12 * g
        room = size * st["taper"]
        in_ = st["off"] < room
        notch = st["off"] < room * g * 0.62
        lamp = np.maximum(st["awake"][st["beak"]] * 0.55, g)
        lamp = lamp * (0.45 if scene == 0 else 1.0) * alive
        rgb += c["beak"] * (in_ * ~notch * lamp * 1.15)[:, None]
        rgb += c["throat"] * (notch * lamp * (st["taper"] > 0.45))[:, None]

    if not storm:
        # a lone woodpecker, somewhere off in the trees
        if s.opened > 24 and ear.beat and ear.beats % 16 in (12, 13, 14):
            st["hits"][(ear.beats // 16 * 3) % 8] = 0.0
    st["hits"] += beats

    # --- the woodpeckers
    if storm and scene in (0, 2):
        st["tick"] += beats
        # four strokes in the bar, then a roll on the last beat of every second one
        bar = st["tick"] % 8
        rate = 2 if bar > 7 else 1
        n = int(st["tick"] * 2) if rate == 2 else int(st["tick"]) * 2
        if n != st["pecks"]:
            st["pecks"] = n
            if st["shows"] % 2 or rate == 2:
                st["hits"][:] = 0.0
            else:  # second time round they trade blows, corner against corner
                st["hits"][[k for k in range(8) if bin(k).count("1") % 2 == (n // 2) % 2]] = 0.0
    hits = st["hits"]
    age = hits[st["corner"]]
    reach = st["reach"]
    if storm and scene in (0, 2):
        back = 0.10 + 0.48 * np.clip(hits / 0.7, 0, 1) ** 0.7  # struck, then drawn back along the edges
        d = reach - back[st["corner"]]
        head = (d > 0) & (d < 0.30)
        bill = (d > -0.13) & (d <= 0)
        neck = (d >= 0.35) & (d < 0.42)
        power = alive * (1.0 if scene == 0 else 0.7)
        rgb += c["head"] * (head * 1.25 * power)[:, None]
        rgb += c["chip"] * (bill * 1.1 * power)[:, None]
        rgb += c["head"] * (neck * 0.8 * power)[:, None]
    rgb += c["chip"] * ((reach < 0.30) * np.exp(-age / 0.16) * (1.2 if storm else 0.8) * alive)[:, None]
    # chips: each strip throws its own, some fast and some slow, dying as they go
    if age.min() < 2:
        for seed in (0.0, 0.47):
            lane = (st["lane"] * 7.3 + seed) % 1.0
            fly = 0.25 + age * (0.5 + 1.3 * lane)
            chip = (np.abs(reach - fly) < 0.045) & (lane > 0.3)
            rgb += c["chip"] * (chip * np.clip(1.3 - age, 0, 1) * alive)[:, None]

    # --- the skein: a V of birds, wings beating, straight through and round again
    if scene == 2:
        st["fly"] += beats * 0.42
        if st["fly"] > 3.6:
            st["fly"] = -1.6
        flap = 0.45 * np.sin(np.pi * st["tick"])
        for lag, tone in ((0.0, c["wing"]), (0.62, c["beak"]), (1.24, c["wing"])):
            d = z - (st["fly"] - lag) + 0.85 * np.abs(x) - flap * (y / 1.3) * np.abs(x)
            rgb += tone * (np.clip(1.5 - np.abs(d) / 0.07, 0, 1) * (reach > 0.62) * 1.2 * alive)[:, None]
