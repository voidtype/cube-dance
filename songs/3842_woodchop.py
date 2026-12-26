"""The standing block at a country show woodchop. One post is the log, pale and upright, and two axes work
it in turn, a bite each beat: a lime one swings along the top rail, round the corner and down the log, a
hot orange one along the bottom rail and up it. Both land in the same dark notch, which gets deeper with
every bite. Each chop in the tune throws a square cream chip out of the notch, along the frame and clean
off the end of it. The drop is the last cut: the top half hops, hangs, and crashes to the floor, where the
blow runs out along the rails and the cut piece stays lying, and the axes are straight into the next log, with chips flying in threes.
Every sixteen beats another log falls and the contest moves to the other front post. In the later drops, or a
long one, two logs go at once in opposite corners. With the beat gone the axes hang at the top of the
swing and creep in as the drop comes near."""
import numpy as np
from cube_dance.songkit import Hero, Score, inside, skin

API = 1
SONG = {"title": "Chop Dat (Original Mix)", "artist": "Becking", "bpm": 140.0, "seconds": 219}
SWATCHES = {"cream": "#ffe3b0", "lime": "#8dff00", "orange": "#ff4a00", "bark": "#8a4a1c"}
LOGS = ((1.3, 1.3), (-1.3, 1.3), (-1.3, -1.3), (1.3, -1.3))  # x and z: the two at the front, then the ones opposite them
NOTCH = -0.10
CUT = 16  # beats to a log


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    logs = []
    for px, pz in LOGS:
        dx, dz = np.abs(x - px), np.abs(z - pz)
        post = np.hypot(dx, dz) < 0.17
        ways = []  # metres from the notch: up or down the log, then along a rail
        for top in (True, False):
            leg = (1.3 - NOTCH) if top else (1.3 + NOTCH)
            rise = (y - NOTCH) if top else (NOTCH - y)
            level = (y > 1.17) if top else (y < -1.17)
            for along, off in ((dx, dz), (dz, dx)):
                far = np.full(cube.n, 50.0, np.float32)
                rail = level & (off < 0.17)
                far[rail] = (leg + along)[rail]
                near = post & (rise > 0) & ~(level & (along > 0.12))
                far[near] = rise[near]
                i = np.flatnonzero(far < 40)
                ways.append((i, far[i]))
        ground = np.where(y < -1.15, dx + dz, 50.0).astype(np.float32)
        i = np.flatnonzero(post)
        logs.append({"i": i, "y": y[i], "ways": ways, "ground": ground})
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "logs": logs, "rng": cube.rng,
            "log": 0, "depth": 0.0, "bites": 0, "clock": 0.0, "last": 0.0, "fell": 9.0, "old": 0, "bite": 9.0, "chips": [],
            "side": 0, "low": 0.0}


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["chips"].clear()
        st.update(depth=0.0, fell=9.0, bite=9.0, last=float(a.beat))
    raging = s.storm > 0.7 and s.drops > 0
    pair = raging and (s.drops >= 2 or s.since > 32)

    # --- the beat, counted here so each axe knows whose turn it is
    st["fell"] += beats
    st["bite"] += beats
    wrapped = a.beat < st["last"] - 0.5
    st["last"] = float(a.beat)
    if wrapped:
        st["bites"] += 1
        if s.drive > 0.3 and alive > 0.3:
            st["bite"] = 0.0
            st["depth"] = min(1.0, st["depth"] + 1 / CUT) if raging else min(0.8, st["depth"] + 1 / 80)
    if s.drop or raging and wrapped and st["depth"] >= 1.0:
        st.update(old=st["log"], log=(st["log"] + 1) % 2, depth=0.0, fell=0.0, bite=0.0)
        for w in range(4):  # the last cut throws chips every way
            for late in (0.0, 0.35):
                st["chips"].append([-late, w, st["old"]])
    if h.note:
        way = (st["side"] * 2 + int(st["rng"].integers(2))) % 4
        st["side"] += 1
        for late in ((0.0, 1 / 6, 1 / 3) if raging else (0.0,)):
            st["chips"].append([-late, way, st["log"]])
            if pair:
                st["chips"].append([-late, 3 - way, (st["log"] + 2) % 4])
    st["chips"] = [[t + beats, w, n] for t, w, n in st["chips"] if t < 1.5][-22:]
    st["low"] += (1 - s.drive - st["low"]) * (1 - np.exp(-beats / 2))

    fell = st["fell"]
    falling = fell < 2.0 and s.drops > 0
    gap = 0.05 + 0.30 * st["depth"]
    hit = np.exp(-st["bite"] / 0.22)
    strong = 1.0 if raging else 0.42 + 0.20 * min(1.0, st["depth"] * 2)
    dim = 1 - 0.45 * h.shine

    def standing(log, rise=1.0):
        """The log with its notch, growing out of the floor when it is new."""
        i, y = log["i"], log["y"]
        wood = inside(y - (-1.35 + 2.7 * rise), 0.02) * (1 - inside(np.abs(y - NOTCH) - gap, 0.015))
        lip = skin(np.abs(y - NOTCH) - gap - 0.05, 0.07) * hit
        rgb[i] += c["cream"] * ((wood * 0.95 * dim * strong + lip * 0.8) * alive)[:, None]

    def axes(log, shift):
        """Each lands every second beat. Its head leads and a short dim handle follows."""
        for k, name in enumerate(("lime", "orange")):
            i, far = log["ways"][0 if k == 0 else 3]
            phase = ((st["bites"] + shift + k) % 2 + float(a.beat)) / 2
            swing = 2.5 * abs(np.sin(np.pi * phase)) ** 0.9
            hang = 2.7 - 1.3 * ear.lift + 0.04 * np.sin(20 * f.t) * ear.lift
            head = gap * 0.4 + swing * (1 - st["low"]) + hang * st["low"]
            blade = inside(np.abs(far - head) - 0.28, 0.02)
            shaft = (far > head + 0.28) * inside(far - head - 1.05, 0.02) * 0.30
            much = np.maximum(blade * (0.95 + 0.35 * np.exp(-swing * 4)), shaft) * (0.55 + 0.45 * strong) * alive
            rgb[i] *= (1 - blade)[:, None]
            rgb[i] += c[name] * much[:, None]

    if raging and (s.since > 2 or fell > 2):
        # what was cut lies along the bottom rail until the next one lands on it
        for k in (0, 2) if pair and s.since > 18 else (0,):
            i, far = st["logs"][(st["old"] + k) % 4]["ways"][2]
            fallen = inside(np.abs(far - 2.05) - 0.62, 0.02)
            rgb[i] += c["cream"] * (fallen * 0.55 * dim * alive)[:, None]
            rgb[i] += c["orange"] * (skin(np.abs(far - 2.05) - 0.62, 0.08) * hit * alive)[:, None]
    if falling:
        # the top half hops, hangs, and comes down on the floor
        for log in [st["logs"][st["old"]]] + ([st["logs"][(st["old"] + 2) % 4]] if pair and s.since > 3 else []):
            i, y = log["i"], log["y"]
            up = 0.45 * np.sin(min(1.0, fell / 0.5) * np.pi / 2) if fell < 0.95 else 0.45 - 3.4 * (fell - 0.95) ** 2 / 0.55**2
            foot = NOTCH + 0.25 + up
            top = inside(foot - y, 0.02) * inside(y - foot - 1.0, 0.02)
            stump = inside(y - NOTCH + 0.30, 0.02) * (0.5 if fell < 1.45 else 0.0)
            rgb[i] += c["cream"] * (np.maximum(top, stump) * 1.1 * alive)[:, None]
            if fell > 1.4:  # crash
                run = (fell - 1.4) * 5.5
                ring = inside(np.abs(log["ground"] - run) - 0.32, 0.03) * (1 - 0.6 * (fell - 1.4) / 0.6)
                rgb += c["cream"] * (ring * alive)[:, None]
                rgb += c["orange"] * (inside(log["ground"] - run + 0.32, 0.03) * 0.45 * (2.0 - fell) / 0.6 * alive)[:, None]
    new = min(1.0, max(0.0, fell - 0.9) / 0.5) if s.drops else 1.0
    if new > 0.01:
        standing(st["logs"][st["log"]], new)
        if pair:
            standing(st["logs"][(st["log"] + 2) % 4], new)
    axes(st["logs"][st["log"]], 0)
    if pair:
        axes(st["logs"][(st["log"] + 2) % 4], 1)
    rgb *= s.light

    # --- the chips, always on top
    for t, w, n in st["chips"]:
        if t < 0:
            continue
        i, far = st["logs"][n]["ways"][w]
        fly = inside(np.abs(far - 0.25 - 3.3 * t) - 0.21, 0.02)
        rgb[i] *= (1 - fly)[:, None]
        rgb[i] += c["cream"] * (fly * 1.2 * min(1.0, alive + 0.2) * s.hero_light)[:, None]
