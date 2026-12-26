"""The standing block at a country show woodchop. One post is the log, pale and upright, and two axes work
it in turn, a bite each beat: a lime one swings along the top rail, round the corner and down the log, a
hot orange one along the bottom rail and up it. Both land in the same dark notch, which gets deeper with
every bite. Each chop in the tune throws a square cream chip out of the notch, along the frame and clean
off the end of it. The drop is the last cut: the top half hops, hangs, and crashes to the floor, where the
blow runs out over the whole ground as a cream and orange ring, and the cut pieces stay stacked along the floor,
one more with every log, and the axes are straight into the next log, with chips flying in threes.
Every sixteen beats another log falls and the contest moves to the other front post. In the later drops, or a
long one, two logs go at once in opposite corners. While the beat's on there are two at it on the front posts, taking
turns; each kick is a blow that runs out over the ground and up the other posts, each snare splits off chips every way,
and the bass drags long crosscut saws back and forth along the rails. With the beat gone the axes hang at the top of the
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
    lane = np.zeros(cube.n)
    for k, part in enumerate(cube.runs):
        lane[part] = k * 0.381 % 1
    logs = []
    for px, pz in LOGS:
        dx, dz = np.abs(x - px), np.abs(z - pz)
        post = (dx < 0.36) & (dz < 0.36)  # the whole width of it
        ways = []  # metres from the notch: up or down the log, then along a rail
        for top in (True, False):
            leg = (1.3 - NOTCH) if top else (1.3 + NOTCH)
            rise = (y - NOTCH) if top else (NOTCH - y)
            level = (y > 0.95) if top else (y < -0.95)
            for along, off in ((dx, dz), (dz, dx)):
                far = np.full(cube.n, 50.0, np.float32)
                rail = level & (off < 0.36)
                far[rail] = (leg + along)[rail]
                near = post & (rise > 0) & ~(level & (along > 0.30))
                far[near] = rise[near]
                i = np.flatnonzero(far < 40)
                ways.append((i, far[i]))
        ground = np.where(y < -0.95, dx + dz, 50.0).astype(np.float32)
        i = np.flatnonzero(post)
        logs.append({"i": i, "y": y[i], "grain": np.where((y[i] * 2.6 + 0.8 * lane[i]) % 1 < 0.55, 1.0, 0.08).astype(np.float32), "ways": ways, "ground": ground})
    # The blow: metres from the foot of the nearer front post, along the ground and up
    foot = (np.minimum(np.abs(x - 1.3), np.abs(x + 1.3)) + np.abs(z - 1.3) + (y + 1.3)).astype(np.float32)
    # The saws: the rails you can see, how far along each one, and which way it is pulled first
    front = (z > 1.0) & (np.abs(y) > 1.0) & (np.abs(x) < 1.02)
    side = (np.abs(x) > 1.0) & (np.abs(y) > 1.0) & (np.abs(z) < 1.02)
    saw = np.flatnonzero(side)  # the front rails are busy enough with axes and cut wood
    # Where the cut pieces are stacked: half a floor rail each, the front ones first
    ends = np.abs(np.where(np.abs(z) > 0.95, x, z))
    lying = (y < -0.95) & (ends > 0.07) & (ends < 0.92)
    piles = [np.flatnonzero(lying & m) for m in (
        (z > 0.95) & (x < 0), (z > 0.95) & (x > 0), (x < -0.95) & (z > 0), (x > 0.95) & (z > 0),
        (x < -0.95) & (z < 0), (x > 0.95) & (z < 0), (z < -0.95) & (x < 0), (z < -0.95) & (x > 0))]
    return {"piles": [(i, ends[i].astype(np.float32)) for i in piles], "stack": 0, "foot": foot, "saw": saw, "cut": (np.where(front, x, z)[saw] / 1.3).astype(np.float32),
            "pull": np.where((y[saw] > 0) ^ side[saw], 1.0, -1.0).astype(np.float32), "jolt": 9.0, "stroke": 0.0, "bass": 0.0,
            "hero": Hero("stab", 300, 2000), "score": Score(), "logs": logs, "rng": cube.rng,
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
        st.update(stack=0, jolt=9.0, depth=0.0, fell=9.0, bite=9.0, last=float(a.beat))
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
        st["stack"] = min(8, st["stack"] + 2) if not s.drop else 2 if s.drops < 2 else 3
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
    go = s.drive * alive * (1.0 if s.drops else 0.65)
    if ear.snap and go > 0.3:
        for w in range(4):
            st["chips"].append([-0.12 * (w % 2), w, st["log"] ^ (st["bites"] % 2)])
    st["chips"] = [[t + beats, w, n] for t, w, n in st["chips"] if t < 1.0][-22:]
    st["low"] += (1 - s.drive - st["low"]) * (1 - np.exp(-beats / 2))

    fell = st["fell"]
    falling = fell < 3.7 and s.drops > 0
    gap = 0.05 + 0.30 * st["depth"]
    hit = np.exp(-st["bite"] / 0.22)
    strong = 1.0 if raging else 0.42 + 0.20 * min(1.0, st["depth"] * 2)
    dim = 1 - 0.45 * h.shine

    def standing(log, rise=1.0):
        """The log with its notch, growing out of the floor when it is new."""
        i, y = log["i"], log["y"]
        wood = log["grain"] * inside(y - (-1.35 + 2.7 * rise), 0.02) * (1 - inside(np.abs(y - NOTCH) - gap, 0.015))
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
            blade = inside(np.abs(far - head - 0.25) - 0.55, 0.02) * (far > 0.05 + 0.45 * gap)
            shaft = (far > head + 0.80) * inside(far - head - 1.25, 0.02) * 0.60 * (1 - st["low"])
            much = np.maximum(blade * (0.95 + 0.35 * np.exp(-swing * 4)), shaft) * (0.55 + 0.45 * strong) * alive
            on = np.flatnonzero(much > 0.004)
            i = i[on]
            rgb[i] = rgb[i] * (1 - blade[on])[:, None] + c[name] * much[on, None]

    # --- the ground: as strong as the drums
    st["jolt"] = 0.0 if ear.kick else st["jolt"] + beats
    st["stroke"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    if go > 0.05:
        slide = st["cut"] - 0.42 * np.sin(np.pi / 2 * st["stroke"]) * st["pull"]
        teeth = (np.abs(slide) < 0.16 + 0.70 * st["bass"]) & (slide * 5 % 1 < 0.60)
        rgb[st["saw"][teeth]] += c["bark"] * np.float32((0.6 + 0.9 * st["bass"]) * go)
        if st["jolt"] < 1.3:
            on = np.flatnonzero(np.abs(st["foot"] - 0.2 - 3.6 * st["jolt"]) < 0.27)
            rgb[on] = np.maximum(rgb[on], c["orange"] * np.float32(go * (1.4 - st["jolt"])))

    if s.calm > 12:
        st["stack"] = 0  # swept up
    for k, (i, ends) in enumerate(st["piles"][:max(0, st["stack"] - 2 * (fell < 1.45))] if s.drops else ()):
        # what was cut lies stacked along the floor, end grain showing, and jumps with each bite
        grain = np.where((ends * 4.8) % 1 < 0.52, 0.95, 0.06)
        tone = c["cream"] * (0.72 + 0.28 * hit) + c["orange"] * 0.25 * hit
        rgb[i] = np.maximum(rgb[i], np.outer(grain * (dim * alive * (0.45 + 0.55 * s.drive)), tone))
    if falling:
        # the top half hops, hangs, and comes down on the floor
        for log in [st["logs"][st["old"]]] + ([st["logs"][(st["old"] + 2) % 4]] if pair and s.since > 3 else []):
            i, y = log["i"], log["y"]
            up = 0.45 * np.sin(min(1.0, fell / 0.5) * np.pi / 2) if fell < 0.95 else 0.45 - 3.4 * (fell - 0.95) ** 2 / 0.55**2
            foot = NOTCH + 0.25 + up
            top = inside(foot - y, 0.02) * inside(y - foot - 1.0, 0.02)
            stump = inside(y - NOTCH + 0.30, 0.02) * (0.5 if fell < 1.45 else 0.0)
            if fell < 1.5:
                rgb[i] += c["cream"] * (np.maximum(top, stump) * 1.1 * alive)[:, None]
            if fell > 1.4:  # crash
                run = (fell - 1.4) * 2.7  # two beats to cross the whole floor
                fade = min(1.0, (3.7 - fell) / 0.5)
                behind = run - log["ground"]
                ring = (behind > 0) & (behind < 0.75)
                rgb *= (1 - 0.9 * ring * fade)[:, None]
                rgb += np.outer(ring * (fade * alive), c["cream"])
                rgb += np.outer(((behind >= 0.75) & (behind < 2.0)) * (0.85 * fade * alive), c["orange"])
    new = min(1.0, max(0.0, fell - 0.9) / 0.5) if s.drops else 1.0
    if new > 0.01:
        standing(st["logs"][st["log"]], new)
        if pair:
            standing(st["logs"][(st["log"] + 2) % 4], new)
    if fell > 2 or not s.drops:  # the other front post is always at it too
        standing(st["logs"][st["log"] ^ 1], min(1.0, (fell - 2) / 0.6) if s.drops else 1.0)
        axes(st["logs"][st["log"] ^ 1], 1)
    axes(st["logs"][st["log"]], 0)
    if pair:
        axes(st["logs"][(st["log"] + 2) % 4], 1)
    rgb *= s.light

    # --- the chips, always on top
    for t, w, n in st["chips"]:
        if t < 0:
            continue
        i, far = st["logs"][n]["ways"][w]
        on = np.abs(far - 0.25 - 3.3 * t) < 0.21
        rgb[i[on]] = c["cream"] * np.float32(1.2 * min(1.0, alive + 0.2) * s.hero_light)
