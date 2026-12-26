"""A paddle and a ball on elastic. One dark bat sits in one bottom corner and smacks a crimson ball away
along the frame, up a post and across a rail, with a thin pink rubber line stretching out behind it. It always
comes back, bang on the beat: one edge, two, three, four, each hit harder, then one again. In a breakdown it
floats out slowly and the voice twangs the line. In a build it's a tiny rally that gets faster. At the drop the
ball winds the elastic round all four posts, one post a beat, and lands back on the bat on the one, then the
line whips in after it and it goes round the other way. From the second drop two balls do it and cross."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Addiction", "artist": "Malaa", "bpm": 122, "seconds": 300}
SWATCHES = {"ball": "#ff0838", "rubber": "#ff4f9a", "bat": "#4a12c8", "chalk": "#ffe4e0"}
# Corners in the order the elastic visits them: up a post, over, down a post, along...
TRIP = (5, 7, 6, 4, 0, 2, 3, 1, 5)


def setup(cube):
    u = np.full(cube.n, -99, np.float32)  # four edges are never on the way
    for k in range(8):
        idx, far = cube.route(TRIP[k], TRIP[k + 1])
        u[idx] = k + np.clip(far, 0, 0.999)
    out = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        spread = np.ptp(cube.xyz[part], axis=0)
        ax = int(spread.argmax())
        out[part] = sum(float(np.abs(cube.xyz[part, j]).mean()) for j in range(3) if j != ax)
    solid = ~np.asarray(cube.corners)
    line = np.zeros(cube.n, bool)
    for k in range(8):
        here = solid & (u.astype(int) == k)
        line |= here & (out > out[here].max() - 0.012)
    bats = []
    for corner in (5, 0):
        d = np.abs(np.asarray(cube.xyz) - cube.corner_xyz[corner])
        bats.append(np.flatnonzero((d.max(axis=1) < 0.62) & (np.sort(d, axis=1)[:, 1] < 0.30)))
    knots = [cube.corner[c] for c in TRIP[:8]]
    posts = [np.flatnonzero(solid & (u.astype(int) == k)) for k in (0, 2, 4, 6)]
    strand = np.flatnonzero(line)
    return {"hero": Hero("voice", 260, 1200), "score": Score(), "way": np.flatnonzero(u >= 0), "u": u[u >= 0], "strand": strand, "su": u[strand],
            "bats": bats, "knots": knots, "posts": posts, "clock": 0.0, "slip": 0.0, "start": 0.0,
            "smack": 0.0, "ring": np.zeros((2, 4)), "leg": 0, "last": [0.0, 0.0], "twang": 0.0}


def rally(beat, reach, long):
    """Where the ball is, in edges from the bat: away fast, hanging at the end, back faster."""
    v = beat / long
    return reach * np.sin(np.pi * v ** 0.85) ** 0.8


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, song = m.ear, f.track
    beats = dt / m.span
    s["clock"] += beats
    if f.audio.bpm:
        s["clock"] += ((f.audio.beat - s["clock"] + 0.5) % 1 - 0.5) * min(1.0, 10 * dt)
    if song and song.beat:  # line its bar up with the song's
        off = (round(song.beat - 1 + f.audio.beat - s["clock"]) + 1) % 4 - 1
        s["slip"] = s["slip"] + dt if off else 0.0
        if s["slip"] > 0.25 or f.discontinuity:
            s["clock"] += off
            s["slip"] = 0.0
    if m.drop:
        s["start"] = np.round(s["clock"])
    now = s["clock"]
    alive = min(1.0, 5 * f.energy)
    storm = m.since < 900 and m.storm > 0.3
    wrap = storm and (m.since < 32 or m.scene % 2 == 0)
    pair = storm and m.drops >= 2

    # --- where the ball is, and which stretch of the way the elastic covers ---------------------------
    if wrap:
        beat = max(0.0, now - s["start"]) % 16
        back = beat >= 8  # the other way round
        v = beat % 8
        # Post k is hit on beat k: up it, over the top or along the floor, and on
        if v < 4:
            ball, a, b = 2 * v, 0.0, 2 * v
        else:
            ball, a, b = 8.0 + 0.10 * np.sin(6 * np.pi * v) * (v < 5), 8 * ((v - 4) / 4) ** 2, 8.0
        if back:
            ball, a, b = 8 - ball, 8 - b, 8 - a
    else:
        if m.togo < 16 and m.since > 20:
            long = 2.0 if m.togo > 8 else 1.0
            reach = 0.95 * long / 2 + 0.05
            beat = now % long
        elif m.drive < 0.5 and not storm:
            long, beat = 8.0, now % 8
            reach = (1.7, 2.7)[int(now // 8) % 2]
        else:
            long, beat = 4.0, now % 4
            reach = (1.0, 2.0, 3.0, 4.0)[int(now // 4) % 4] * 0.97
            if m.opened < 32 and not m.drops:
                reach = min(reach, 1.0 + m.opened // 16)
        ball = rally(beat, reach, long)
        a, b = 0.0, ball
        back = storm and int(now // 16) % 2 == 1  # hit off the other face of the bat
        if back:
            ball, a, b = (8 - ball) % 8, 8 - b, 8.0
        if m.calm > 4:
            ball = ball + 0.03 * np.sin(2 * np.pi * now)

    # A smack each time it's on the bat, and each post rings as the ball goes up it
    if wrap:
        hit, s["leg"] = int(beat // 4) != s["leg"], int(beat // 4)
        s["last"][1] = 0.0
    else:
        near = min(ball % 8, 8 - ball % 8)
        hit = bool(near < 0.35 and s["last"][1] and near > s["last"][0])
        s["last"] = [near, 1.0 if near > 0.4 else 0.0 if hit else s["last"][1]]
    if (hit or m.drop) and alive > 0.2:
        s["smack"] = 1.0
    s["smack"] *= np.exp(-beats / 0.30)
    s["ring"] *= np.exp(-beats / 0.55)
    if wrap:
        for n, place in enumerate((ball % 8, (4 - ball) % 8)):
            if int(place) % 2 == 0 and v < 4:
                s["ring"][n, int(place) // 2] = 1.0
    s["twang"] = max(s["twang"] * np.exp(-beats / 0.8), 1.0 if h.note else 0.0)

    balls = [(ball % 8, a, b, 0.0)]
    if pair:
        balls.append(((4 - ball) % 8, a, b, 1.0))
    u, su = s["u"], s["su"]

    # --- the posts it hits --------------------------------------------------------------------------
    for n in range(1 + pair):
        for k in np.flatnonzero(s["ring"][n] > 0.03):
            rgb[s["posts"][k]] += c["bat" if n else "ball"] * (0.8 * s["ring"][n, k] * m.storm)

    # --- the elastic --------------------------------------------------------------------------------
    pull = min(1.0, (b - a) / 3)
    for _, _, _, second in balls:
        at = (4 - su) % 8 if second else su
        on = np.flatnonzero((at >= a) & (at <= b))
        # It hums with the bass and the voice: a standing wave with still points
        hum = np.sin(np.pi * at[on] * 4) * np.sin(2 * np.pi * now * 1.5)
        glow = 0.42 + 0.25 * pull + 0.33 * (0.5 * ear.rumble + 0.8 * s["twang"]) * hum
        rgb[s["strand"][on]] += (glow * alive)[:, None] * c["rubber"]
        for k in range(1, 8):  # it's hooked round every corner it has passed
            if a < k < b:
                rgb[s["knots"][(4 - k) % 8 if second else k]] += c["rubber"] * (0.32 * alive)
    rgb *= m.light

    # --- the bat, then the ball on top -------------------------------------------------------------
    for n, bat in enumerate(s["bats"][: 1 + pair]):
        rgb[bat] = (c["bat"] * (0.38 + 0.2 * ear.rumble) * alive + c["chalk"] * s["smack"] * alive) * m.hero_light
    size = 0.13 + 0.05 * storm + 0.03 * h.level
    for place, _, _, second in balls:
        gap = np.abs((u - place + 4) % 8 - 4)
        on = np.flatnonzero(gap < size)
        lit = s["way"][on]
        core = np.clip((0.4 * size - gap[on]) / 0.02, 0, 1)[:, None]
        tone = c["ball"] if not second else c["chalk"]
        rgb[lit] = (tone * (1 - 0.75 * core) + c["chalk"] * 0.75 * core) * (alive * m.hero_light)
