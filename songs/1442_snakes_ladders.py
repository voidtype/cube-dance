"""The board game, played on the frame. A cream counter climbs brown rungs up one post, two squares, four
squares, almost to the roof, where a green zigzag snake that hasn't moved all game lies with its head on the
last one. Until the drop you can hardly see it. Then the mouth opens red and a thick solid green body shoots down the
post out of it and runs round the whole floor, with the counters sliding down inside. The bass is the snake: every
growl swells its body. Eight bars later it leaves its square and hunts. The second drop belongs to the ladders: all
four posts are bright rungs with counters racing up them, and the snake, red now, circles the roof and waits."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Snakes & Ladders", "artist": "Calyx & TeeBee", "bpm": 172.0, "seconds": 302}
SWATCHES = {"cream": "#ffe2b0", "green": "#00d828", "lime": "#a8ff00", "brown": "#a83c08", "mouth": "#ff0a18"}
BOARD = (7, 3, 2, 0, 1, 5, 7)  # the snake from its head down to the floor, then the ladder back up to the head
STRIKE = (7, 5, 4, 0, 1, 5)    # the first drop: down the near post and round the floor
ROOF = (7, 3, 2, 6, 7)         # the second: round the top
SQUARES = 9


def along(p, ends, path):
    """For every light: how many edges along this path it is, and how far off it."""
    best, far = np.zeros(len(p), np.float32), np.full(len(p), 9.0, np.float32)
    for leg in range(len(path) - 1):
        a, b = ends[path[leg]], ends[path[leg + 1]]
        w = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.linalg.norm(p - a - w[:, None] * (b - a), axis=1)
        m = d < far - 1e-4
        best[m], far[m] = (leg + w)[m], d[m]
    return best, far < 0.36


def chapter(f, score):
    """Which drop this is. The deck knows even if the DJ starts in the middle of the song."""
    if f.track and f.track.phrases and f.track.elapsed is not None:
        kinds = [q.kind == "chorus" for q in f.track.phrases]
        n = sum(k and not (i and kinds[i - 1]) and q.time < f.track.elapsed + 0.5
                for i, (k, q) in enumerate(zip(kinds, f.track.phrases)))
        return max(1, n)
    return max(1, score.drops)


def setup(cube):
    ends = np.asarray(cube.corner_xyz, np.float32)
    p = cube.xyz.astype(np.float32)
    best, side, far = np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32), np.full(cube.n, 9.0, np.float32)
    for leg in range(6):
        a, b = ends[BOARD[leg]], ends[BOARD[leg + 1]]
        w = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        r = p - a - w[:, None] * (b - a)
        d = np.linalg.norm(r, axis=1)
        out = np.cross(b - a, a + b)
        out /= np.linalg.norm(out)
        m = d < far - 1e-4
        best[m], side[m], far[m] = (leg + w)[m], (r @ out)[m], d[m]
    on = far < 0.36
    side = np.clip(side / 0.13, -1, 1)
    x, y, z = p.T / 1.3
    up = cube.xyz01[:, 1]
    step = up * SQUARES
    rung = (np.abs(step % 1.0 - 0.5) < 0.2)
    def post(a, b):
        return (x * a > 0.72) & (z * b > 0.72)
    strike, struck = along(p, ends, STRIKE)
    ring, roof = along(p, ends, ROOF)
    turn = np.zeros(cube.n, np.float32)      # when each post's counter sets off, going round
    for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        turn[(x * a > 0) & (z * b > 0)] = i
    posts = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    return {"strike": strike, "struck": struck, "ring": ring, "roof": roof & ~(posts & (y < 0.72)), "posts": posts, "turn": turn,
            "bars": posts & (np.abs(up * SQUARES % 1.0 - 0.5) < 0.27), "lap": 0.0,
            "hero": Hero("bass", 45, 260), "score": Score(), "u": best, "on": on, "side": side, "slip": 0.0, "p": p, "ends": ends,
            "ladder": rung & post(1, 1), "short": rung & post(1, -1) & (step < 2), "mid": rung & post(-1, 1) & (step < 4),
            "step": step, "level": 0.0, "goal": 0, "rest": 0.0, "quiet": 0.0, "gulps": [], "crawl": 0.0,
            "tongue": 0.0, "open": 0.0, "long": 5.0}


def place(ends, u):
    u = float(u) % 6
    leg = int(u)
    a, b = ends[BOARD[leg]], ends[BOARD[leg + 1]]
    return a + (b - a) * (u - leg)


def strike(f, rgb, s, score, beats, alive):
    """The first drop: a thick solid body shoots out of the red mouth, down the post and round the floor."""
    c, h, ear = f.colour, s["hero"], score.ear
    t = score.since % 16
    if h.note:
        s["gulps"] = s["gulps"][-5:] + [0.0]
    s["gulps"] = [g + beats * 1.6 for g in s["gulps"] if g < 6]
    s["crawl"] = 0.0
    u = s["strike"]
    nose = 1.15 + 3.9 * np.clip((t - 0.15) / 2.6, 0, 1) if t > 0.15 else 1.15 * np.clip((t + 0.05) / 0.2, 0, 1)
    tail = 5.2 * np.clip((t - 12.5) / 3.3, 0, 1) ** 1.3          # then all of it slips away along the floor
    body = s["struck"] & (u < nose) & (u >= tail)
    swell = np.zeros(len(u), np.float32)
    for g in s["gulps"]:
        swell = np.maximum(swell, np.clip(1.6 - np.abs(u - g) / 0.15, 0, 1) * (1 - g / 7))
    hit = np.exp(-t / 1.2)
    glow = 0.62 + 0.15 * ear.thump + 0.20 * h.level + 0.3 * hit
    tint = swell[:, None]
    rgb += (c["green"] * (1 - tint) + c["lime"] * tint) * (body * (glow + 0.35 * swell))[:, None] * alive
    tip = s["struck"] & (np.abs(u - nose) < 0.10) & (nose < 5)
    rgb[tip] = c["cream"] * alive
    # the counter goes down with it, a new one every eight beats
    q = 5 * ((score.since % 8) / 7) ** 1.35
    if q < 5 and q > tail:
        ball = body & (np.abs(u - q) < 0.13)
        rgb[ball] = c["cream"] * 1.1 * alive
    # and the open mouth on the last square, all round the corner
    jaw = np.linalg.norm(s["p"] - s["ends"][7], axis=1) < 0.42 + 0.30 * max(hit, 0.5 * ear.thump)
    rgb[jaw] = c["mouth"] * (0.8 + 0.3 * ear.thump) * alive


def climb(f, rgb, s, score, beats, alive):
    """The second drop: rungs up all four posts, counters racing up them and the snake, red, going round the roof."""
    c, h, ear = f.colour, s["hero"], score.ear
    s["lap"] = 0.0 if score.since < 0.05 else s["lap"] + beats * (0.22 + 0.30 * h.level)
    s["crawl"] = 0.0
    step = s["step"]
    built = SQUARES * np.clip(0.35 + score.since / 0.8, 0, 1)     # they shoot up on the hit
    rgb += (c["brown"] * 1.15 + 0.10) * (s["bars"] * (step < built) * (0.62 + 0.38 * ear.thump) * alive)[:, None]
    # two beats to the top, each post half a beat after the last, and a square at a time
    q = (score.since / 2 - s["turn"] / 4) % 1.0 * (SQUARES + 1)
    at = np.floor(q) + np.clip((q % 1) * 2.5, 0, 1)
    gap = step - at
    block = s["posts"] & (np.abs(gap) < 0.62)
    trail = s["bars"] * np.clip(1 + gap / 3.5, 0, 1) * (gap < 0)
    rgb += c["cream"] * (0.75 * trail * alive)[:, None]
    rgb[block] = c["cream"] * 1.1 * alive
    back = (s["lap"] - s["ring"]) % 4                              # edges behind the nose
    body = s["roof"] & (back < 1.7)
    rgb[body] = c["mouth"] * ((0.95 - 0.25 * back[body] + 0.25 * h.level) * alive)[:, None]
    nose = s["roof"] & (back < 0.16)
    rgb[nose] = (c["mouth"] * 0.4 + c["cream"] * 0.7) * alive


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    score = s["score"].follow(f, h)
    ear, beats = score.ear, f.dt / score.span
    alive, storm = min(1.0, 3 * f.energy), score.storm
    playing = storm > 0.5 and score.drops > 0
    part = chapter(f, score)
    hunt = playing and score.scene % 2 == 1  # turn about
    if f.discontinuity:
        s["gulps"].clear()
        s.update(level=0.0, goal=0, quiet=0.0, crawl=0.0)
    if score.drop:
        s.update(open=1.0, crawl=0.0)
    s["open"] *= np.exp(-beats / 5)
    s["rest"] += beats
    if playing and not hunt:
        (climb if part % 2 == 0 else strike)(f, rgb, s, score, beats, alive)
        return
    # --- the climb: a square for a bass note, no more than one a bar
    if playing:
        s["quiet"], s["level"], s["goal"] = 0.0, 0.0, 0
    else:
        s["quiet"] += beats
        cap = min(8, 2 + 2 * int(s["quiet"] // 32))
        if score.togo < 32:
            cap = 8
        if (h.note or ear.beat) and s["rest"] > 3.5 and s["goal"] < cap:
            s["goal"], s["rest"] = s["goal"] + 1, 0.0
        s["level"] += np.clip(s["goal"] - s["level"], -beats, 1.6 * beats)
    # --- the snake
    if hunt:
        s["crawl"] += beats * (0.22 + 0.22 * h.level)
    else:
        near = np.round(s["crawl"] / 6) * 6
        s["crawl"] += np.clip(near - s["crawl"], -0.5 * beats, 0.5 * beats)
    long = 2.6 if hunt else 5.0
    s["long"] += np.clip(long - s["long"], -0.9 * beats, 0.9 * beats)
    back = (s["u"] + s["crawl"]) % 6  # edges behind the head
    body = s["on"] & (back < s["long"])
    if h.note:
        s["gulps"] = s["gulps"][-5:] + [0.0]
    s["gulps"] = [g + beats * 1.6 for g in s["gulps"] if g < 6]
    swell = np.zeros(len(back), np.float32)
    for g in s["gulps"]:
        swell = np.maximum(swell, np.clip(1.6 - np.abs(back - g) / 0.16, 0, 1) * (1 - g / 7))
    awake = storm if score.drops else 0.0
    # a zigzag, four bends to an edge. Asleep it lies still, awake it slithers along itself
    s["slip"] += beats * awake * (0.25 + 0.75 * h.level) * (1.6 if hunt else 1.0)
    wave = np.abs((back * 4.0 - s["slip"]) % 1.0 - 0.5) * 4 - 1
    zig = np.abs(s["side"] - wave) < 0.62 + 0.9 * awake      # solid once it's awake
    skin = zig * (0.05 + 0.50 * awake + 0.35 * h.level * awake) + swell * (0.25 * zig + 0.75 * awake * zig + 0.12 * awake)
    taper = np.clip((s["long"] - back) * 1.4, 0.25, 1)
    tint = np.clip(swell + 0.4 * h.pitch * awake, 0, 1)[:, None]
    scales = c["green"] if part % 2 else c["mouth"]
    rgb += (scales * (1 - tint) + c["lime"] * tint) * (skin * body * taper * alive)[:, None]
    # --- the ladders
    lit = s["ladder"] & (s["step"] < min(9, 2 + s["goal"] if not playing else 9))
    under = np.exp(-np.abs(s["step"] - 0.5 - s["level"]) / 0.8) * (not playing)
    wood = (0.42 - 0.27 * hunt) * lit + 0.6 * lit * under + 0.22 * (s["short"] | s["mid"]) * (1 - 0.5 * storm)
    rgb += c["brown"] * (wood * alive * (1 - body * 0.8 * hunt) * (0.75 + 0.25 * ear.thump))[:, None]
    rgb *= score.light
    # --- the head: a solid block with a red mouth that opens towards the counter
    front = (back + 0.5) % 6 - 0.5  # below 0 is in front of the nose
    if ear.snap:
        s["tongue"] = 1.0
    s["tongue"] *= np.exp(-beats / 0.5)
    face = s["on"] & (front > -0.02) & (front < 0.24)
    gape = 0.05 + 0.20 * max(s["open"], 0.6 * ear.thump * awake)
    mouth = s["on"] & (front > -gape) & (front < gape * 0.6)
    lick = s["on"] & (front < 0) & (front > -0.34 * s["tongue"]) & ~zig
    show = alive * max(score.light, 0.5 * score.hero_light)
    rgb[face] = scales * (0.15 + 0.6 * max(awake, s["goal"] >= 6) + 0.25 * h.level * awake) * show
    if awake > 0.05 or s["goal"] >= 6:
        rgb[mouth | lick] = c["mouth"] * show
    # --- the counters
    if playing:
        lap = 12.0
        many = 3 if hunt else 1 + min(1, score.scene % 4)
        spots = []
        for i in range(many):
            q = (score.since + i * lap / many) % lap
            if q < 7:
                spots.append((5 * (q / 7) ** 1.35, i))
            else:  # up the ladder, two squares a beat
                n = (q - 7) * 2
                spots.append((5 + (np.floor(n) + np.clip((n % 1) * 2.5, 0, 1)) / 10, i))
    else:
        wobble = 0.012 * np.sin(2.2 * s["quiet"]) * (s["goal"] >= 8)
        spots = [(5 + (s["level"] + 0.5) / SQUARES + wobble, 0)]
    for u, i in spots:
        gone = float((u + s["crawl"]) % 6)
        eaten = hunt and gone < s["long"]
        if eaten:
            bulge = s["on"] & (np.abs(back - gone) < 0.20)
            rgb[bulge] = c["lime"] * alive
            continue
        off = s["p"] - place(s["ends"], u)
        d = np.sqrt(np.einsum("ij,ij->i", off, off))
        block = np.clip((0.23 - d) * 40, 0, 1)
        tone = c["cream"] if i % 2 == 0 else c["mouth"] * 0.7 + c["cream"] * 0.3
        if playing and u < 5:  # a streak behind it down the snake's back
            gap = u - s["u"]
            tail = s["on"] * (gap > 0) * np.clip(1 - gap / 0.9, 0, 1) ** 1.5
            rgb += tone * (0.7 * tail * alive)[:, None]
        keep = (1 - block)[:, None]
        rgb *= keep
        rgb += tone * (block * 1.1 * alive * score.hero_light)[:, None]
