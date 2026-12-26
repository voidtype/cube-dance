"""The board game, played on the frame. A cream counter climbs brown rungs up one post, two squares, four
squares, almost to the roof, where a green zigzag snake that hasn't moved all game lies with its head on the
last one. At the drop the mouth opens red and the counter goes down the whole winding snake, over the roof,
down the back and along the floor to square one, again and again. The bass is the snake: every growl swells
its body. For the second drop the snake leaves its square and hunts, and swallowed counters travel through
it as bulges and drop out of the tail."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Snakes & Ladders", "artist": "Calyx & TeeBee", "bpm": 172.0, "seconds": 302}
SWATCHES = {"cream": "#ffe2b0", "green": "#00d828", "lime": "#a8ff00", "brown": "#a83c08", "mouth": "#ff0a18"}
BOARD = (7, 3, 2, 0, 1, 5, 7)  # the snake from its head down to the floor, then the ladder back up to the head
SQUARES = 9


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
    return {"hero": Hero("bass", 45, 260), "score": Score(), "u": best, "on": on, "side": side, "slip": 0.0, "p": p, "ends": ends,
            "ladder": rung & post(1, 1), "short": rung & post(1, -1) & (step < 2), "mid": rung & post(-1, 1) & (step < 4),
            "step": step, "level": 0.0, "goal": 0, "rest": 0.0, "quiet": 0.0, "gulps": [], "crawl": 0.0,
            "tongue": 0.0, "open": 0.0, "long": 5.0}


def place(ends, u):
    u = float(u) % 6
    leg = int(u)
    a, b = ends[BOARD[leg]], ends[BOARD[leg + 1]]
    return a + (b - a) * (u - leg)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    score = s["score"].follow(f, h)
    ear, beats = score.ear, f.dt / score.span
    alive, storm = min(1.0, 3 * f.energy), score.storm
    playing = storm > 0.5 and score.drops > 0
    hunt = playing and (score.drops + score.scene) % 2 == 0  # turn about, and the second drop starts with it
    if f.discontinuity:
        s["gulps"].clear()
        s.update(level=0.0, goal=0, quiet=0.0, crawl=0.0)
    if score.drop:
        s.update(open=1.0, crawl=0.0)
    s["open"] *= np.exp(-beats / 5)
    s["rest"] += beats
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
    zig = np.abs(s["side"] - wave) < 0.62 + 0.22 * awake
    skin = zig * (0.17 + 0.33 * awake + 0.40 * h.level * (0.3 + 0.7 * awake)) + 0.07 * awake + swell * (0.25 * zig + 0.75 * awake * zig + 0.12 * awake)
    taper = np.clip((s["long"] - back) * 1.4, 0.25, 1)
    tint = np.clip(swell + 0.4 * h.pitch * awake, 0, 1)[:, None]
    rgb += (c["green"] * (1 - tint) + c["lime"] * tint) * (skin * body * taper * alive)[:, None]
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
    rgb[face] = c["green"] * (0.75 + 0.25 * h.level) * show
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
