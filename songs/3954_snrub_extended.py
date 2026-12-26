"""The boss in a false moustache. A stooped man in a mint suit with a jaundiced head hangs over the front of
the cube, up one post and along the top. Every chopped word flips him to the other side, and his moustache, two
black slabs with a plum rim, follows a beat late and lands on his forehead, his knee or his chest. At the drop
the glue gives out: the moustache humps off round the frame like a hairy caterpillar and he runs after it.
At the second drop it has split in two halves that crawl opposite ways, and each word turns him round again.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Snrub Extended", "artist": "Dankmus.", "bpm": 115.0, "seconds": 176}
SWATCHES = {"jaundice": "#ffc800", "mint": "#1eff8c", "suit": "#0b9c58", "plum": "#d01078", "tooth": "#fff6c0"}
WRONG = (1.52, 1.22, 0.42, 1.62, 0.78)  # face, forehead, knee, chin, chest


def setup(cube):
    x, y, z = (cube.xyz / 1.35).T
    rise, over = (y + 1) / 2, (x + 1) / 2
    ring = np.where(np.abs(x) >= np.abs(y), np.where(x < 0, rise, 3 - rise), np.where(y > 0, 1 + over, 4 - over))
    front, back = z > 0.72, z < -0.72
    left = np.where(ring > 3, ring - 4, ring)          # 0 at his foot, 1 at the shoulder, 2 the far top corner
    right = np.where(ring > 3, 3 - ring, 3 - ring)
    return {"voice": Hero("voice", 250, 1400), "score": Score(), "ring": ring.astype(np.float32),
            "man": (left.astype(np.float32), right.astype(np.float32)),
            "face": (front | back), "front": front, "back": back, "rail": ~(front | back),
            "deep": (np.maximum(np.abs(x), np.abs(y)) - 0.86).astype(np.float32) * 7,
            "z01": ((1 - z) / 2).astype(np.float32), "top": y > 0, "x": x,
            "side": 0, "glue": 0, "late": 9.0, "wrong": 0, "gap": 9.0, "crawl": 0.0, "stomp": 0.0, "clap": 0.0, "say": 0.0}


def paint(rgb, mask, col):
    rgb *= (1 - mask)[:, None]
    rgb += mask[:, None] * col


def between(v, a, b):
    return ((v > a) & (v < b)).astype(np.float32)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["voice"]
    s = q["score"].follow(f, h)
    e, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(late=9.0, gap=9.0, stomp=0.0, clap=0.0)
    q["gap"] += beats
    q["late"] += beats
    q["stomp"] = 1.0 if e.kick else q["stomp"] * np.exp(-beats / 0.45)
    q["clap"] = 1.0 if e.snap else q["clap"] * np.exp(-beats / 0.4)
    q["say"] = 1.0 if h.note else q["say"] * np.exp(-beats / 0.6)
    chase = s.storm > 0.6 and s.drops > 0
    flip = h.note and q["gap"] > (0.9 if chase else 0.45)
    if flip:
        q["side"] ^= 1
        q["gap"] = 0.0
        if q["late"] > 1:
            q["late"] = 0.0
    if q["late"] >= 1 and q["glue"] != q["side"] and not chase:
        q["glue"] = q["side"]
        q["wrong"] = (q["wrong"] + 1) % len(WRONG)
    loud = max(s.drive, s.storm)
    alive = min(1.0, 4 * f.energy)

    # The kick stamps along the four side rails, the clap comes back along the top ones
    run = q["z01"]
    step = q["rail"] & ~q["top"]
    slap = q["rail"] & q["top"]
    kick, clap = q["stomp"], q["clap"]
    m = step * (run < 0.25 + 0.75 * kick) * kick * (0.35 + 0.65 * loud)
    paint(rgb, m.astype(np.float32), c["mint"])
    m = slap * (np.abs(run - 0.5) < 0.5 * clap) * clap * (0.3 + 0.7 * loud)
    paint(rgb, m.astype(np.float32), c["jaundice"])

    if chase:
        # Caterpillar steps: it bunches up, then reaches
        q["crawl"] += beats * 0.5
        beat = q["crawl"] * 2
        whole = np.floor(beat)
        part = beat - whole
        go = part * part * (3 - 2 * part)
        nose = 0.5 * (whole + go)
        length = 0.75 + 0.5 * np.sin(np.pi * part)
        ring = np.where(q["back"], q["ring"] + 2, q["ring"])
        if s.drops % 2 == 0:
            # both halves of it, leaving in opposite directions, and he can't decide
            worms = ((nose - ring) % 4, (nose + ring + 1) % 4)
            length *= 0.8
            v = np.where(q["back"], q["man"][1 - q["side"]], q["man"][q["side"]])
        else:
            worms = ((nose - ring) % 4,)
            v = 2.0 - (nose - 1.55 - ring) % 4   # his head leads, the shoes follow
        man = q["face"]
        lean = 0.12 * kick
        paint(rgb, man * between(v, 0.35 - lean, 1.36), c["mint"] * (0.55 + 0.45 * kick))
        paint(rgb, man * between(v, 0.12 - lean, 0.27 - lean), c["jaundice"])
        paint(rgb, man * between(v, 1.45, 1.95 + 0.12 * h.level), c["jaundice"] * (0.75 + 0.25 * h.level) + 0.25 * q["say"] * c["tooth"])
        for w in worms:
            body = man * (w < length)
            paint(rgb, (man * ((w < length + 0.10) | (w > 3.9))).astype(np.float32), np.zeros(3, np.float32))
            hair = ((w / length * 5 + 0.12 * q["deep"]) % 1 < 0.58)
            hump = 0.55 + 0.45 * np.sin(np.pi * part)
            paint(rgb, (body * hair).astype(np.float32), c["plum"] * hump)
            paint(rgb, (man * (w < 0.10)).astype(np.float32), c["tooth"])
    else:
        side = q["side"]
        v = q["man"][side]
        where = q["front"] | (q["back"] & (s.opened >= 32 and s.drive > 0.3))
        deep = q["deep"]
        glow = 0.25 + 0.75 * alive
        bob = 0.10 * kick
        # suit, shoe, collar gap, head, and a yellow hand waving on the far post
        paint(rgb, where * between(v, 0.02, 1.26 - bob), c["mint"] * (0.42 + 0.35 * kick) * glow)
        paint(rgb, where * between(v, -0.36 - 0.35 * kick, -0.03), c["suit"] * glow)
        jaw = 1.70 + 0.22 * h.level
        paint(rgb, where * between(v, 1.33 - bob, jaw - bob), c["jaundice"] * (0.55 + 0.45 * h.level) * glow)
        wave = 2.3 + 0.45 * (1 - h.pitch)
        paint(rgb, where * between(v, wave, wave + 0.24), c["jaundice"] * (0.3 + 0.7 * h.level) * glow)
        # the moustache, still on the side he has just left
        if s.opened >= 8 or s.calm > 16:
            w = q["man"][q["glue"]] - WRONG[q["wrong"]]
            upside = -1 if q["wrong"] % 2 else 1
            land = np.exp(-max(0.0, q["late"] - 1) * 4)
            reach = 0.30 + 0.12 * land
            d = np.abs(w) + 0.05 * upside * deep
            paint(rgb, where * between(d, -1, reach + 0.09), c["plum"] * (0.8 + 0.2 * land))
            paint(rgb, where * between(d, 0.035, reach), np.zeros(3, np.float32))
    rgb *= max(s.light, 0.0)
    if not chase and s.light < 0.95:   # only his worried head is left before the drop
        v = q["man"][q["side"]]
        rgb += (q["front"] * between(v, 1.4, 1.65))[:, None] * c["jaundice"] * (0.6 * h.level * s.hero_light * (1 - s.light))
