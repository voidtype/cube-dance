"""A sinkhole. The cube is dull ochre ground in layers, all sliding towards a hole that opens in the middle of the floor and
eats outwards, a bite on every kick, its broken rim burning bone white. When it reaches the corners the four posts and the roof
are pulled down after it like string, until there's only a black frame with one cold blue pebble still falling, and cracks
where the snare hits. Then new ground slams in, and gives way somewhere else: the ceiling, both at once so the posts tear in
half, or one side, dragging the front rails sideways. Every clear note in the music drops another pebble down the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Void", "artist": "Culprate", "bpm": 150, "seconds": 195}
SWATCHES = {"ochre": "#d97a08", "rust": "#a81e04", "bone": "#ffdca0", "pebble": "#38d8ff"}
EAT, PULL, GONE = 18, 30, 32  # beats: the floor goes, the string goes, nothing's left


def _string(a, b, c):
    """How far along the string to the hole, which is at the low end of ``a``: 0-1 floor, 1-3 posts, 3-4 roof."""
    b, c = np.abs(b), np.abs(c)
    flat = np.clip(np.minimum(np.where(b > 0.78, c, b), 0.78) / 0.78, 0, 1)
    post = (b > 0.78) & (c > 0.78)
    return np.where(post, 1 + np.clip(a + 1, 0, 2), np.where(a < 0, flat, 4 - flat)).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    down, up = _string(y, x, z), _string(-y, x, z)
    return {"hero": Hero("lead", 320, 1000), "score": Score(fade=False), "at": at,
            "strings": (down, up, np.minimum(down, up), _string(x, y, z)), "front": z > 0.75,
            "n": 0, "part": 0.0, "act": 0, "fall": 0.0, "shove": 0.0, "bite": 0.0, "crack": 0.0, "seed": 0.0,
            "slam": 0.0, "pebbles": [], "side": 1}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    x, y, front = g.x, g.y, q["front"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        q.update(n=0, part=0.0, bite=0.0, crack=0.0, shove=0.0, slam=0.0)
        q["pebbles"].clear()

    def lay(mask, colour):
        rgb[:] += np.asarray(mask, np.float32)[:, None] * colour

    if ear.beat:
        q["n"] += 1
        q["part"] = 0.0
    q["part"] = min(1.0, q["part"] + beats)
    if q["n"] >= GONE or s.drop and q["n"] > 4:  # new ground, and it gives way somewhere else
        q["n"], q["part"], q["slam"] = 0, 0.0, 1.0
        q["act"] = (q["act"] + 1) % 4
    if ear.kick:
        q["bite"] = 1.0
        q["shove"] += 0.16
    if ear.snap:
        q["crack"] = 1.0
        q["seed"] = (q["seed"] + 0.382) % 1.0
    q["bite"] *= np.exp(-dt / (0.7 * span))
    q["crack"] *= np.exp(-dt / (0.6 * span))
    q["slam"] *= np.exp(-dt / (2.5 * span))
    drive, bass = s.drive, ear.rumble
    now = q["n"] + q["part"]
    pulling = float(np.clip((now - EAT) / (PULL - EAT), 0, 1))
    # Layers slide into the hole: a shove from each kick, and faster and faster as the string goes
    move = q["shove"] * (1 - np.exp(-dt / (0.25 * span)))
    q["shove"] -= move
    q["fall"] = (q["fall"] + move + beats * (0.05 + 0.10 * drive + 0.25 * pulling**2)) % 1.0

    way = q["strings"][q["act"]]
    top = 2.0 if q["act"] == 2 else 4.0  # torn in half, the string is half as long
    gap = (0.10 + 0.85 * min(1.0, now / EAT)) * (0.35 + 0.65 * alive) + 0.22 * q["bite"] * drive
    end = top + 0.05 - (top + 0.05 - 0.9) * pulling**1.7
    # The slam: ground comes back from the far end in a beat
    come = top * (1 - min(1.0, now * 1.2)) if q["slam"] > 0.05 else 0.0
    ground = (way > max(gap, come)) & (way < end)

    layer = (way * 0.75 + q["fall"]) % 1.0
    rich = 0.32 + 0.14 * bass * drive
    glow = alive * (0.26 + 0.42 * drive + 0.25 * bass * drive + 0.35 * q["slam"])
    lay(ground & (layer < rich), c["ochre"] * glow)
    lay(ground & (layer > 0.60) & (layer < 0.80), c["rust"] * glow)
    # The broken rim, and the loose end of the string
    rim = ground & (way < max(gap, come) + 0.14 + 0.22 * q["bite"] * drive)
    tail = ground & (way > end - 0.16) & (pulling > 0)
    lay(rim, c["bone"] * (alive * (0.35 + 0.65 * q["bite"] * drive + 0.3 * q["slam"])))
    lay(tail, c["bone"] * (alive * 0.8))

    # The snare cracks what's left of the front, or the black where it was
    if q["crack"] > 0.03:
        # one long split, corner to corner at a new slant each time, with a stepped edge
        a = np.pi * (0.15 + 0.7 * q["seed"])
        off = np.sin(a) * x + np.cos(a) * y + 0.10 * np.sign(np.sin(11 * (x - y)))
        lay(front & (np.abs(off) < 0.10 + 0.16 * q["crack"]), c["bone"] * (q["crack"] * (0.25 + 0.65 * drive) * alive))

    # The pebbles, one for each clear note, always at least one
    stones = q["pebbles"]
    if (h.note or not stones) and len(stones) < (3 if pulling > 0.9 else 1) and (not stones or stones[-1][0] > 0.3):
        q["side"] = -q["side"]
        stones.append([0.0, q["side"]])
    for stone in stones:
        stone[0] += beats / (1.6 if drive > 0.4 else 4.0)
        y0 = 1.1 - 2.3 * stone[0] ** 1.7
        spot = front & (x * stone[1] > 0.72)
        body = spot & (np.abs(y - y0) < 0.17)
        trail = spot & (y > y0) & (y < y0 + 0.25 + 0.5 * stone[0])
        rgb *= 1 - 0.95 * (body | trail)[:, None]
        lay(trail, c["pebble"] * 0.28)
        lay(body, c["pebble"] * (0.8 + 0.2 * h.level) + 0.15)
    q["pebbles"] = [stone for stone in stones if stone[0] < 1.0]
