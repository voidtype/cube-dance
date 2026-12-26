"""One jolt passes through a line of poppers. The front frame is a dancer with both arms up: the posts are
forearms, the top edge the shoulders. A yellow kink bulges out of the thin blue line of the arm and rolls
fingertip, elbow, shoulder, shoulder, elbow, fingertip, locking at every joint with a click of pale blue.
When the voice speaks the kink splits in two. Each kick is a chest pop: two hard blocks thrown from the
breastbone along the rails until they knock the posts apart, then from the waist up and down. At the drop
both waves meet head-on over the crowd. Later the dancers lock into right-angled poses, then run a train of waves."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Elektro - Outwork Mix", "artist": "Outwork/Mr. Gee", "bpm": 125.0, "seconds": 419}
SWATCHES = {"jolt": "#ffd400", "suit": "#0a28ff", "click": "#a8ecff", "hot": "#fff3b0"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    top, low = y > 0.74, y < -0.74
    q = np.where(top, 1.5 + x / 2, np.where(low, 3.5 - x / 2, np.where(x < 0, 0.5 + y / 2, 2.5 - y / 2)))
    side = np.abs(z) < 0.74
    out = (np.maximum(np.abs(x), np.abs(y)) * 1.3 - 1.15) / 0.18      # -1 the inside of the truss, 1 the outside
    joint = np.abs((q * 2 + 0.5) % 1.0 - 0.5) / 2                       # to the nearest elbow or shoulder
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube),
            "x": x, "y": y, "z": z, "q": q.astype(np.float32), "out": out.astype(np.float32), "joint": joint,
            "front": (z > 0.74).astype(np.float32), "back": (z < -0.74).astype(np.float32),
            "side": side.astype(np.float32), "rail": (np.abs(y) > 0.74).astype(np.float32),
            "post": (np.abs(x) > 0.74).astype(np.float32), "split": 0.0, "pops": [], "count": 0, "click": 0.0,
            "bass": 0.0,
            "thin": ((z > 0.74) & (out < -0.55) & (joint > 0.09)).astype(np.float32)}


def lock(beats):
    """Joints passed: a quick roll, then a dead stop. Two joints a beat."""
    u = beats * 2
    k = np.floor(u)
    r = min(1.0, (u - k) * 2.4)
    return (k + r * r * (3 - 2 * r)) / 2


def kink(s, where, way=1, arm=0.9):
    """The bulge itself, and the thin line of arm it leaves behind."""
    d = (s["q"] - where + 2) % 4 - 2
    bulge = np.exp(-np.square(d / 0.17))
    line = np.clip(1.7 - 3.2 * np.abs(s["out"] - (-0.85 + 1.8 * bulge)), 0, 1)
    core = np.clip(4.0 - np.abs(d) / 0.045, 0, 1)
    behind = -d * way
    return np.maximum(core, line * (np.abs(d) < 0.4)), line * (behind > 0) * np.clip((arm - behind) * 4, 0, 1)


def render(f, rgb):
    s, c, a, dt = f.state, f.colour, f.audio, f.dt
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, span = sc.ear, sc.span
    if f.discontinuity:
        s["pops"].clear()
    alive, storm, drive = min(1.0, 3 * f.energy), sc.storm, sc.drive
    now = ear.beats + min(1.0, max(0.0, float(a.beat)))
    front, back, side, x, y, z = s["front"], s["back"], s["side"], s["x"], s["y"], s["z"]
    scene = sc.scene % 3 if storm > 0.4 else 0

    def add(v, colour, much):
        if much > 0.004:
            v = np.asarray(v, np.float32)
            for k in range(3):
                if colour[k] > 0.01:
                    rgb[:, k] += v * float(much * colour[k])

    # The dancers' suits: one thin line, always there, so the front has a body in it
    piping = s["thin"]
    add(piping, c["suit"], alive * (0.5 + 0.2 * drive))

    # The bass flexes the side rails out from their middles
    s["bass"] += (ear.rumble - s["bass"]) * (1 - np.exp(-dt / 0.06))
    reach = float(0.05 + 0.40 * s["bass"])
    add(side * s["rail"] * (np.abs(z) < reach), c["suit"], alive * drive * (0.45 + 0.45 * storm))

    # Kicks: chest pops, sideways then up and down
    if ear.beat and drive > 0.35:
        s["count"] += 1
        s["pops"] = s["pops"][-1:] + [[0.0, s["count"] % 2, 1.0]]
    if sc.drop:
        s["pops"] = [[0.0, 1, 2.0]]
    for pop in s["pops"]:
        pop[0] += dt / span
        age, across, size = pop
        if age > 0.8 * size:
            continue
        w = float(1.08 * (1 - np.exp(-5.0 * age / size)))
        place, other, run = (np.abs(x), np.abs(y), s["rail"]) if across else (np.abs(y), np.abs(x), s["post"])
        block = (place < w) * (place > w - 0.30 * size) * run
        hit = np.clip(w * 5 - 4.2, 0, 1) * np.exp(-1.9 * max(0.0, age / size - 0.25))
        fade = np.exp(-1.1 * age / size)
        end = (place > 0.74) * (other < 0.42 * size) * hit      # what it lands on is knocked in the ribs
        where = front + back * (0.7 * storm)
        add(np.maximum(block * fade, end) * where, c["jolt"], alive * max(drive, size - 1) * (0.55 + 0.4 * storm))
        if size > 1:
            add(np.maximum(block * fade, end) * where, c["hot"], 0.4)

    # Claps: every joint clicks at once
    s["click"] = 1.0 if ear.snap and ear.beats % 2 == 0 else s["click"] * np.exp(-dt / (0.22 * span))
    joints = np.clip(3 - s["joint"] / 0.035, 0, 1)
    add(joints * (front + back), c["click"], alive * drive * s["click"] * 0.9)

    # Scene two: locked right angles, one new pose a beat
    if scene == 1:
        corner = [(-1, 1), (1, -1), (1, 1), (-1, -1)][ear.beats % 4]
        for face, flip in ((front, 1), (front, -1)):
            cx, cy = corner[0] * flip, corner[1]
            forearm = (x * cx > 0.74) * (y * cy > 0.1)
            upper = (y * cy > 0.74) * (x * cx > 0.1)
            add((forearm | upper) * face, c["suit"] if flip < 0 else c["jolt"],
                alive * storm * (0.45 + 0.5 * np.exp(-2.5 * float(a.beat))))
    rgb *= (1 - 0.35 * h.shine) * sc.light

    # The hero: the jolt
    s["split"] += ((0.42 if h.on else 0.0) - s["split"]) * (1 - np.exp(-dt / (0.10 if h.on else 0.35)))
    bars = int(ear.beats // 16)
    way = -1 if bars % 2 else 1
    if storm > 0.4:
        if scene == 2:                                       # a train of three, all rolling the same way
            u = lock(now)
            spots = [(float(way * (u + i * 4 / 3)), way) for i in range(3)]
        else:                                                # both arms at once, meeting over the crowd
            u = lock(now % 4) * 0.75
            spots = [(u, 1), (3 - u, -1)]
    else:
        u = lock(now)
        spots = [(way * u, way)]
        if s["split"] > 0.03:
            spots = [(way * u + s["split"], way), (way * u - s["split"], way)]
    beam = np.zeros_like(x)
    arm = np.zeros_like(x)
    for where, w_ in spots:
        k, line = kink(s, where, w_, 0.7 if len(spots) == 1 else 0.35)
        beam, arm = np.maximum(beam, k), np.maximum(arm, line)
    body = front + back * (0.6 * (storm > 0.4 and scene == 2))
    lit = alive * sc.hero_light
    rgb[:] *= (1 - 0.8 * beam * front)[:, None]
    add(arm * body, c["jolt"], lit * 0.55)
    add(beam * body, c["jolt"], lit * (0.95 + 0.3 * h.level))
    add(beam * body, c["hot"], lit * 0.6 * h.level)
