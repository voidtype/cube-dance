"""An arcade joystick seen from above. One fat cherry ball rides the front of the frame and every
light on the side it's shoved towards leans with it, cut off dead straight behind the ball. Reaching
a corner clicks the switch there: the whole corner snaps cream and a cream square opens out of it.
Snares bash the row of yellow fire buttons along the bottom rail, and the vocal lights them one by
one. With no beat it's attract mode: the stick rolls slowly round the front and the buttons blink
in turn. The drop is pure waggle, hard left, hard right on every beat, until the switches throw
electric blue sparks along the rails. The next one plays quarter circles, and the last does both."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Rock Your Body Rock - Mat Zo Remix", "artist": "Ferry Corsten, Mat Zo", "bpm": 127.97, "seconds": 217}
SWATCHES = {"cherry": "#ff0526", "cream": "#ffe2ac", "fire": "#ffc400", "spark": "#2f9dff"}
SPARKS = 28


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    clicks = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            clicks[sx, sy] = np.maximum(np.abs(g.x - sx), np.abs(g.y - sy)).astype(np.float32)
    seat = np.floor((g.x + 0.75) / 0.25)
    button = np.where((np.abs(g.x) < 0.75) & (np.abs((g.x + 0.75) / 0.25 - seat - 0.5) < 0.36), seat, -1).astype(int)
    return {"hero": Hero("voice"), "score": Score(), "at": g, "p": p, "clicks": clicks,
            "button": button, "row": (g.y < -0.8), "shade": np.where(g.z > 0.6, 1.0, 0.6).astype(np.float32),
            "x": 0.0, "y": 0.0, "goal": (0.0, 0.0), "clicked": [], "lit": np.zeros(6), "bash": 0.0,
            "near": 0.0, "roll": 0.0, "next": 0, "play": 0.0,
            "at_s": np.zeros((SPARKS, 2)), "go_s": np.zeros((SPARKS, 2)), "age_s": np.full(SPARKS, 9.0), "slot": 0,
            "rng": cube.rng, "shove": 0.0,
            "xs": g.x.astype(np.float32), "ys": g.y.astype(np.float32)}


def moves(n, act, storm):
    """Where the stick is shoved on beat n."""
    if storm and act % 3 == 1:  # waggle
        return (-1 if n % 2 else 1), (1 if n // 4 % 2 else -1)
    if storm and act % 3 == 2:  # quarter circles, down first
        return ((-1, -1), (1, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))[n % 8]
    if storm:  # both at once: the diagonals
        return ((-1, -1), (1, 1), (-1, 1), (1, -1))[n % 4]
    return ((-1, 1), (-1, 1), (1, -1), (1, -1), (1, 1), (1, 1), (-1, -1), (-1, -1))[n % 8]


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["clicked"].clear()
        st["age_s"][:] = 9
        st["lit"][:] = 0
        st.update(bash=0.0, play=0.0, shove=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5 and s.since < 160
    playing = s.drive > 0.45
    st["play"] += (float(playing) - st["play"]) * (1 - np.exp(-beats / 1.0))
    play = st["play"]
    st["bash"] *= np.exp(-beats / 0.45)
    st["shove"] *= np.exp(-beats / 0.6)
    st["lit"] *= np.exp(-beats / 0.8)
    st["roll"] += beats / 16
    build = float(np.clip(1 - s.togo / 8, 0, 1))

    if playing and ear.beat:
        old = st["goal"]
        st["goal"] = new = moves(ear.beats, s.drops, storm)
        st["shove"] = 1.0
        if new != old or s.drop:
            st["clicked"].append([new, 0.0])
            del st["clicked"][:-3]
            if storm:
                many = 7
                k = (st["slot"] + np.arange(many)) % SPARKS
                st["slot"] = int((st["slot"] + many) % SPARKS)
                st["at_s"][k] = new
                out = st["rng"].random(many) * 0.75 + 0.35
                level = np.arange(many) % 2 == 0
                st["go_s"][k] = np.stack((-new[0] * out * level, -new[1] * out * ~level), 1)
                st["age_s"][k] = 0
    # The stick springs over fast and stops dead. With no beat it rolls slowly round the front.
    if playing:
        gx, gy = st["goal"]
        gx, gy = gx * (1 - 0.7 * build), gy * (1 - 0.7 * build)
        quick = 1 - np.exp(-beats / 0.10)
    else:
        a = TAU * st["roll"]
        big = max(abs(np.cos(a)), abs(np.sin(a)))
        gx, gy = np.sin(a) / big, np.cos(a) / big
        quick = 1 - np.exp(-beats / 0.4)
    st["x"] += (gx - st["x"]) * quick
    st["y"] += (gy - st["y"]) * quick
    x, y = st["x"], st["y"]

    # Everything on the shoved side leans, with a straight edge right across the cube
    push = (g.x * x + g.y * y) / max(0.3, np.hypot(x, y))
    cut = (0.30 if storm else 0.52) - 0.15 * ear.rumble + 0.5 * build
    lean = np.clip((push - cut) * 25, 0, 1)
    depth = np.clip((push - cut) / 0.9, 0, 1)
    glow = (0.24 + 0.22 * st["shove"] + 0.22 * depth) * (1.45 if storm else 0.85)
    rgb += (lean * glow * st["shade"] * alive * (0.6 + 0.4 * play) * (1 - 0.7 * build))[:, None].astype(np.float32) * c["cherry"]

    # The fire buttons
    b = st["button"]
    if ear.snap:
        st["bash"] = 1.0
    if h.note:
        st["next"] = (st["next"] + 1 + (h.pitch > 0.5)) % 6
        st["lit"][st["next"]] = 1.0
    if not playing and ear.beat:
        st["lit"][int(ear.beats) % 6] = max(st["lit"][int(ear.beats) % 6], 0.8)
    row = st["row"] & (b >= 0)
    keys = 0.16 + 0.75 * st["lit"]
    odd = np.arange(6) % 2 == ear.beats % 2
    keys = np.maximum(keys, st["bash"] * play * (0.35 + 0.65 * odd))
    keys = np.append(keys, 0.0)  # what's between the buttons
    face = keys[b] * row * st["shade"]
    if storm:  # the drop is a two-player cabinet: the same row along the top
        face = np.maximum(face, keys[b] * (g.y > 0.8) * st["bash"] * st["shade"])
    rgb += (face * alive * (1 - 0.6 * build))[:, None].astype(np.float32) * c["fire"]

    # Switches: the corner snaps cream and a square runs out of it
    for item in st["clicked"]:
        item[1] += beats
        where, age = item
        if age > 1.6:
            continue
        gap = st["clicks"][where]
        snap = (gap < 0.30) * np.exp(-age / 0.45) * 1.1
        ring = (np.abs(gap - 0.25 - 1.5 * age) < 0.10) * max(0.0, 1 - age / 1.2) * (1.0 if storm else 0.7)
        k = np.maximum(snap, ring) * st["shade"] * alive
        np.maximum(rgb, np.minimum(k, 1)[:, None].astype(np.float32) * c["cream"], out=rgb)

    # Sparks off the switches, along the rails and up the posts
    st["age_s"] += beats
    st["at_s"] += st["go_s"] * beats * 1.6
    live = np.flatnonzero(st["age_s"] < 1.3)
    if len(live):
        far = np.maximum(np.abs(np.subtract.outer(st["xs"], st["at_s"][live, 0].astype(np.float32))),
                         np.abs(np.subtract.outer(st["ys"], st["at_s"][live, 1].astype(np.float32))))
        spark = ((far < 0.11) * np.clip(1.5 - st["age_s"][live], 0, 1).astype(np.float32)).max(axis=1) * st["shade"] * alive
        np.maximum(rgb, spark[:, None].astype(np.float32) * c["spark"], out=rgb)
    rgb *= s.light

    # The ball itself, on top of everything, squashed a little by each shove
    gap = np.sqrt((g.x - x) ** 2 + (g.y - y) ** 2 + (0.8 * (g.z - 1)) ** 2)
    r = 0.50 + 0.10 * st["shove"] + 0.10 * h.level
    body = np.clip((r - gap) * 18, 0, 1)
    shine = np.sqrt((g.x - x * 0.92) ** 2 + (g.y - y * 0.92 - 0.06) ** 2 + (g.z - 1) ** 2) < 0.17
    k = max(s.hero_light, 0.0) * alive
    rgb *= (1 - body * k)[:, None].astype(np.float32)
    rgb += (body * k)[:, None].astype(np.float32) * c["cherry"]
    np.maximum(rgb, (shine * k * 0.9)[:, None].astype(np.float32) * c["cream"], out=rgb)
