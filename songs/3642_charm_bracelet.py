"""A charm bracelet on a dressing table. One gold chain sags along the top front edge and things are hooked on it with
a click: a silver key, a coral shell, a lilac thimble, a pearl, a rose stone. Each hangs on its own thread and swings
at its own pace, down the front posts and along the floor edge. The drop is the clasp: gold runs down both posts, meets
at the bottom and is a closed ring of links facing the crowd. The charms fly out onto it and go round one step for every
organ stab, and each clap flings them back into the cube and home again. In the second drop a second bracelet turns
the other way behind it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Little Things x Gypsy Woman (L BEATS MASHUP)", "artist": "Jorja Smith", "bpm": 127, "seconds": 130}
SWATCHES = {"gold": "#ffa81c", "silver": "#dfeaff", "coral": "#ff4b3a", "lilac": "#9a5cff", "pearl": "#ffe9cf",
            "rose": "#ff2f86"}

KINDS = ("silver", "coral", "lilac", "pearl", "rose", "coral", "lilac")
HANG_X = np.array([-1.15, 0.72, -0.62, 1.15, 0.05, 1.15, -1.15])
THREAD = np.array([0.85, 2.27, 2.27, 1.25, 2.27, 0.45, 1.75])
PACE = np.array([0.50, 0.25, 0.29, 0.40, 0.23, 0.62, 0.34])  # swings per beat: the short ones are quick
SIZE = np.array([0.30, 0.36, 0.30, 0.25, 0.30, 0.26, 0.26])


def setup(cube):
    g = Place(cube)
    x, y, z = np.array(cube.xyz, np.float32).T
    # How far round a square facing the crowd each light is: 0-1 floor, 1-2 right post, 2-3 top, 3-4 left post
    side = np.where(np.abs(y) >= np.abs(x), np.where(y < 0, 0, 2), np.where(x > 0, 1, 3))
    a = np.choose(side, (x, y, -x, -y)) / 2.7 + 0.5
    rim = np.maximum(np.abs(x), np.abs(y))
    return {"hero": Hero("stab"), "score": Score(), "at": g, "x": x, "y": y, "z": z,
            "q": (side + np.clip(a, 0, 0.9999)).astype(np.float32), "rim": rim,
            "ring": rim > 0.95, "face": z > 0.93, "far": z < -0.93,
            "swing": np.zeros(7), "push": np.zeros(7), "roll": 0.0, "to": 0.0, "way": 1, "worn": 0.0, "close": 0.0,
            "fling": 9.0, "hooked": 0.0, "stab": 0.0, "slam": 0.0}


def on_square(q):
    """Points on the front square, in metres."""
    q = np.asarray(q) % 4
    k, a = q.astype(int), (q % 1 * 2 - 1) * 1.15
    one = np.full_like(a, 1.15)
    return np.choose(k, (a, one, -a, -one)), np.choose(k, (-one, a, one, -a))


def links(q, rim, roll):
    """Chain: a fat link, then one seen from its edge, and so on."""
    n = q * 6 - float(roll) * 6
    whole = np.floor(n)
    part, odd = n - whole, whole % 2 > 0.5
    return np.where(odd, (part < 0.86) * (rim > 1.22) * 0.75, (part > 0.10) * (part < 0.90) * 1.0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, q, rim = st["x"], st["y"], st["z"], st["q"], st["rim"]
    if f.discontinuity:
        st["swing"][:] = st["push"][:] = 0
        st["fling"], st["worn"], st["close"] = 9.0, 0.0, 0.0
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip((s.togo - 0.5) / 4, 0.25, 1)) if s.togo < 90 else 1.0

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    closed = s.storm > 0.7
    st["slam"] = 1.0 if s.drop else st["slam"] * np.exp(-beats / 4)
    ease("worn", float(closed), 0.45, 2.0)
    st["close"] = min(1.0, st["close"] + beats / 1.5) if closed else max(0.0, st["close"] - beats / 4)
    st["hooked"] = 7.0 if s.drops or s.drive < 0.5 else max(st["hooked"], min(7.0, 1 + s.opened / 3))
    st["way"] = -1 if s.scene % 2 else 1
    st["fling"] += beats
    st["stab"] *= np.exp(-beats / 0.4)
    if h.note or s.drop:
        st["stab"] = 1.0
        st["to"] += st["way"] * (1 / 3 if closed else 1 / 12)  # one step round for each stab
        n = int(round(st["to"] * 12)) % 7
        st["push"][n] += 1.5 * (1 if st["swing"][n] >= 0 else -1)
    if ear.beat:
        st["push"] += (0.7 if s.drive > 0.5 else 0.25) * np.where(st["push"] >= 0, 1, -1)
    if ear.snap and closed and st["fling"] > 1.2:
        st["fling"] = 0.0
    st["roll"] += (st["to"] - st["roll"]) * (1 - np.exp(-beats / 0.12))

    # Each charm is a pendulum of its own length
    w = 2 * np.pi * PACE
    st["push"] += (-w * w * st["swing"] - 0.22 * st["push"]) * beats
    np.clip(st["push"], -1.6, 1.6, out=st["push"])
    st["swing"] = np.clip(st["swing"] + st["push"] * beats, -0.5, 0.5)
    turn = st["swing"] * np.minimum(1, 0.9 / THREAD)
    hang_x, hang_y = HANG_X + THREAD * np.sin(turn), 1.15 - THREAD * np.cos(turn)
    ring_x, ring_y = on_square(np.arange(7) * 4 / 7 + st["roll"])
    m = st["worn"]
    at_x, at_y = hang_x + (ring_x - hang_x) * m, hang_y + (ring_y - hang_y) * m
    out = np.sin(np.pi * min(1.0, st["fling"] / 1.0)) * m  # back into the cube on the clap, and home
    at_z = 1.15 - 2.2 * out * (np.arange(7) % 2 == (s.scene % 2))
    swell = 1 + 0.35 * ear.thump * s.drive + 0.35 * st["slam"]

    # The chain. Sagging along the top, or closed round the wrist
    glow = alive * (0.50 + 0.25 * ear.thump + 0.35 * st["stab"]) * hold
    gold = np.zeros(f.cube.n, np.float32)
    sag = np.abs(y - (1.27 - 0.24 * (1 - np.square(x / 1.35)))) < 0.12
    round_ = links(q, rim, st["roll"])
    gold += st["face"] * sag * round_ * (1 - m)
    if st["close"] > 0:
        from_top = np.abs((q - 2.5 + 2) % 4 - 2) / 2  # 0 at the middle of the top, 1 at the bottom: where it meets
        shut = from_top < st["close"] * 1.02
        gold = np.maximum(gold, st["face"] * st["ring"] * shut * round_ * m)
        if s.drops >= 2:
            gold = np.maximum(gold, st["far"] * st["ring"] * shut * links(q, rim, -st["roll"]) * m * 0.8)
    gold *= glow

    # The table: the bass comes along the floor from the front, a mirror's edge lights up on the kick
    deep = (1.35 - z) / 2.7
    table = (y < -0.95) * ~st["face"] * (deep < 0.15 + 0.85 * ear.rumble) * s.drive * 0.55 * hold
    mirror = st["far"] * st["ring"] * (np.abs(q % 1 - 0.5) < 0.5 * ear.thump) * s.drive * 0.6 * hold * (s.drops < 2 or m < 0.5)

    # The charms, each clear of the chain by a dark edge
    clear = np.ones(f.cube.n, np.float32)
    bodies = np.zeros((f.cube.n, 7), np.float32)
    for k in range(7):
        there = float(np.clip(st["hooked"] - k, 0, 1))
        if there <= 0:
            continue
        r = float(SIZE[k] * swell * (0.5 + 0.5 * there) * (1 + 0.25 * m)) * 1.15
        dx, dy, dz = x - float(at_x[k]), y - float(at_y[k]), z - float(at_z[k])
        if k == 0:  # the key: a tall shaft with teeth
            d = np.maximum(np.maximum(np.abs(dx) - float(0.2 * swell), np.abs(dy) - 1.3 * r), np.abs(dz) - 0.3)
            solid, around = d < 0, d < 0.09
            mark = (dy > 0) | (dy % 0.18 < 0.10)
        else:
            d = dx * dx + dy * dy + dz * dz
            solid, around = d < r * r, d < (r + 0.09) ** 2
            if KINDS[k] == "coral":  # a shell has ribs, a thimble has bands, stones are plain
                mark = (np.abs(dx) + 0.4 * np.abs(dy)) % 0.16 < 0.11
            elif KINDS[k] == "lilac":
                mark = (dy + 0.3 * dx) % 0.2 < 0.13
            else:
                mark = True
        clear[around] = 0
        bodies[:, k] = (solid & mark) * float(alive * there * (0.65 + 0.35 * ear.crack))
        if m < 0.9 and THREAD[k] < 2:  # its thread, down the post
            thread = st["face"] * (np.abs(x - float(HANG_X[k]) - (1.15 - y) * float(np.sin(turn[k]))) < 0.05) * (y > float(at_y[k]))
            gold = np.maximum(gold, thread * 0.4 * (1 - m) * alive * there)

    layers = np.stack((gold * clear, table * clear * alive, mirror * clear * alive), axis=1).astype(np.float32) * s.light
    rgb += layers @ np.stack((c["gold"], c["rose"], c["lilac"])).astype(np.float32)
    light = bodies @ np.stack([c[k] for k in KINDS]).astype(np.float32)
    rgb += np.minimum(light, 1) * (s.hero_light * max(hold, 0.4))
