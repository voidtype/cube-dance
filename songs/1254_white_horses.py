"""White horses on the salt marsh. A tight chalk-white herd canters along the bottom edges, necks rising and dipping,
and climbs the foot of each post as it goes by. Sage reeds stand up the posts and bend with the beat. Every note of the
melody puts up one pink bird: out of the reeds, up a front post and in along the top rail.

The kick throws coral spray up the front posts, the snare claps white wing tips over the crowd. Before the drop the reeds
lie down and go dark. Drop: the flamingos go up, a sheet of hot pink peels off the floor in one piece, climbs through the
whole frame and wheels under the roof, beating its wings on the melody while the herd runs beneath. Then it breaks into
skeins flying across, then it stands on edge and wheels round like a door, then the water goes still enough to hold a second,
upside-down herd in the roof. On the second drop the sheet goes up and
turns on edge at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Camargue - Fred V & Grafix Remix", "artist": "CJ Bolland", "bpm": 174.0, "seconds": 270}
SWATCHES = {"chalk": "#fff6e6", "coral": "#ff5a3c", "sage": "#5f9e58", "pink": "#ff1f7d", "blush": "#ff86b0", "water": "#1d6f86"}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = (v.copy() for v in p.T)
    ax, az = np.maximum(np.abs(x), 1e-3), np.maximum(np.abs(z), 1e-3)
    # sides round the cube, running left to right across the front: 0 to 1 is the front, corner to corner
    lap = np.where(az >= ax, np.where(z > 0, 0.5 + 0.5 * x / az, 2.5 - 0.5 * x / az), np.where(x > 0, 1.5 - 0.5 * z / ax, 3.5 + 0.5 * z / ax)) % 4
    tall = np.zeros(cube.n, np.float32)
    drop = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        tall[run], drop[run] = cube.rng.uniform(-0.75, 0.35), cube.rng.random()
    post = (ax > 0.95) & (az > 0.95)
    front = z > 0.95
    fp = np.flatnonzero(post & front)
    ft = np.flatnonzero((y > 0.95) & front)
    # a bird's way: up a front post, then in along the top rail to the middle
    way = np.where(y < 1.0, y + 1.35, 2.35 + (1.35 - np.minimum(np.abs(x), 1.35)) * (np.abs(x) < 1.0) + 0.15 * (np.abs(x) >= 1.0))
    sky = np.flatnonzero(front & (post | (y > 0.95)))
    return {"hero": Hero("lead", 330, 1500), "score": Score(), "x": x, "y": y, "z": z, "lap": lap.astype(np.float32), "tall": tall, "gap": drop,
            "low": np.flatnonzero(y < 0.1), "high": np.flatnonzero(y > 0.1), "post": np.flatnonzero(post), "fp": fp, "ft": ft, "sky": sky,
            "way": way[sky].astype(np.float32), "hand": np.where(x[sky] > 0, 1, -1), "face": np.where(front, 1.0, 0.45).astype(np.float32),
            "run": 0.0, "stride": 0.0, "sway": 0.0, "bend": 0.0, "birds": [], "side": 1, "flap": 0.0, "wheel": 0.0, "skein": 0.0,
            "tired": 0.0, "spray": 9.0, "stand": 0.6, "note": 0.0}


def paint(rgb, where, tint, much, gain):
    on = np.flatnonzero(much > 0.01)
    rgb[where[on]] += np.outer(much[on], tint * gain).astype(np.float32)


def herd(st, ids, height, bob, many):
    """Two tight bunches, half a lap apart, each horse with its own place in the stride. height is metres above the ground."""
    lap = (st["lap"][ids] - st["run"]) % 2.0
    cell = lap / 0.36
    which = np.floor(cell)
    in_ = np.abs(cell - which - 0.5)
    rise = 0.5 + 0.5 * np.sin(st["stride"] * 2 * np.pi - which * 1.9)
    neck = 0.22 + bob * rise * np.clip(1.25 - 2 * in_, 0, 1)
    return (which < many) * (in_ < 0.36) * np.clip((neck - height) / 0.04, 0, 1) * (0.62 + 0.38 * rise)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["birds"], st["spray"], st["stand"] = [], 9.0, 0.6

    def ease(name, to, up, down=None):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up))))

    hush = float(np.clip((9 - s.togo) / 6, 0, 1)) if s.since > 20 else 0.0      # the reeds lie down before a drop
    storm = s.storm > 0.5 and hush == 0
    scene = (int(s.scene) + 2 * (s.drops > 1)) % 4 if storm else -1
    lit = alive * s.light * (1 - 0.75 * hush)
    ease("bend", 0.0, 0.5)
    ease("flap", 0.0, 0.55)
    ease("note", 0.0, 0.5)
    ease("stand", 0.15 if hush or storm else 0.75, 3)
    st["spray"] += beats
    if ear.kick:
        st["bend"] = 1.0
        if s.drive > 0.4:
            st["spray"] = 0.0
    if h.note and alive > 0.1:
        st["note"] = st["flap"] = 1.0
        st["side"] = -st["side"]
        if not storm:
            st["birds"] = st["birds"][-4:] + [[0.0, st["side"]]]
    st["run"] = float((st["run"] + beats * (0.20 + 0.20 * s.drive + 0.10 * storm)) % 4)
    st["stride"] = float((st["stride"] + beats * 0.5) % 1)
    st["sway"] = float((st["sway"] + beats / 8) % 1)

    # --- the reeds: each strip is one, with a hard tip that bends ---
    ids = st["fp"] if storm else st["post"]
    tip = st["tall"][ids] + st["stand"] - 0.55 + 0.30 * np.sin(2 * np.pi * (st["sway"] + 0.6 * st["gap"][ids])) + 0.30 * st["bend"] * s.drive
    yy = y[ids]
    reed = np.clip((tip - yy) / 0.03, 0, 1)
    paint(rgb, ids, c["sage"], reed * st["face"][ids], (0.34 + 0.26 * st["bend"] * s.drive) * lit)
    paint(rgb, ids, c["chalk"], np.clip(1.5 - np.abs(tip - yy - 0.05) / 0.05, 0, 1) * st["face"][ids], (0.25 + 0.35 * st["note"]) * lit)

    # --- the water: a thin glitter the herd runs through ---
    ids = st["low"]
    glint = (y[ids] < -1.2) & ((st["lap"][ids] * 9 + 3 * st["gap"][ids] + 2 * st["sway"]) % 1.0 < 0.45)
    paint(rgb, ids, c["water"], glint * 1.0, (0.35 + 0.35 * ear.rumble) * lit)

    # --- the herd ---
    many = 4 if storm else 3
    bob = 0.55 + 0.55 * s.drive
    horses = herd(st, ids, y[ids] + 1.35, bob, many)
    rgb[ids] *= (1 - 0.85 * np.clip(horses, 0, 1))[:, None].astype(np.float32)
    paint(rgb, ids, c["chalk"], horses, (0.60 + 0.35 * s.drive * ear.thump) * lit)

    # --- the spray off their hooves: coral, up the front posts and falling back ---
    t = st["spray"]
    if t < 1.4:
        top = -1.3 + (1.9 + 0.7 * storm) * (t / 0.55) * (2 - t / 0.55) * (0.4 + 0.6 * s.drive)      # up in half a beat
        ids = st["fp"]
        jet = np.clip((top - y[ids]) / 0.03, 0, 1) * ((y[ids] * 4 + st["gap"][ids] * 7) % 1.0 < 0.75 - 0.35 * t) * (y[ids] > top - 1.5)
        paint(rgb, ids, c["coral"], jet, (0.95 - 0.5 * t) * s.drive * lit)

    # --- the snare: wing tips clap along the top of the front ---
    if ear.crack > 0.05 and s.drive > 0.3:
        ids = st["ft"]
        clap = (np.abs(np.abs(st["x"][ids]) - 1.25 + 0.75 * ear.crack) < 0.13 + 0.10 * storm) * 1.0
        paint(rgb, ids, c["chalk"], clap, ear.crack ** 0.6 * s.drive * (0.6 + 0.4 * storm) * lit)

    # --- one bird a note, up out of the reeds ---
    st["birds"] = [[a + beats * 1.15, w] for a, w in st["birds"] if a < 4.0]
    for at, side in st["birds"]:
        gap = at + 0.4 - st["way"]
        mine = st["hand"] == side
        bird = mine * np.clip(1.5 - np.abs(gap) / 0.17, 0, 1)
        trail = mine * (gap > 0.17) * np.clip(1 - gap / 0.55, 0, 1)
        paint(rgb, st["sky"], c["pink"], bird + 0.5 * trail, 1.15 * alive * s.hero_light)
        paint(rgb, st["sky"], c["blush"], bird, 0.35 * alive * s.hero_light)
    if not storm:
        return

    # --- the flamingos ---
    x, z, flap = st["x"], st["z"], st["flap"]
    gain = (0.72 + 0.40 * st["note"]) * alive * s.hero_light
    st["wheel"] = float((st["wheel"] + beats * (0.125 + 0.10 * flap)) % 200)
    if s.since < 4 or scene == 0:
        # one piece: off the floor, up through everything, then banking under the roof
        up = min(1.0, s.since / 3.5)
        settle = np.clip((s.since - 3.5) / 4, 0, 1)
        level = -1.5 + 2.55 * up ** 0.8 - 0.30 * settle
        bank = 0.42 * settle * np.sin(st["wheel"] * np.pi)
        sheet = level + bank * x + 0.25 * settle * np.cos(st["wheel"] * np.pi) * z + (0.12 + 0.42 * flap) * (np.abs(x) - 0.6) * (0.3 + 0.7 * settle)
        d = sheet - y
        wing = np.clip((0.25 + 0.12 * (1 - settle) - np.abs(d)) / 0.03, 0, 1)
        sheen = (d > 0) * np.clip(1 - d / 1.3, 0, 1) * (1 - settle) * (st["face"] > 0.9)
        edge = np.clip(1.5 - np.abs(d + 0.23) / 0.05, 0, 1)
        everywhere = np.arange(len(y))
        paint(rgb, everywhere, c["pink"], (wing + 0.45 * sheen) * st["face"] ** 0.5, gain)
        paint(rgb, everywhere, c["blush"], edge * st["face"], gain * 0.6)
    elif scene == 1:
        # skeins: chevrons streaming across the top half, a wing beat a note
        ids = st["high"]
        st["skein"] = float((st["skein"] + beats * (0.25 + 0.35 * flap)) % 8)
        vee = (st["lap"][ids] * 2 + 0.55 * np.abs(y[ids] - 0.75) - st["skein"]) % 1.0
        bird = (vee < 0.36) * np.clip((y[ids] - 0.15 + 0.35 * flap) / 0.03, 0, 1)
        paint(rgb, ids, c["pink"], bird * st["face"][ids], gain)
        paint(rgb, ids, c["blush"], (vee < 0.08) * (bird > 0) * st["face"][ids], gain * 0.6)
    elif scene == 2:
        # on edge, wheeling like a door
        a = st["wheel"] * np.pi
        d = x * np.sin(a) - (z - 0.55) * np.cos(a) + 0.30 * flap * y                # hinged towards the crowd
        wing = np.clip((0.27 + 0.14 * flap - np.abs(d)) / 0.03, 0, 1) * (y > -1.0)
        paint(rgb, np.arange(len(y)), c["pink"], wing * st["face"] ** 0.5, gain)
    else:
        # still water: a second herd upside down in the roof, pink, going the other way up
        ids = st["high"]
        paint(rgb, ids, c["pink"], herd(st, ids, 1.35 - y[ids], bob + 0.5 * flap, 5), gain * 1.1)
