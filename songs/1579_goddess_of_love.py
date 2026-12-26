"""A baroque theatre's sea machine. Twisted columns of sea-green and gilt lie along the floor and turn, and
painted swell slops up the feet of the posts. A blush pink scallop shell, hinged in the middle of the front
rail, is shut to a sliver overhead. The drop fans it open rib by rib, out along the roof and down both posts,
and a pearl-white figure is winched up through it, a notch a beat, on gold rays that jump round on the snare.
Later scenes stand the twisted columns up on the posts, then set the whole shell turning like a wheel.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Goddess of Love", "artist": "Tantrum Desire", "bpm": 174.0, "seconds": 309}
SWATCHES = {"sea": "#00b088", "gilt": "#ffa818", "blush": "#ff5a88", "pearl": "#fff4f0"}
RIBS = 6                        # to a side
WIDE = 1.75                     # radians from upright to the hinge line and a bit


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    lat = np.zeros(cube.n, np.float32)
    for e in range(12):
        m = at.edge == e
        v = np.where(axis[m] == 1, p[m, 0], p[m, 1])
        lat[m] = (v - v.min()) / (np.ptp(v) + 1e-6) * 2 - 1
    post, floor = axis == 1, (axis != 1) & (at.y < 0)
    ang = np.abs(np.arctan2(at.x, at.y + 1.0))           # from straight up, seen from the hinge
    ang = np.where(axis == 2, np.where(at.y > 0, 0.48 + 0.3 * (1 - at.z), 9), ang)   # ribs run back along the roof
    side = np.abs(at.x)
    # Up the front for the winch: 0 the middle of the floor, 1 a foot, 3 a top corner, 4 the middle of the roof
    climb = np.where(post, 2 + at.y, np.where(at.y < 0, side, 4 - side))
    along = np.where(axis == 0, side, np.where(post, at.y, at.z))
    return {"hero": Hero("lead", 380, 930), "score": Score(), "lat": lat, "post": post, "floor": floor,
            "ang": ang.astype(np.float32), "climb": np.where(at.z > 0.75, climb, 99).astype(np.float32),
            "along": along.astype(np.float32), "y": at.y.astype(np.float32), "shell": ~floor,
            "near": np.where(axis == 2, 0.6, np.where(at.z > 0, 1.0, 0.3)).astype(np.float32),
            "phase": (1.4 * at.x * at.z).astype(np.float32),
            "open": 0.16, "roll": 0.0, "lurch": 0.0, "notch": 0.0, "lift": 0.0, "odd": 0, "swap": 0.0, "ray": 0.0,
            "wheel": 0.0, "surge": 0.0, "ring": 0.0, "note": 0.4, "stand": 0.0, "burst": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["open"], st["notch"], st["lift"], st["burst"] = 0.16, 0.0, 0.0, 0.0
    alive = min(1.0, 5 * f.energy)
    busy = float(np.clip(1.6 * s.drive - 0.4, 0, 1))
    shown = busy if s.drops or s.opened > 32 else 0.0
    style = (s.scene + max(0, s.drops - 1)) % 3 if shown > 0.5 else 0
    waiting = float(np.clip((s.togo - 1) / 11, 0, 1))        # 0 as the drop arrives

    # --- the machinery
    if ear.kick:
        st["lurch"] = st["surge"] = 1.0
    if ear.beat:
        st["notch"] += 0.5 if shown > 0.5 else 0.25
        if st["notch"] > 5.0:                                # she's been: down below and up again
            st["notch"] = st["lift"] = 0.0
    if s.drop:
        st["open"], st["notch"], st["lift"], st["burst"] = 0.1, 0.5, 0.0, 1.0
    if ear.snap:
        st["odd"] ^= 1
        st["swap"] = 1.0
        st["ray"] += 1.0
    for name, last in (("lurch", 0.5), ("surge", 0.9), ("swap", 0.4), ("ring", 0.7), ("burst", 5.0)):
        st[name] *= np.exp(-beats / last)
    st["roll"] += beats * (0.22 + 0.25 * busy + 0.9 * st["lurch"] * busy)
    st["wheel"] += beats * (0.5 * (style == 2) + 0.12 * shown)
    st["lift"] += (st["notch"] - st["lift"]) * (1 - np.exp(-beats / 0.13))
    goal = 0.16 + (0.34 * min(1.0, s.calm / 32) if shown < 0.5 else WIDE)
    goal = 0.12 + (goal - 0.12) * waiting if s.since > 8 else goal
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / (1.1 if goal > st["open"] else 2.5)))
    st["stand"] += ((style == 1) - st["stand"]) * (1 - np.exp(-beats / 0.6))

    near, lat, ang, y = st["near"], st["lat"], st["ang"], st["y"]
    # --- the rollers: a barber's twist of sea and gilt, along the floor, and up the posts when they stand
    twist = (st["along"] * 1.5 + 0.22 * lat - st["roll"]) % 1
    column = np.where(st["floor"], 1.0, st["post"] * st["stand"]) * np.maximum(near, 0.5)
    sea = (twist < 0.40) * column * (0.42 + 0.30 * busy + 0.28 * st["lurch"] * busy)
    gilt = ((twist > 0.46) & (twist < 0.58)) * column * (0.55 + 0.45 * busy)
    # --- the swell slops up the posts
    swell = -0.72 + 0.10 * np.sin(1.6 * st["roll"] * np.pi + st["phase"]) + (0.42 * st["surge"] + 0.2 * ear.rumble) * busy
    swell = swell + 0.06 * np.sin(4 * lat + 5 * st["roll"])
    water = st["post"] * (1 - st["stand"]) * np.maximum(near, 0.5)
    sea += water * (y < swell) * (0.35 + 0.35 * busy)
    pearl = water * (np.abs(y - swell) < 0.05) * (0.35 + 0.5 * busy)        # and its foam

    # --- the shell: ribs that spread as it opens
    wide = max(st["open"], 0.05)
    where = ang / wide * RIBS                                                # 0 to RIBS out to the lip
    turn = st["wheel"] if style == 2 else 0.0
    wob = 0.10 * ear.rumble * shown * np.sin(2.5 * y + 6 * st["roll"])
    rib = (where - turn + wob) % 1
    number = np.floor(where - turn + wob) % 2
    open_ = np.clip((RIBS - where) * 4, 0, 1) * st["shell"] * (1 - st["post"] * st["stand"])
    bright = np.where(number == st["odd"], 1.0, 0.08 + 0.4 * (1 - busy))    # every other rib, swapping on the snare
    blush = (rib < 0.60) * open_ * bright * near * (0.55 + 0.45 * shown)
    lip = (np.abs(where - RIBS + 0.12) < 0.14) * st["shell"] * near          # the scalloped lip, pearl
    pearl += lip * (0.35 + 0.65 * st["burst"])
    pearl += (rib < 0.60) * open_ * (number == st["odd"]) * near * st["swap"] * shown * 0.45
    # --- gold rays in the gaps, one in three, jumping on
    ray = (rib > 0.72) & (rib < 0.92) & ((np.floor(where) + st["ray"]) % 3 < 1.5)
    gilt += ray * open_ * near * shown * 0.95

    # --- the figure, winched up both sides at once to meet overhead
    figure = np.clip(1.6 - np.abs(st["climb"] - min(st["lift"], 4.0)) / 0.17, 0, 1)
    rope = (st["climb"] < st["lift"]) & (np.abs(lat) > 0.5)
    crowned = float(np.clip(st["lift"] - 3.9, 0, 1))
    show = (0.45 + 0.55 * shown) * alive
    hold = 0.38 + 0.62 * waiting
    gilt += rope * (0.08 + 0.45 * crowned) * shown
    world = np.stack((sea, gilt, blush, pearl), 1) * (s.light * hold * alive)
    # --- the lead: she glows, and the ribs at the height of the note turn to pearl
    if h.note:
        st["ring"] = 1.0
        st["note"] = 0.5 + np.round((RIBS - 1) * (1 - float(np.clip(h.pitch, 0, 1))))
    sung = (np.abs(where - st["note"]) < 0.42) * open_ * near * (0.85 * st["ring"] + 0.3 * h.level * h.shine)
    star = np.maximum(figure * show * (0.65 + 0.35 * h.level), sung * alive)
    world *= (1 - 0.95 * np.clip(star * 1.3, 0, 1))[:, None]
    world[:, 3] += star * s.hero_light * hold
    rgb += (world @ np.stack([c[n] for n in ("sea", "gilt", "blush", "pearl")])).astype(np.float32)
