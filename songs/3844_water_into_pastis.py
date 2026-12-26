"""Water into pastis. A tall clear glass of thin amber, so clean that only its edges show. Each piano chord lets one cold
drop fall down a side of it, and where it lands a pale curl unwinds, hangs like a scarf and melts; the longer the beat
goes on, the longer they take to melt. At the drop the whole glass turns at once: a soft wall of yellow-white billows
up from the floor, with the glass's own edges moving about in it as black shadows, and every chord is a drop that
punches a clear, cold-rimmed hole in the cloud. Then the glass is tipped and the drink sloshes, then ice turns in it.
The second drop pours the cloud in from the roof instead."""
import numpy as np
from cube_dance.songkit import Hero, Score, box, turned

API = 1
SONG = {"title": "Cloudy - Kelbin Remix", "artist": "Daphni/Kelbin", "bpm": 134.0, "seconds": 336}
SWATCHES = {"amber": "#ff8a08", "milk": "#fff08a", "thick": "#c9a020", "water": "#bfeaff", "cold": "#4fb4ff"}
ICE = ((0.75, 0.55, 0.85, 0.050, 0.0), (-0.85, -0.45, 0.80, -0.037, 0.4), (0.85, -0.85, -0.75, 0.043, 0.7))


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    far = np.sort(np.abs(xyz), axis=1)
    glass = (far[:, 1] > 1.26) & (far[:, 2] > 1.31)  # one strip on the outside of each edge
    glass &= ~((np.abs(xyz[:, 1]) > 0.9) & (xyz[:, 1] > 0) & (np.abs(xyz[:, 1]) < 1.26))
    k = 2 * np.pi
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "xyz": xyz, "glass": np.flatnonzero(glass),
            "a": k * (0.42 * xyz[:, 0] + 0.23 * xyz[:, 1]), "b": k * (0.47 * xyz[:, 2] - 0.31 * xyz[:, 1]),
            "c": k * (0.55 * xyz[:, 1] + 0.20 * xyz[:, 0] - 0.24 * xyz[:, 2]),
            "wave": k * (0.62 * xyz[:, 0] + 0.50 * xyz[:, 2]), "corner": np.asarray(cube.corner_xyz, np.float32),
            "curls": [], "holes": [], "made": 0, "gap": 9.0, "field": 0.0, "level": 0.0, "act": None, "roll": 0.0,
            "slosh": 0.0, "push": 0.0}


def render(f, rgb):
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    y = xyz[:, 1]
    if f.discontinuity:
        st["curls"], st["holes"], st["act"], st["level"] = [], [], None, 0.0
    storm = s.storm > 0.7 and s.drops > 0
    if s.drop:
        st["curls"], st["holes"], st["level"], st["field"] = [], [], 0.0, 1.0
    st["field"] += (storm - st["field"]) * (1 - np.exp(-beats / (0.15 if storm else 3.0)))
    field = st["field"] if st["field"] > 0.02 else 0.0
    st["gap"] += beats
    st["roll"] += beats * (0.05 + 0.04 * s.drive)
    show = alive * s.hero_light

    # --- the glass: nothing but its edges
    g = st["glass"]
    glint = np.clip(4 * np.sin(st["wave"][g] * 0.45 + y[g] * 1.2 - np.float32(2 * np.pi * (3 * st["roll"] % 1))) - 2.4, 0, 1)
    rgb[g] = ((0.10 + 0.42 * glint) * (1 - 0.8 * field) * alive * s.light)[:, None] * c["amber"]

    # --- the cloud
    if field:
        act = (s.scene + 2 * max(0, s.drops - 1)) % 3
        if act != st["act"]:
            st["act"] = act
        st["level"] = min(1.0, st["level"] + beats / 5)
        t = 2 * np.pi * (st["roll"] % 100)
        bend = np.sin(st["c"] - np.float32(1.0 * t))
        puff = np.sin(st["a"] + 1.3 * bend - np.float32(0.7 * t)) + np.sin(st["b"] - 1.1 * bend + np.float32(0.4 * t)) + 0.8 * bend
        puff += 0.35 * ear.thump
        cloud = np.clip((puff + 0.15) * 7, 0, 1)
        shade = np.clip(0.55 * (puff + 0.15), 0, 1)
        # The wall that rolls in first, from the floor or the roof
        rise = y if s.drops % 2 else -y
        front = -1.5 + 3.3 * st["level"]
        wall = front + 0.28 * np.sin(st["wave"] + np.float32(1.5 * t)) - rise
        cloud = cloud * np.clip(wall * 8, 0, 1)
        lip = np.clip(1.5 - np.abs(wall - 0.12) / 0.10, 0, 1) * (st["level"] < 1)
        if act == 1:  # the glass is tipped, and the drink swings from side to side
            st["push"] += ((np.sin(np.pi * s.since / 4) * 0.55) - st["push"]) * (1 - np.exp(-beats / 0.5))
            top = 0.15 + st["push"] * xyz[:, 0] + 0.4 * st["push"] * xyz[:, 2] + 0.10 * np.sin(st["wave"] + np.float32(2 * t)) - y
            cloud *= np.clip(top * 14, 0, 1)
            lip = np.maximum(lip, np.clip(1.5 - np.abs(top - 0.06) / 0.07, 0, 1))
        elif act == 2:  # ice: clear blocks turning over in it, seen by their cold sides
            for ix, iy, iz, speed, phase in ICE:
                bob = iy + 0.25 * np.sin(2 * np.pi * (s.since / 16 + phase))
                d = box(turned(xyz, yaw=2 * np.pi * speed * s.since, roll=2 * np.pi * (phase + 0.6 * speed * s.since),
                               at=(ix, bob, iz)), 0.42, 0.42, 0.42)
                cloud *= np.clip(d * 20, 0, 1)
                rim = np.clip(1.5 - np.abs(d) / 0.05, 0, 1) * field * alive * s.light
                rgb += (rim * 0.75)[:, None] * c["cold"]
        if act != 1:  # the edges you were looking at are only shadows moving about in it
            for k in range(3):
                turn = np.pi * (k / 3 + 0.02 * s.since * (1 if k % 2 else -1))
                off = xyz[:, 0] * np.cos(turn) + xyz[:, 2] * np.sin(turn) - 0.5 * np.sin(0.1 * s.since + 2 * k)
                cloud *= np.clip((np.abs(off) - 0.13) * 16, 0, 1)
        glow = cloud * (0.46 + 0.30 * shade + 0.20 * ear.thump) * field * alive * s.light
        # Each chord punches a clear hole with a cold rim
        rims = np.zeros(len(y), np.float32)
        for hole in st["holes"]:
            hole[0] += beats
            size = 0.25 + 0.95 * (1 - np.exp(-hole[0] / 0.7))
            fade = np.clip(1 - hole[0] / 3, 0, 1)
            glow *= np.clip((hole[1] - size) * 12 + 1 - fade, 0, 1)
            rims = np.maximum(rims, np.clip(1.6 - np.abs(hole[1] - size) / 0.07, 0, 1) * fade ** 0.7)
        st["holes"] = [x for x in st["holes"] if x[0] < 3]
        glow *= 1 - rims
        rgb += glow[:, None] * (c["thick"] + (c["milk"] - c["thick"]) * shade[:, None])
        rgb += (lip * field * alive * s.light * (1 - rims))[:, None] * c["milk"]
        rgb += (rims * field * show)[:, None] * c["water"]

    # --- a chord: one cold drop
    if h.note and st["gap"] > 0.4:
        st["gap"], n = 0.0, st["made"]
        st["made"] += 1
        post = (5, 1, 4, 7, 0, 3, 6, 2)[n % 8]
        if storm:
            there = st["corner"][post] * np.array([0.9, (0.9, 0.1, 0.6)[n % 3], 0.9], np.float32)
            st["holes"] = st["holes"][-2:] + [[0.0, np.sqrt(np.square(xyz - there).sum(axis=1))]]
        else:
            there = st["corner"][post & 5] * 0.885
            there[1] = (-1.12, 0.25, 1.12, -0.45)[n % 4]
            away = np.sqrt(np.square(xyz - there).sum(axis=1))
            lane = np.hypot(xyz[:, 0] - there[0], xyz[:, 2] - there[2]) < 0.26
            st["curls"] = st["curls"][-4:] + [[0.0, there, away, lane, n]]
    lasts = 3.5 + min(6.0, s.opened / 16) + 3 * (1 - s.drive)
    keep = []
    for curl in st["curls"]:
        curl[0] += beats
        age, there, away, lane, n = curl
        if age > lasts:
            continue
        keep.append(curl)
        room = (1 - field) * show
        if age < 1.2:  # falling, with a short tail, and the splash
            at = 1.35 - (1.35 - there[1]) * min(1.0, age / 0.4) ** 1.5
            bead = lane & (y > at - 0.10) & (y < at + 0.32) & (age < 0.55) | (away < 0.30) & (age >= 0.4)
            rgb[bead] = c["water"] * (room * (1 if age < 0.5 else max(0.0, (1.2 - age) / 0.7)))
        if age > 0.3:
            left = 1 - age / lasts
            reach = 2.2 * (1 - np.exp(-(age - 0.3) / 1.6))
            swing = 0.24 * np.sin(2.6 * away - 1.1 * age + n) * np.minimum(1, away * 1.5)
            strand = np.abs(y - there[1] - swing - 0.10 * np.sin(4 * xyz[:, 0] + age))
            scarf = (strand < 0.17 * left ** 0.5 + 0.02) & (away < reach) & (away > 1.2 * reach * (1 - left) ** 2)
            i = np.flatnonzero(scarf)
            rgb[i] += c["milk"] * (0.95 * left ** 0.6 * room * (0.6 + 0.4 * h.level))
    st["curls"] = keep
