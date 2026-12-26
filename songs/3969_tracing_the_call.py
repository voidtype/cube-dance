"""Tracing a phone call. A slate city map lies on the floor. Each ring shoots a lime sight line out of a
top corner: it is wrong, swings a few degrees and tries again, and the search ring round the caller shrinks.
At the drop it closes on one white-hot point, then every line whips round and aims out at you.

The bass keeps cutting out, and each time it comes back he is found again. Between those, four scenes take turns: lines firing out through opposite corners, the hunt at full speed, the
bell itself splitting into two shaking hoops, and arrows from the whole frame running to the one corner where
the caller is. The second landing starts with that last one, and the caller moves every bar.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "04 Caller ID", "artist": "", "bpm": 150, "seconds": 242}
SWATCHES = {"slate": "#38507c", "lime": "#b4ff00", "hot": "#fff6e4", "alarm": "#ff3018"}
KNOBS = {"map": Knob(1.0, 0, 1.6), "lines": Knob(1.0, 0.3, 1.4)}
MASTS = (3, 6, 2, 7)  # top corners, in the order they join the hunt
HIDEOUTS = ((-0.55, 1.3), (1.3, 0.35), (0.75, 1.3), (-1.3, 0.2), (0.3, -1.3))  # on the floor's edges


def setup(cube):
    p = cube.xyz.astype(np.float32)
    c = np.asarray(cube.corner_xyz, np.float32)
    cells = np.floor((p[:, [0, 2]] + 1.4) / 0.19).astype(int)
    lots = cube.rng.random((20, 20))[cells[:, 0] % 20, cells[:, 1] % 20]
    walk = np.abs(p[:, None] - c[None]).sum(axis=2) / 2.6  # to each corner along the frame, 1 is an edge
    return {
        "hero": Hero("stab", 420, 1900), "score": Score(), "at": Place(cube), "p": p, "c": c, "walk": walk,
        "lots": lots.astype(np.float32), "floor": p[:, 1] < -1.14, "top": p[:, 1] > 1.14,
        "odd": np.array([bin(k).count("1") % 2 for k in range(8)], bool),
        "err": np.array([0.5, -0.45, 0.4, -0.5]), "to": np.array([0.5, -0.45, 0.4, -0.5]),
        "shot": np.full(4, 9.0), "turn": 0, "hide": 0, "zone": 1.5, "run": 0.0, "ring": 9.0, "bar": 0, "count": 0,
        "heard": 0.0, "land": 999.0, "lands": 0, "now": 0.0, "weight": 0.0,
    }


def add(rgb, tint, amount):
    """Add light only where there is any: most of the frame is dark."""
    on = np.flatnonzero(amount)
    rgb[on] += np.asarray(amount[on], np.float32)[:, None] * np.asarray(tint, np.float32)


def landed(f, s, st, beats):
    """True when the bass comes back. The hunt has almost none, so its share of the sound says where we are."""
    st["heard"] += beats
    st["land"] += beats
    wave = f.audio.wave
    if wave is None or len(wave) < 64:
        st["weight"] = s.storm
        hit = s.drop
    else:
        mono = np.asarray(wave, np.float64).mean(axis=1)
        total = np.cumsum(mono)
        n = max(2, len(mono) // 7)
        low = np.sqrt(np.square((total[n:] - total[:-n]) / n).mean())
        share = low / (np.sqrt(np.square(mono).mean()) + 1e-3)
        st["now"] += (share - st["now"]) * (1 - np.exp(-beats / 0.4))
        st["weight"] += (st["now"] - st["weight"]) * (1 - np.exp(-beats / 4))
        hit = st["now"] > 0.34 and st["weight"] < 0.22 and st["heard"] > 8 and st["land"] > 24
    if hit:
        st["land"], st["lands"] = 0.0, st["lands"] + 1
        st["weight"] = max(st["weight"], 0.4)


def sight(st, k, angle, reach):
    """A taut line from mast k: its corner, the rail it runs along, and where its beam cuts the frame."""
    p, c = st["p"], st["c"][MASTS[k]]
    dx, dz = p[:, 0] - c[0], p[:, 2] - c[2]
    ca, sa = np.cos(angle), np.sin(angle)
    along, off = dx * ca + dz * sa, np.abs(dz * ca - dx * sa)
    cut = (off < 0.055) & (along > 0.32) & (along < reach)
    # the rail under the line, up to the cut
    side = np.where(np.abs(ca) > np.abs(sa), np.abs(dz), np.abs(dx))
    line = st["top"] & (side < 0.10) & (along > 0) & (along < reach)
    mast = np.square(p - c).sum(axis=1) < 0.11
    return cut, line, mast


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p, beats = s.ear, st["p"], f.dt / s.span
    if f.discontinuity:
        st["shot"][:], st["zone"], st["ring"] = 9.0, 1.5, 9.0
        st.update(heard=0.0, land=999.0, lands=0, now=0.0, weight=0.0)
    st["shot"] += beats
    st["ring"] += beats
    st["run"] += beats
    alive = min(1.0, 3 * f.energy)
    landed(f, s, st, beats)
    since = st["land"]
    storm = st["weight"] > 0.18 if since < 900 else st["weight"] > 0.32
    acts = int((since if since < 900 else st["heard"]) // 32) - max(0, st["lands"] - 1)
    scene = acts % 4 if storm else -1
    if ear.beat:
        st["count"] += 1
        if st["count"] % 4 == 0:
            st["bar"] += 1
        if st["count"] % (32 if not storm else 8) == 0:  # a dead end: he has moved
            st["hide"], st["zone"] = st["hide"] + 1, 1.5
            st["to"] = np.array([0.5, -0.45, 0.4, -0.5])
    spot = HIDEOUTS[st["hide"] % len(HIDEOUTS)]
    there = np.array([spot[0], -1.3, spot[1]], np.float32)
    crew = 4 if storm else min(3, 1 + s.opened // 16)

    if h.note:
        k = st["turn"] = (st["turn"] + 1) % crew
        st["shot"][k] = 0.0
        st["ring"] = 0.0
        st["to"][k] *= -0.72  # too far, then not far enough
        st["zone"] = max(0.24, st["zone"] * (0.90 if storm else 0.94))
    st["err"] += (st["to"] - st["err"]) * (1 - np.exp(-beats / 0.12))

    # The city: a few lit blocks on the floor, and more of them where the kick lands
    lit = st["floor"] & (st["lots"] < 0.30 + 0.12 * ear.thump)
    add(rgb, c["slate"], (lit * (0.30 + 0.35 * ear.thump * s.drive) * f.knob["map"] * (0.35 + 0.65 * alive)))

    gap = np.sqrt(np.square(p - there).sum(axis=1))
    hunting = scene in (-1, 1)
    if hunting and since > 2:
        # The search ring closes in on him, its edge hard, the blocks inside it awake
        rim = np.abs(gap - st["zone"]) < 0.045
        add(rgb, c["alarm"], (rim * 0.75 * alive))
        add(rgb, c["alarm"], ((gap < 0.10) * (0.35 + 0.65 * ear.thump) * alive))

    if storm and since > 1.3:
        if scene == 0:
            # Lines out through four corners, then through the other four
            for k in np.flatnonzero(st["odd"] == bool(st["count"] // 2 % 2)):
                w = st["walk"][:, k]
                dash = (w < 0.5) & ((w * 4.5 + 1.5 * st["run"]) % 1 < 0.78)
                add(rgb, c["lime"], (dash * (1.2 - 0.5 * w) * (0.62 + 0.38 * ear.thump)))
                add(rgb, c["hot"], ((w < 0.13) * ear.thump * 0.9))
        elif scene == 2:
            # The bell: two hoops split from the middle on each ring, shaking as they go
            way = 0.12 + 0.95 * (1 - np.exp(-st["ring"] / 0.55))
            shake = 0.05 * np.sign(np.sin(st["ring"] * 25)) * np.exp(-st["ring"] / 0.8)
            y = np.abs(p[:, 1] + shake * np.where(g.x > 0, 1, -1))
            add(rgb, c["lime"], ((np.abs(y - way) < 0.075) * 1.0))
            add(rgb, c["slate"], ((y < way - 0.16) & g.post & ((p[:, 1] * 6) % 1 < 0.4)) * 0.7)
            add(rgb, c["hot"], (g.corner & (way > 0.9) & (g.quarter == st["count"] % 4)) * ear.thump)
        elif scene == 3:
            # He's here. Arrows from everywhere run along the frame to one corner.
            here = (0, 7, 5, 2, 6, 1, 3, 4)[st["bar"] % 8]
            w = st["walk"][:, here]
            if st["lands"] >= 3:  # and later on, to the corner across from it too
                w = np.minimum(w, st["walk"][:, 7 - here])
            arrow = (w * 2.5 + st["run"]) % 1 < 0.30
            add(rgb, c["lime"], (arrow * np.clip(1.05 - 0.27 * w, 0, 1) * 0.95))
            rgb *= (w > 0.17)[:, None]
            add(rgb, c["hot"] * ear.thump + c["alarm"] * (1 - ear.thump), w < 0.17)

    rgb *= s.light

    # The sight lines, the brightest thing there is
    if hunting and since > 1.3:
        for k in range(crew):
            old = st["shot"][k]
            if old > 6:
                continue
            corner = st["c"][MASTS[k]]
            aim = np.arctan2(there[2] - corner[2], there[0] - corner[0]) + st["err"][k]
            cut, line, mast = sight(st, k, aim, 4.2 * min(1.0, old / 0.22 + 0.1))
            glow = float(np.exp(-old / (1.6 if storm else 3.0)))
            fresh = float(np.exp(-old / 0.35))
            tint = c["lime"] + (c["hot"] - c["lime"]) * fresh
            add(rgb, tint, (cut * 1.2 + line * 0.55 + mast * 0.8 * fresh) * glow * f.knob["lines"] * s.hero_light)

    if since < 1.3:
        # Found. One white-hot point, then all four lines whip round and out.
        rgb *= 0.15
        if since < 0.5:
            add(rgb, c["hot"], (gap < 1.0 - 0.8 * since))
            add(rgb, c["lime"], (np.abs(gap - 1.15 - 3.2 * since) < 0.22))
        else:
            turn = (since - 0.5) / 0.8
            for k in range(4):
                corner = st["c"][MASTS[k]]
                aim = np.arctan2(-corner[2], -corner[0]) + np.pi * turn * (1.6 - 0.6 * turn)
                cut, line, mast = sight(st, k, aim, 4.2)
                add(rgb, c["lime"], cut | line)
                add(rgb, c["hot"], mast)
            add(rgb, c["hot"], (gap < 0.3))
    np.clip(rgb, 0, 1, out=rgb)
