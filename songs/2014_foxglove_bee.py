"""A bee working up a foxglove. One post of the cube is the stem, hung with six purple bells, and
nothing else is lit. A fat striped bee backs out of one bell, grumbles and climbs into the next; the
bell she's in bulges, hums and shows its cream landing spots with every buzz of the bass. When the
last one is done she flies along the top rail and down to the next stem.
In a breakdown the bells close and only the landing spots run up inside them, one after another,
while she circles overhead. The drop buzzes every bell from the bottom to the tip, and they fall off
like thimbles: they drop down the post, hit the floor and roll away both ways along the bottom rails.
Then the stem grows new ones. The first drop has two stems across from each other, the second
has all four, falling in a round, and two bees.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "05. Bumblebee", "artist": "", "bpm": 125.97, "seconds": 219}
SWATCHES = {"bell": "#8a12d8", "lip": "#ff4fd0", "cream": "#ffe9b0", "bee": "#ffa400", "stem": "#1c8a24"}

BELLS = 6
TOP = np.linspace(-0.62, 1.22, BELLS)          # where each bell hangs from, metres
LONG = np.linspace(0.46, 0.27, BELLS)          # the ones at the tip are small
WALK = (7, 3, 2, 6)                            # the four stems by top corner, each next to the last


def setup(cube):
    xyz, stems = cube.xyz, []
    for top in WALK:
        c = cube.corner_xyz[top]
        idx = np.flatnonzero(np.hypot(xyz[:, 0] - c[0], xyz[:, 2] - c[2]) < 0.56)
        idx = idx[(np.abs(xyz[idx, 0] - c[0]) < 0.4) & (np.abs(xyz[idx, 2] - c[2]) < 0.4)]
        floor = [cube.route(top - 2, (top - 2) ^ turn) for turn in (4, 1)]
        off = np.abs(xyz[idx][:, [0, 2]] - c[[0, 2]] * 0.885)
        stems.append({"idx": idx, "y": xyz[idx, 1].copy(), "wide": off.max(axis=1),
                      "grain": cube.rng.random(len(idx)).astype(np.float32),
                      "floor": [(i, (p * 2.6).astype(np.float32)) for i, p in floor]})
    return {"hero": Hero("bass", 60, 420), "score": Score(), "stems": stems, "clock": 0.0,
            "buzz": 0.0, "kick": 0.0, "stem": 0, "slot": 0.0, "fly": -1.0, "wait": 0.0, "seen": 0.0, "roam": 0.0}


def bell(p, k, y0, size, buzz, tumble=0.0):
    """A thimble hanging from y0: how much body, lip and spots each light of a stem gets."""
    long = LONG[k] * size
    v = (y0 - p["y"]) / max(long, 1e-3)        # 0 at the crown, 1 at the lip
    if tumble % 1.0 > 0.5:
        v = 1 - v
    on = (v > 0) & (v < 1)
    body = on * (0.45 + 0.75 * v)
    lip = (v > 0.80) & on
    spots = on & (v > 0.15) & (v < 0.8) & (np.floor(v * 7).astype(int) % 2 == 0) & (p["grain"] > 0.45)
    return body * (1 + 0.9 * buzz), lip, spots


def bee_at(cube, s):
    """Where she is: in a bell, or on the top rail and down to the next stem."""
    a = cube.corner_xyz[WALK[s["stem"] % 4]] * 0.885
    b = cube.corner_xyz[WALK[(s["stem"] + 1) % 4]] * 0.885
    if s["fly"] >= 0:
        u = s["fly"]
        if u < 1:
            u = u * u * (3 - 2 * u)
            return a + (b - a) * u + np.array([0, 0.12, 0]), b - a
        there = b.copy()
        there[1] = 1.15 - (u - 1) * 1.95
        return there, np.array([0, -1.0, 0])
    k = int(s["slot"])
    there = a.copy()
    there[1] = TOP[k] - 0.6 * LONG[k]
    if s["slot"] % 1 > 0.7:                    # backing out, then up
        u = (s["slot"] % 1 - 0.7) / 0.3
        up = TOP[min(k + 1, BELLS - 1)] - 0.6 * LONG[min(k + 1, BELLS - 1)] if k < BELLS - 1 else 1.25
        dip = 0.30 * np.sin(np.pi * min(1, u * 1.6)) * (u < 0.62)
        there[1] += (up - there[1]) * max(0.0, (u - 0.35) / 0.65) - dip
    return there, np.array([0, 1.0, 0])


def draw_bee(cube, rgb, c, there, way, size, loud, t):
    d = cube.xyz - np.asarray(there, np.float32)
    gap = np.sqrt(np.einsum("ij,ij->i", d, d))
    near = np.flatnonzero(gap < size * 1.9)
    way = way / (np.linalg.norm(way) + 1e-6)
    along = d[near] @ way.astype(np.float32)
    g = gap[near]
    fur = np.clip((size - g) / 0.03, 0, 1)
    stripe = np.floor((along / size + 1) * 2.5 + 0.2).astype(int) % 2 == 0
    rgb[near] *= (1 - np.clip((size * 1.5 - g) / 0.05, 0, 1))[:, None]   # she's black, so she cuts a hole
    rgb[near] += c["bee"] * (fur * stripe * (1.0 + 0.5 * loud))[:, None]
    wing = (np.abs(g - size * 1.55) < 0.05) & (np.abs(along) < size * 0.8)
    rgb[near] += c["cream"] * (wing * (0.10 + 0.45 * loud))[:, None]


def render(f, rgb):
    st, c, cube, dt = f.state, f.colour, f.cube, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, slot=0.0, fly=-1.0, stem=0, buzz=0.0)
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
        st["kick"] = 1.0
    if s.drop:
        st["clock"] = 0.0
    st["kick"] *= np.exp(-beats / 0.35)
    st["buzz"] = max(h.level if h.on else 0.0, st["buzz"] * np.exp(-beats / 0.25))
    buzz, t = st["buzz"], st["clock"]
    storm = s.storm > 0.5 and (s.drops > 0 or s.opened > 96)
    calm = np.clip((s.calm - 3) / 4, 0, 1)

    # She works a bell every two beats, one a beat in the drop, and only while there's sound
    pace = (0.5 if storm else 0.25) * alive
    if st["fly"] >= 0:
        st["fly"] += beats * pace * 1.6
        if st["fly"] >= 2:
            st["fly"], st["slot"] = -1.0, 0.0
            st["stem"] += 1
    else:
        st["slot"] += beats * pace
        if st["slot"] >= BELLS:
            st["slot"], st["fly"] = BELLS - 0.01, 0.0
    st["roam"] = (st["roam"] + beats / 8) % 4
    here = st["stem"] % 4
    inside = int(st["slot"]) if st["fly"] < 0 and st["slot"] % 1 < 0.72 else -1

    # Which stems are in flower, and how far round each one is
    second = s.drops >= 2
    if storm:
        if second:
            show = {n: 1.0 for n in range(4)}
        elif s.scene % 2 == 0:
            show = {0: 1.0, 2: 1.0}
        else:
            show = {0: 0.0, 1: 1.0, 2: 0.0, 3: 1.0}
    else:
        show = {here: 1.0}
        if st["fly"] >= 0:
            show[(here + 1) % 4] = min(1.0, st["fly"])
    for n, seen in show.items():
        if seen <= 0:
            continue
        p = st["stems"][n]
        idx, y = p["idx"], p["y"]
        body, lip, spots = (np.zeros(len(idx), np.float32) for _ in range(3))
        turn = (t - (n * 2 if second else (n // 2) * 4)) if storm else 0.0
        turn = turn % 8 if turn >= 0 or s.drops > 1 else 0.0
        shake = 0.5 + 0.5 * np.sin(p["grain"] * 40 + f.t * 55)     # a hum: each light on its own
        for k in range(BELLS):
            y0, size, hum, gone, tum = TOP[k], 1.0, 0.0, 0.0, 0.0
            if storm:
                gone = turn - 0.5 - 0.5 * k
                hum = np.exp(-abs(gone + 0.25) / 0.35)
                if gone > 0:
                    down = 1.5 * gone * gone
                    y0, tum = TOP[k] - down, gone * 1.6
                    land = np.sqrt((TOP[k] + 1.0) / 1.5)
                    if gone > land:                                 # rolling away along the floor
                        far, go = 0.15 + 0.95 * (gone - land), 1 - (gone - land) / 2.4
                        if go > 0:
                            for i, q in p["floor"]:
                                z = np.abs(q - far) / 0.24
                                on = z < 1
                                rim = on & (z > 0.62)
                                rgb[i] += (c["bell"] * on[:, None] * 1.3 + c["lip"] * rim[:, None]) * min(1.0, 2 * go)
                        grow = np.clip((turn - 6.3 - 0.18 * k) / 0.7, 0, 1)
                        if grow <= 0:
                            continue
                        y0, size, tum = TOP[k], grow, 0.0
            elif n == here and k == inside:
                hum = buzz
                size = 1.0 + 0.35 * buzz
            a, b, e = bell(p, k, y0 + (size - 1) * 0.1 * (size > 1), size, hum, tum)
            lit = 1.25 if storm else 0.34 + 0.22 * st["kick"] * s.drive + 0.9 * hum
            lit *= 1 - 0.75 * calm * (1 - hum)
            body += a * lit * (1 - 0.45 * hum * shake)
            lip += b * lit * (0.8 + 0.6 * hum)
            guide = 0.0
            if calm > 0:                                            # landing lights, bell by bell
                guide = calm * np.clip(1.6 - abs((t / 2) % (BELLS + 1) - k - 0.5) * 1.6, 0, 1)
            spots += e * np.maximum(hum * (n == here or storm), guide)
        thin = (p["wide"] < 0.19) & (np.floor(y * 24).astype(int) % 2 == 0)
        out = c["bell"] * body[:, None] + c["lip"] * (0.75 * lip)[:, None] + c["cream"] * (0.9 * spots)[:, None]
        out += c["stem"] * (thin * (body < 0.02) * (0.13 + 0.12 * st["kick"] * s.drive))[:, None]
        rgb[idx] += out * seen * alive
    rgb *= s.light

    # The bee, last. In a breakdown she leaves the flower and circles over it.
    size = 0.36 * f.size
    if calm > 0.5 and not storm:
        a, b = (cube.corner_xyz[WALK[(int(st["roam"]) + j) % 4]] * 0.94 for j in (0, 1))
        there, way = a + (b - a) * (st["roam"] % 1), b - a
    else:
        there, way = bee_at(cube, st)
    if alive > 0.05:
        before = rgb.copy() if s.hero_light < 1 else None
        draw_bee(cube, rgb, c, there, way, size, buzz, f.t)
        if storm and second:
            draw_bee(cube, rgb, c, there * np.array([-1, 1, -1]), way * np.array([-1, 1, -1]), size, buzz, f.t)
        if before is not None:
            rgb *= s.hero_light
            rgb += before * (1 - s.hero_light)
