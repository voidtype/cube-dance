"""A toasted sandwich press. Two ridged iron plates, the roof and the floor, come down the posts a notch a
beat, squeeze a pale slab of bread between them, hiss, and clang back open. Each note in the breakdown brands
one more burnt line across the bread, and orange cheese bulges out and runs down the posts. The drop pulls the
sandwich in two: opposite sides of the cube are the toasted halves, and every stab stretches a thick string of
cheese from one to the other, sagging as it thins until it parts in the middle and pings back. It's pulled
sideways, then front to back; the second drop lifts the whole top off, with the strings hanging down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tuna Melt", "artist": "A-Trak/Tommy Trash", "bpm": 128.0, "seconds": 345}
SWATCHES = {"iron": "#2f62b8", "bread": "#ffe2a6", "crust": "#a34a10", "cheese": "#ff7300", "melt": "#ffc22e"}
NOTCH = (1.16, 0.86, 0.62, 0.36)  # how far the plates are from the middle on each beat of the bar
LIFE = 2.3  # beats a string holds before it parts


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    big = np.abs(p) > 0.95
    post = big[:, 0] & big[:, 2]
    s = {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "y": y, "post": np.flatnonzero(post)}
    q = p[s["post"]]
    s["py"] = np.abs(q[:, 1])
    s["down"] = -q[:, 1]
    s["which"] = (q[:, 0] > 0) * 2 + (q[:, 2] > 0)
    s["shell"] = (np.abs(q[:, 0]) + np.abs(q[:, 2])) / 2  # the outside of the post is about 1.3, the inside 1.0
    s["ooze"] = (0.55 + 0.45 * np.sin(5.0 * q[:, 0] + 9 * q[:, 2] + 23 * s["shell"])).astype(np.float32)
    # The ridges of the two plates: short bars along the rails of the roof and the floor
    rail = big[:, 1] & (np.abs(y) > 1.15)
    along = np.where(big[:, 0], z, x)
    s["ridge"] = np.flatnonzero(rail & ((along * 3.1 + 0.25) % 1.0 < 0.5))
    # Sandwich halves and strings, for a pull along each axis
    s["halves"], s["strings"] = [], []
    for a in range(3):
        b, c = [k for k in range(3) if k != a]
        rim = np.maximum(np.abs(p[:, b]), np.abs(p[:, c])) > 1.15  # the crust side of the slice
        face = np.flatnonzero((np.abs(p[:, a]) > 1.15) & (big[:, b] | big[:, c]) & rim)
        stripe = (p[face, b] + p[face, c]) * 1.55 % 1.0
        s["halves"].append((face, stripe < 0.36, np.sign(p[face, a])))
        four = []
        for sb in (-1, 1):
            for sc in (-1, 1):
                i = np.flatnonzero((p[:, b] * sb > 0.95) & (p[:, c] * sc > 0.95) & (np.abs(p[:, a]) < 1.17))
                low = p[i, 1] - sb * 1.15 if b == 1 else p[i, 1] - sc * 1.15 if c == 1 else p[i, b] * sb - 1.15
                other = p[i, c] * sc if b == 1 else p[i, b] * sb if c == 1 else p[i, c] * sc
                rank = 2.0 * (low > 0) + (other < 1.15)  # the bottom strands are the last to go, so it sags
                four.append((i, p[i, a] / 1.17, rank.astype(np.float32)))
        s["strings"].append([four[k] for k in (3, 0, 2, 1)])
    s.update(plate=1.16, clang=0.0, hiss=0.0, brands=[], cheese=0.0, pulled=np.full(4, 99.0), punch=np.zeros(4), turn=0,
             since=9.0, axis=0, yank=0.0, flow=0.0, shut=0.0)
    return s


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["brands"].clear()
        st["pulled"][:] = 99.0
        st.update(cheese=0.0, plate=1.16)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    pulling = storm > 0.3
    press = max(0.0, 1 - 1.6 * storm)
    quiet = s.calm > 4
    act = 3 if s.drops else min(3, s.opened // 32)
    st["flow"] += beats

    # --- the press ---------------------------------------------------------------------------
    notch = ear.beats % 4
    goal = 0.36 if quiet else NOTCH[notch]
    if ear.beat and not quiet:
        if notch == 3:
            st["hiss"] = 1.0
            if act:
                st["brands"] = st["brands"][-3:] + [[0.0, len(st["brands"]) % 4]]
        elif notch == 0:
            st["clang"] = 1.0
    st["plate"] += (goal - st["plate"]) * (1 - np.exp(-beats / (0.10 if goal < st["plate"] else 0.2)))
    st["hiss"] *= np.exp(-beats / 0.6)
    st["clang"] *= np.exp(-beats / 0.9)
    plate, post, py = st["plate"], st["post"], st["py"]
    if press > 0.01:
        here = 1.0 if act else (st["which"] == 3) | (st["which"] == 0)  # one pair of posts to begin with
        slab = np.abs(py - plate - 0.10) < 0.10
        rows = np.abs(py - plate - 0.34) < 0.035  # the arm behind it
        rgb[post] += c["iron"] * ((slab * 1.25 + rows * 0.7) * press * here * alive)[:, None]
        rgb[st["ridge"]] += c["iron"] * ((0.10 + 1.1 * st["clang"]) * press * alive * (0.35 if quiet else 1))
        # The bread, squeezed flat and springing back
        thick = min(0.52, plate - 0.02)
        tall = np.clip((thick - py) * 30, 0, 1)
        burnt = np.zeros(len(post), np.float32)
        ember = np.zeros(len(post), np.float32)
        for one in st["brands"]:
            one[0] += beats
            bar = np.abs(st["down"] - (one[1] - 1.5) * 0.17) < 0.038
            burnt = np.maximum(burnt, bar)
            ember += bar * np.exp(-one[0] / 1.1)
        if act or quiet:
            level = (0.34 + 0.35 * st["hiss"] + 0.12 * ear.voice) * press * here * alive
            rgb[post] += c["bread"] * (tall * (1 - burnt) * level)[:, None]
            rgb[post] += (0.5 * c["cheese"] + 0.5 * c["melt"]) * (tall * ember * 1.3 * press * s.hero_light)[:, None]
    st["since"] += beats
    note = h.note and st["since"] > 0.42
    if note:
        st["since"] = 0.0
        if quiet:
            st["brands"] = st["brands"][-3:] + [[0.0, st["turn"] % 4]]
            st["turn"] += 1

    # --- cheese comes out at the sides ------------------------------------------------------------
    full = 0.10 + 0.95 * (1 - np.clip(s.togo / 40, 0, 1)) if s.togo < 90 else min(0.6, 0.012 * s.calm)
    full = full if quiet else 0.16 * (act >= 2) * (0.6 + 0.4 * st["hiss"])
    st["cheese"] += (full - st["cheese"]) * (1 - np.exp(-beats / 3.0))
    if st["cheese"] > 0.01 and press > 0.01:
        edge = min(0.52, plate)
        fall = st["down"] - edge + 0.10
        run = 1.05 * st["cheese"] * st["ooze"]
        drip = (fall > 0) * (fall < run) * (st["shell"] > 1.12)
        blob = np.clip(1 - np.abs(fall - run) / 0.09, 0, 1) * (st["shell"] > 1.12) * (run > 0.05)
        rgb[post] *= (1 - drip)[:, None]
        rgb[post] += (c["cheese"] * (0.55 * drip)[:, None] + c["melt"] * (0.9 * blob)[:, None]) * press * alive

    # --- the drop pulls it in two --------------------------------------------------------------------
    order = (0, 2, 0, 1) if s.drops % 2 else (1, 0, 1, 2)
    if s.drop or pulling and order[s.scene % 4] != st["axis"] and ear.beat:
        st["axis"] = order[s.scene % 4]
        st["pulled"][:], st["punch"][:], st["yank"] = 0.0, 1.0, 1.0
    st["yank"] *= np.exp(-beats / 1.0)
    st["pulled"] += beats
    st["punch"] *= np.exp(-beats / 0.5)
    if storm > 0.02:
        a = st["axis"]
        face, char, side = st["halves"][a]
        tug = 0.40 + 0.30 * ear.thump + 0.4 * st["yank"]
        rgb[face] += c["bread"] * (np.where(char, 0, tug) * storm)[:, None]
        rgb[face] += c["crust"] * (char * (0.30 + 0.9 * ear.crack) * storm)[:, None]
    rgb *= s.light

    if pulling:
        if note:
            k = st["turn"] % 4
            st["turn"] += 1
            st["pulled"][k], st["punch"][k] = 0.0, 1.0
        for k, (idx, u, rank) in enumerate(st["strings"][st["axis"]]):
            age = st["pulled"][k]
            if age > LIFE + 0.6:
                continue
            far = np.abs(u)
            wide = 0.95 + 3.2 * far ** 2.2 * np.exp(-age / 3) + 3.8 * np.exp(-age / 0.85)
            lit = np.clip((wide - rank) * 2, 0, 1)
            lump = 0.72 + 0.28 * np.sin(9 * u + (2.2 if st["axis"] != 1 else 5) * st["flow"] + k)
            tip = 0.0
            if age > LIFE:
                gap = (age - LIFE) * 2.0
                lit = np.maximum(lit, 0.6 * (rank < 2)) * (far > gap)
                tip = np.clip(1 - np.abs(far - gap - 0.08) / 0.10, 0, 1)
            hot = st["punch"][k]
            tone = c["cheese"] + (c["melt"] - c["cheese"]) * min(1.0, 0.15 + hot)
            power = storm * s.hero_light
            rgb[idx] *= (1 - 0.8 * lit)[:, None]
            rgb[idx] += tone * (lit * lump * (0.9 + 0.5 * hot) * power)[:, None]
            rgb[idx] += c["melt"] * (np.asarray(tip) * 1.2 * power * np.ones(len(idx)))[:, None]
