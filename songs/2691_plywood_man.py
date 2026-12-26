"""The dummy in the window. A buttery lamp-lit blind hangs over the front, all hard slats, with a man's black
profile cut out of it: brow, nose, lips and chin bite into whichever front post he faces. He turns his head
every eight bars and a page every two, at home all evening. Behind him it's wet slate blue, and a copper
dot, one hop for every note of the voice, is out over the roof beams, down the front and round again.

The drop is a shot through the blind. The light tears open from the hole, and there was only ever a flat
plywood cut-out, turning on a gramophone. It cuts the frame as one thin upright sheet and its shadow opens
and shuts the front beams, quicker and quicker, until the next shot stops it dead. The second time there are two of them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Alibi (Enei Remix)", "artist": "SpectraSoul", "bpm": 174.0, "seconds": 272}
SWATCHES = {"butter": "#ffc53d", "slate": "#1d4f96", "copper": "#ff4a14", "ply": "#ff9a4a", "flash": "#fff6e4"}
SLATS = 13
LOOKS = (1.0, 0.45, -0.7, -1.0, -0.35, 0.8)              # which way he faces, one look after another
SHOTS = ((0.42, 1.0), (-0.5, -1.0), (-1.0, 0.25), (1.0, -0.2))   # where each bullet comes through, on the front
WAY = (2, 6, 7, 3, 1, 0)                                 # the copper dot's round
# How far the face sticks out at each height, from the chin up
HEIGHT = (0.10, 0.13, 0.22, 0.25, 0.27, 0.33, 0.345, 0.355, 0.41, 0.43, 0.46, 0.50, 0.63, 0.66, 0.70, 0.77, 0.80)
FACE = (0.00, 0.62, 0.62, 0.10, 0.62, 0.62, 0.15, 0.62, 0.55, 0.15, 1.20, 1.15, 0.20, 0.20, 0.72, 0.60, 0.00)


def bar(v, low, high, side=0.015):
    return np.clip((v - low) / side + 0.5, 0, 1) * np.clip((high - v) / side + 0.5, 0, 1)


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > 0.70)
    x, y, up = g.x[front], g.y[front], g.up[front]
    post = np.abs(x) > 0.70
    beam = np.abs(y) > 0.70
    walk = [cube.route(a, b) for a, b in zip(WAY, WAY[1:] + WAY[:1])]
    dot = np.concatenate([i for i, _ in walk])
    along = np.concatenate([p + n for n, (_, p) in enumerate(walk)])
    slat = np.floor(up * SLATS).astype(int)
    rng = cube.rng
    back = np.flatnonzero((g.z < -0.70) & ((np.abs(g.x) > 0.70) | (g.y > 0.70)))
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": g, "front": front, "x": x, "y": y, "up": up,
            "post": post, "beam": beam, "slat": slat, "frac": up * SLATS - slat, "face": np.interp(up, HEIGHT, FACE),
            "gone": [np.linalg.norm(np.stack((x - a, y - b), 1), axis=1) for a, b in SHOTS],
            "shred": rng.random((2, SLATS + 1))[(x > 0).astype(int), slat], "jag": 0.25 * g.lane[front],
            "dot": dot, "along": along, "back": back, "lane": g.lane[back], "wet": g.up[back],
            "px": g.x.astype(np.float32), "pz": g.z.astype(np.float32),
            "clock": 0.0, "look": 1.0, "torn": False, "cover": 1.0, "shot": 9.0, "which": 0, "spin": 0.0, "going": 0.0,
            "scene": 0, "place": 1.8, "goal": 1.8, "holes": [], "flap": 0.0, "page": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(torn=False, cover=1.0, shot=99.0, holes=[], spin=0.0, going=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["shot"] += beats
    st["flap"] = 1.0 if ear.beat else st["flap"] * np.exp(-beats / 0.5)
    flap = st["flap"] * s.drive
    x, y, up, post, beam = st["x"], st["y"], st["up"], st["post"], st["beam"]
    front = st["front"]

    # --- the shot, and a new blind once things have calmed down ----------------------------
    if s.drop:
        st.update(torn=True, shot=0.0, which=0 if s.drops % 2 else 1, spin=0.25, going=0.0, scene=s.scene, holes=[])
    elif st["torn"] and s.scene != st["scene"] and s.since > 8:
        st.update(shot=0.0, which=(st["which"] + 1) % len(SHOTS), going=0.0, spin=0.25, scene=s.scene)
    if st["torn"] and s.calm > 8:
        st.update(torn=False, cover=0.0)
    if not st["torn"]:
        st["cover"] = min(1.0, st["cover"] + beats / 14)
    torn, shot = st["torn"], st["shot"]
    far = st["gone"][st["which"]] + st["jag"]

    # --- wet roofs behind ---------------------------------------------------------------------
    back, wet, lane = st["back"], st["wet"], st["lane"]
    rain = (wet * 1.4 + lane * 7 + st["clock"] * (0.10 + 0.08 * lane)) % 1.0
    rgb[back] += c["slate"] * ((0.16 + 0.85 * (rain < 0.13) * (lane < 0.7)) * alive * (0.35 if torn else 1.0))[:, None]

    # --- the man at home ------------------------------------------------------------------------
    st["look"] += (LOOKS[int(st["clock"] // 32) % len(LOOKS)] - st["look"]) * (1 - np.exp(-beats / 1.6))
    look = st["look"]
    if not torn or shot < 4:
        side = np.where(x > 0, 1.0, -1.0)
        turned_to = np.clip(side * look, 0, 1)
        cut = np.where(post, np.abs(x) < 0.70 + 0.27 * st["face"] * turned_to * (st["face"] > 0.05), False)
        skull = np.abs(x - 0.10 * look) < 0.50                  # his head covers the roof beam
        coat = np.abs(x + 0.06 * look) < 0.60                   # and his shoulders the floor beam
        black = np.where(beam & ~post, np.where(y > 0, skull, coat), cut & ~beam)
        width = 0.66 - 0.30 * flap                              # the slats rattle on the beat
        light = np.where(beam & ~post, 1.0, st["frac"] < width) * ~black
        light = light * (0.56 + 0.08 * np.sin(st["clock"] * 0.7) + 0.12 * flap)
        light *= 1 - up < st["cover"]                           # a new one is pulled down from the top
        if torn:
            light *= far > 0.45 + 1.3 * shot
        rgb[front] += c["butter"] * (light * alive)[:, None]
        # A page goes over in his lap
        page = st["clock"] % 8
        if page < 1.2 and not torn:
            at = 0.5 - page / 1.2
            rgb[front] += c["butter"] * (0.8 * (beam & ~post & (y < 0)) * bar(x, at - 0.07, at + 0.07) * alive)[:, None]

    # --- plywood on a gramophone --------------------------------------------------------------------
    if torn:
        st["going"] += beats
        rate = min(0.30, 0.045 * 2 ** (st["going"] / 9)) * (0.4 + 0.6 * s.drive)
        st["spin"] += rate * beats * min(1.0, max(0.0, (shot - 1.5) / 3))
        shown = min(1.0, 3 * shot)
        # The lamp is still on behind it, so its shadow opens and shuts the front
        wide = 0.98 * abs(np.cos(TAU * st["spin"]))
        gleam = (beam & ~post) * (np.abs(x) > wide) * 1.1
        # and what's left of the blind hangs in shreds
        keep = 0.50 if s.drops < 2 else 0.34
        swing = 0.06 * np.sin(TAU * st["clock"] / 4 + 20 * st["shred"])
        rags = post & ~beam & (st["shred"] < keep) & (st["frac"] + swing > 0.15) & (st["frac"] + swing < 0.72)
        gleam = gleam + rags * (0.55 + 0.45 * flap)
        rgb[front] += c["butter"] * (gleam * (far < 0.1 + 1.3 * shot) * shown * alive)[:, None]
        for n in range(2 if s.drops >= 2 else 1):
            angle = TAU * (st["spin"] * (1 if n == 0 else -1) + 0.02 + 0.25 * n)
            a, b = np.float32(np.cos(angle)), np.float32(np.sin(angle))
            gap = np.abs(st["pz"] * a - st["px"] * b)
            sheet = np.flatnonzero(gap < 0.34)
            hard = np.clip((0.21 - gap[sheet]) * 40, 0, 1)
            rgb[sheet] *= 1 - 0.95 * shown                          # a dark margin, so its edge is sharp
            rgb[sheet] += c["copper" if n else "ply"] * (hard * shown * (1.0 + 0.4 * flap))[:, None]
        if ear.snap and s.drive > 0.5 and shot > 2:             # more holes
            rng = f.cube.rng
            on_post = rng.random() < 0.6
            a, b = rng.choice((-0.86, 0.86)), rng.uniform(-0.65, 0.65)
            st["holes"] = st["holes"][-2:] + [[0.0, *((a, b) if on_post else (b, a))]]
        for one in st["holes"]:
            one[0] += beats
            r = np.hypot(x - one[1], y - one[2])
            mark = (r < 0.17) * np.exp(-one[0] / 0.35) * 0.9
            ring = (r > 0.17) * (r < 0.24) * np.exp(-one[0] / 1.5) * 0.7
            rgb[front] += c["flash"] * mark[:, None] + c["copper"] * ring[:, None]
        st["holes"] = [one for one in st["holes"] if one[0] < 5]
    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- the tear ------------------------------------------------------------------------------------
    if torn and shot < 4:
        edge = 0.45 + 1.3 * shot
        rip = bar(far, edge - 0.45, edge, 0.03) * np.clip((4 - shot) / 2, 0, 1)
        burn = bar(far, edge - 1.5, edge - 0.45, 0.03) * np.exp(-shot / 1.6)
        rgb[front] *= (1 - 0.8 * burn)[:, None]
        rgb[front] += c["flash"] * rip[:, None] + c["copper"] * burn[:, None]

    # --- out over the roofs ------------------------------------------------------------------------------
    if h.note:
        st["goal"] += 0.24 if not torn else 0.40
    st["goal"] += beats * 0.012
    st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / 0.28))
    many = 2 if torn else 1
    lap = len(WAY)
    behind = (st["place"] - st["along"] + 0.12) % (lap / many)
    hot = (behind < 0.20) * 1.0
    tail = np.clip(1 - (behind - 0.20) / 0.45, 0, 1) * (behind >= 0.20) * 0.5
    dot = st["dot"]
    near = np.flatnonzero(behind < 0.65)
    rgb[dot[near]] *= 0.15                                       # it stands out against the blind
    shine = (hot + tail)[near] * (0.75 + 0.45 * h.level) * s.hero_light * alive
    rgb[dot[near]] = np.maximum(rgb[dot[near]], c["copper"] * shine[:, None])
