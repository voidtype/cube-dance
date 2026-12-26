"""Crown shyness: tall trees that grow as near as they can and stop, a hand's width apart. Emerald climbs the front
trunks, then leafy plates spread over the frame toward each other, slower and slower, until only thin crooked
rivers of sky are left between them. Wind rocks the crowns and the gaps move with them but never close. Each
chord makes two neighbours flush and lean in, so close, then stop. At the drop noon comes straight down
through the cracks, a sliver first and then, four bars in, all of it: the crowns fall into shadow and the rivers burn gold, a jigsaw of light swaying on the beat."""
import numpy as np
from cube_dance.songkit import Hero, Score, TAU

API = 1
SONG = {"title": "Feel So Close - Extended Mix", "artist": "Calvin Harris", "bpm": 127.98, "seconds": 330}
SWATCHES = {"emerald": "#00a838", "lime": "#8cf020", "moss": "#0a5a20", "sky": "#1c78ff", "noon": "#ffd060", "white": "#fff6d8"}
CROWNS = 22


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    # Crowns stand on the frame itself, well apart, more of them at the front
    rank = cube.rng.random(cube.n) * np.where(p[:, 2] > 1, 1.0, 0.75)
    pick = [int(np.argmax(rank))]
    far = np.linalg.norm(p - p[pick[0]], axis=1)
    for _ in range(CROWNS - 1):
        pick.append(int(np.argmax(far * (0.8 + 0.2 * rank) * np.where(p[:, 2] > 0.9, 1.25, 1.0))))
        far = np.minimum(far, np.linalg.norm(p - p[pick[-1]], axis=1))
    at = p[pick]
    d = np.linalg.norm(p[:, None] - at[None], axis=2)
    order = np.argsort(d, axis=1)[:, :2]
    one, two = order[:, 0], order[:, 1]
    i = np.arange(cube.n)
    d1, d2 = d[i, one], d[i, two]
    lean = (p - at[two]) / (d2[:, None] + 1e-3) - (p - at[one]) / (d1[:, None] + 1e-3)  # how the gap moves when it's rocked
    near = np.linalg.norm(at[:, None] - at[None], axis=2) + 9 * np.eye(CROWNS)
    front = np.flatnonzero(at[:, 2] > 0.8)
    pairs = [(int(a), int(near[a].argmin())) for a in front]
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "one": one, "two": two, "d1": d1.astype(np.float32),
            "gap": ((d2 - d1) / 2).astype(np.float32), "lean": (lean / 2).astype(np.float32), "y": cube.xyz01[:, 1].astype(np.float32),
            "x": p[:, 0], "z": p[:, 2], "pairs": pairs, "flush": np.zeros(CROWNS), "shade": cube.rng.permutation(CROWNS),
            "vein": (0.16 + 0.84 * (np.sin(d1 * 46) > 0.1)).astype(np.float32), "wind": 0.0, "gust": 0.0, "way": 1.0,
            "grow": 0.0, "noon": 0.0, "turn": 0, "sun": 9.0, "burn": 0.0, "wide": 1.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(noon=0.0, sun=9.0, grow=0.3)
        st["flush"][:] = 0
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) if s.drops else 0.0
    hold = float(np.clip(s.togo / 8, 0, 1))

    # --- wind: a slow rock, and a shove from every kick ---------------------------
    if ear.beat:
        st["way"] = -st["way"]
        st["gust"] = 1.0
    st["gust"] *= np.exp(-beats / 0.5)
    st["wind"] += beats * (0.05 + 0.05 * s.drive)
    rock = (0.10 + 0.05 * s.drive) * np.sin(TAU * st["wind"] + 0.7 * st["x"]) + 0.10 * st["way"] * st["gust"] * s.drive
    gap = st["gap"] + st["lean"][:, 0] * rock + st["lean"][:, 1] * 0.07 * np.sin(TAU * st["wind"] * 0.7 + 1.0 + st["z"])
    gap = np.abs(gap)

    # --- a chord: two neighbours flush and lean in -----------------------------------
    st["flush"] *= np.exp(-beats / 0.9)
    if h.note:
        st["turn"] += 1
        a, b = st["pairs"][st["turn"] * 3 % len(st["pairs"])]
        st["flush"][[a, b]] = 1.0
        st["burn"] = 1.0
    st["burn"] *= np.exp(-beats / 0.6)
    flush = st["flush"][st["one"]]

    # --- growing: quick at first, then slower and slower, and it stops ---------------------
    goal = (0.45 + 0.55 * s.drive) if s.opened or s.drive < 0.3 else 0.5
    st["grow"] += (goal - st["grow"]) * (1 - np.exp(-beats / 12))
    size = st["grow"] * (0.25 + 0.75 * hold)
    # The crowns leaf out in turns, a third of them at a time, so there's always bare wood
    out = (st["shade"] + int(s.scene) * 5) % 3 != 0
    leafy = (0.05 + 0.95 * out)[st["one"]]
    river = 0.055 + 0.02 * st["burn"]
    crown = np.clip((0.78 * size * leafy + 0.12 * flush - st["d1"]) * 14, 0, 1) * np.clip((gap - river) * 40, 0, 1)
    rim = crown * np.clip((river + 0.075 - gap) * 40, 0, 1)
    body = crown * st["vein"] * (0.30 + 0.25 * st["gust"] * s.drive + 0.8 * flush) * (1 - 0.8 * storm)
    water = np.clip((river - gap) * 60, 0, 1)

    # --- noon ----------------------------------------------------------------------------
    if s.drop:
        st["sun"], st["noon"], st["wide"] = 0.0, 1.0, 0.0 if s.drops == 1 else 1.0
    elif st["wide"] < 0.5 and ear.beat and 15 <= s.since < 40:  # the sun gets right overhead
        st["sun"], st["noon"], st["wide"] = 0.0, 1.0, 1.0
    st["sun"] += beats
    st["noon"] += (storm - st["noon"]) * (1 - np.exp(-beats / 2)) if st["sun"] > 2 else 0.0
    noon = st["noon"]
    dim = alive * (0.35 + 0.65 * hold)
    rgb += c["emerald"] * (body * dim)[:, None] + c["lime"] * ((0.6 * rim * (1 - 0.5 * noon) + 0.7 * crown * flush) * dim)[:, None]
    rgb += c["sky"] * (water * (0.30 + 0.45 * h.level + 0.25 * st["burn"]) * (1 - noon) * dim)[:, None]
    # Trunks: the two front posts, sap pushed up by every kick
    trunk = np.clip(1 - np.abs(y - 1.15 * (1 - st["gust"])) / 0.16, 0, 1) * f.cube.posts * (st["z"] > 0)
    rgb += c["lime"] * (trunk * s.drive * (1 - 0.7 * noon) * dim * 0.9)[:, None]
    rgb *= s.light

    if noon > 0.01:
        # Light through the cracks: wide on the chord, falling as bright bars all the way to the floor
        reach = 0.115 + 0.05 * st["wide"] + 0.05 * st["burn"] + 0.04 * st["gust"]
        crack = np.clip((reach - gap) * 30, 0, 1)
        fall = np.clip((y - 1 + 1.6 * st["sun"]) * 8, 0, 1)
        bars = 0.45 + 0.55 * np.clip(3 * np.sin(TAU * (y * 1.5 + st["wind"] * 5)) + 1.2, 0, 1)
        hot = np.clip((reach * 0.45 - gap) * 30, 0, 1) * (0.4 + 0.6 * st["burn"])
        shine = crack * fall * bars * noon * alive * (0.55 + 0.25 * st["wide"] + 0.35 * st["gust"])
        rgb += c["noon"] * (shine * (1 - 0.6 * hot))[:, None] + c["white"] * (shine * hot)[:, None]
        if s.drops >= 2:  # later noons bring the floor its own pool of light
            pool = (y < 0.16) * crack * st["burn"]
            rgb += c["white"] * (pool * noon * alive * 0.6)[:, None]
