"""One gold microphone, and she won't pass it over.

The mic is a hot gold dot on the front face. It swells with the voice, and every syllable
throws a gold shell out along the frame. Purple hands with ragged fingers grow out of the
corners. On each snare the two nearest lunge right along the edge at it, and it slips
round to the next corner, so they close on nothing. Before a drop the hands pull back and only
the dot is left. Then the corner that kept it stamps the cube twice, bam, bam: huge square
gold seals with a cut border, the second far bigger than the first. Under the full break
the stamps come back every bar, swapping sides, or the chase runs flat out. Later on there
are two singers: a second mic, rose gold, always at the opposite corner of the front.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jael, Sister Nancy - Nancy Junglist (Extended)", "artist": "", "bpm": 175, "seconds": 272}
SWATCHES = {"gold": "#ffac00", "hot": "#fff0b4", "rose": "#ff6a4a", "hand": "#6a10ff", "nail": "#f020d8"}

RING = np.array([[-1.15, -1.15], [-1.15, 1.15], [1.15, 1.15], [1.15, -1.15], [-1.15, -1.15]], np.float32)
FRONT = (1, 3, 7, 5)  # the front corners in the order of the ring


def spot(u):
    """A place on the front square, one unit to a side."""
    u %= 4.0
    i = int(u)
    x, y = RING[i] + (RING[i + 1] - RING[i]) * (u - i)
    return np.array([x, y, 1.15], np.float32)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    lane = cube.rng.random(len(cube.runs))
    finger = 0.55 + 0.45 * cube.rng.random(len(cube.runs))
    hands, seals = [], []
    for c in cube.corner_xyz * (1.15 / 1.3):
        off = np.sort(np.abs(xyz - c), axis=1)
        mine = np.flatnonzero((off[:, 1] < 0.24) & (lane[run] < 0.6))
        hands.append((mine, off[mine, 2], finger[run[mine]].astype(np.float32)))
        seals.append(off[:, 2])
    return {"voice": Hero("voice", 300, 1200), "score": Score(), "xyz": xyz, "hands": hands, "seals": seals,
            "face": np.flatnonzero(xyz[:, 2] > 0.9),
            "front": np.where(xyz[:, 2] > 0.9, 1.0, 0.5).astype(np.float32),
            "reach": np.zeros(8), "lunge": 9.0, "target": 1, "at": 1.0, "to": 1.0, "n": 0, "snares": 0,
            "since": 9.0, "stamps": [], "due": [], "shells": [], "side": 0}


def render(f, rgb):
    st, c, xyz, dt = f.state, f.colour, f.state["xyz"], f.dt
    v = st["voice"]
    s = st["score"].follow(f, v)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["stamps"], st["due"], st["shells"] = [], [], []
        st["n"], st["since"], st["at"], st["to"] = 0, 9.0, 1.0, 1.0
    drive = s.drive
    hold = float(np.clip((8 - s.togo) / 7, 0, 1))  # the hands let go before a drop
    st["since"] += beats
    st["lunge"] += beats
    duo = s.drops >= 3

    # Beats counted from the drop
    if s.drop:
        st["n"], st["since"] = 0, 0.0
        st["at"] = st["to"] = float(np.round(st["at"]))
        home = FRONT[int(st["at"]) % 4]
        st["stamps"] = []
        st["due"] = [[0.0, home, 1.55], [1.0, home, 2.45]]
    elif ear.beat and st["since"] > 0.5:
        st["n"] += 1
        st["since"] = min(st["since"], 9.0)
        chase = s.scene % 2 == 1
        if s.drops and drive > 0.55 and hold < 0.3 and st["n"] % 4 == 0 and st["n"] >= 4:
            if not chase:
                st["side"] += 1
                home = FRONT[int(round(st["to"])) % 4]
                st["due"] = [[0.0, home, 1.3], [1.0, home, 2.05]]
            elif st["n"] % 8 == 0:
                home = FRONT[int(round(st["to"])) % 4]
                st["due"] = [[0.0, home, 1.3]]

    # The snare: hands lunge, the mic is already gone
    if ear.snap and st["lunge"] > 0.85 and hold < 0.5:
        st["lunge"] = 0.0
        st["snares"] += 1
        st["target"] = int(round(st["to"])) % 4
        if drive > 0.5 or st["snares"] % 4 == 0:
            way = 1 if (st["snares"] // 8) % 2 == 0 else -1
            st["to"] = float(np.round(st["to"])) + way
    st["at"] += (st["to"] - st["at"]) * (1 - np.exp(-beats / 0.17))
    if abs(st["to"]) > 400:
        st["at"], st["to"] = st["at"] % 4, st["to"] % 4

    # --- hands -------------------------------------------------------------------
    go = st["lunge"]
    snatch = np.clip(go / 0.18, 0, 1) * np.exp(-max(0.0, go - 0.3) / 0.4)
    mic = int(round(st["at"])) % 4
    near = (FRONT[(st["target"] + 1) % 4], FRONT[(st["target"] - 1) % 4])
    rest = (0.22 + 0.20 * ear.rumble + 0.34 * ear.thump * drive) * (1 - hold)
    for k, (mine, far, finger) in enumerate(st["hands"]):
        want = rest + (snatch * (1.75 if k in near else 0.55) * (0.45 + 0.55 * drive)) * (1 - hold)
        if k == FRONT[mic]:
            want *= 0.3
        st["reach"][k] += (want - st["reach"][k]) * (1 - np.exp(-beats / (0.06 if want > st["reach"][k] else 0.25)))
        size = st["reach"][k]
        if size < 0.03:
            continue
        gap = size * finger - far
        body = np.clip(gap / 0.03, 0, 1)
        nail = body * np.clip(1.6 - gap / 0.11, 0, 1)
        power = (0.40 + 0.35 * drive) * alive * st["front"][mine]
        rgb[mine] += c["hand"] * (body * power)[:, None] + c["nail"] * (nail * power * 1.25)[:, None]

    # --- bam, bam ----------------------------------------------------------------
    for one in st["due"]:
        one[0] -= beats
    for one in [d for d in st["due"] if d[0] <= 0.0]:
        st["due"].remove(one)
        st["stamps"] = st["stamps"][-1:] + [[0.0, one[1], one[2], duo and st["side"] % 2 == 1]]
    for one in st["stamps"]:
        far, size = st["seals"][one[1]], one[2]
        ink = np.clip((size * 0.60 - far) / 0.03, 0, 1) + np.clip((size * 0.13 - np.abs(far - size * 0.86)) / 0.03, 0, 1)
        fresh = np.exp(-one[0] / 0.55)
        left = max(0.0, 1 - one[0] / 2.3)
        if left > 0:
            tone = c["rose"] if one[3] else c["gold"]
            on = np.flatnonzero(ink > 0)
            ink = ink[on]
            rgb[on] = (rgb[on] * (1 - 0.85 * ink * left)[:, None]
                       + (tone * (0.38 * left + 0.75 * fresh) + c["hot"] * (fresh**2 * 0.25)) * ink[:, None])
        one[0] += beats
    st["stamps"] = [one for one in st["stamps"] if one[0] < 2.3]

    # --- syllables ---------------------------------------------------------------
    face = st["face"]
    near = xyz[face]
    glow = np.zeros((len(face), 3), np.float32)
    places = [(spot(st["at"]), c["gold"])]
    if duo:
        places.append((spot(st["at"] + 2), c["rose"]))
    if v.note and v.since == 0:
        st["shells"] = st["shells"][-1:] + [[0.0, places[len(st["shells"]) % len(places)][0]]]
    for one in st["shells"]:
        one[0] += beats
        out = np.sqrt(np.square(near - one[1]).sum(axis=1))
        ring = np.clip(1.5 - np.abs(out - 0.4 - 1.15 * one[0]) / 0.09, 0, 1)
        glow += c["gold"] * (ring * max(0.0, 1 - one[0] / 1.6) * 0.6 * alive)[:, None]
    st["shells"] = [one for one in st["shells"] if one[0] < 1.6]
    rgb *= s.light
    glow = glow * s.light + rgb[face]

    # --- the mic -----------------------------------------------------------------
    size = 0.32 + 0.20 * v.level * (1 - 0.6 * hold)
    for place, tone in places:
        out = np.sqrt(np.square(near - place).sum(axis=1))
        glow *= np.clip((out - size - 0.12) / 0.15, 0.03, 1)[:, None]
        ball = np.clip((size - out) / 0.04, 0, 1)
        core = np.clip((size * 0.7 - out) / 0.05, 0, 1)
        shine = (0.75 + 0.5 * v.level) * max(alive, 0.3) * max(s.hero_light, 0.35 * hold)
        glow += (tone * (ball * (1 - 0.6 * core))[:, None] + c["hot"] * (core * 0.9)[:, None]) * shine
    rgb[face] = glow
