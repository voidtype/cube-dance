"""One sea with two levels. A thin black seam cuts the cube in half: jade water stands brim-high on one side,
plum lies ankle-low on the other, and each laps to its own hand of the piano, every note dropping a ring into
its own water. When the drums run, the kick heaves the plum and the snare heaves the jade. Before a drop both
drain and the seam gapes. The drop breaks it: the two pour through each other in long fingers, and settle swapped.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "The Schism", "artist": "Haywyre", "bpm": 180.0, "seconds": 319}
SWATCHES = {"jade": "#00d890", "deepjade": "#004a3c", "plum": "#c0189a", "deepplum": "#480048", "foam": "#eafff6",
            "petal": "#ffd0f0"}


def setup(cube):
    at = Place(cube)
    row = np.floor((at.y + 1) * 3.0) + np.floor((at.z + 1) * 1.5)
    return {
        "right": Hero("stab", 420, 1700), "left": Hero("stab", 130, 420), "score": Score(), "at": at,
        "xyz": np.stack((at.x, at.y, at.z), 1).astype(np.float32),
        "near": np.where(at.z > 0.8, 1.0, np.where(at.z > -0.8, 0.42, 0.22)).astype(np.float32),
        "finger": (0.55 * np.where(row % 2 == 0, 1, -1)).astype(np.float32),
        "side": -1.0, "pour": 1.0, "heave": np.zeros(2), "speed": np.zeros(2), "low": np.array([0.7, -0.65]),
        "rings": [], "gape": 0.0, "time": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    at, near, right, left = st["at"], st["near"], st["right"], st["left"]
    if f.discontinuity:
        st["rings"].clear()
        st["heave"][:] = st["speed"][:] = 0
        st.update(pour=1.0, gape=0.0)
    s = st["score"].follow(f, right)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    left.hear(f.audio, ear, dt, s.span)
    way = 0 if f.freeze else 1
    alive = min(1.0, 3 * f.energy)
    rough = max(s.storm if s.since < 900 else 0.0, 0.8 * s.drive)
    build = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 90 else 0.0
    st["time"] += way * beats
    if s.drop:
        st["side"], st["pour"] = -st["side"], 0.0
        st["rings"].clear()
    st["pour"] = min(1.0, st["pour"] + way * beats / 8)
    st["gape"] += (build - st["gape"]) * (1 - np.exp(-dt / (0.04 if build < st["gape"] else 0.2)))
    side, pour, gape = st["side"], st["pour"], st["gape"]  # side: where the jade is, or is going
    burst = float(np.exp(-s.since / 5)) if s.drops else 0.0

    # --- how high each water stands. Springs, so a shove sloshes
    shove = np.array([right.note * 0.8 * (1 - 0.6 * rough) + ear.snap * 2.6 * rough,
                      left.note * 0.9 * (1 - 0.6 * rough) + ear.kick * 3.4 * rough])
    st["speed"] += shove - (26 * st["heave"] + 4.5 * st["speed"]) * min(dt, 0.04)
    st["heave"] += st["speed"] * min(dt, 0.04)
    st["heave"] = np.clip(st["heave"], -0.45, 0.6)
    goal = np.array([0.72 - 0.10 * rough, -0.66 + 0.42 * rough]) * (1 - gape) - 0.98 * gape
    goal = goal + burst * np.array([0.35, 0.55])
    st["low"] += (goal - st["low"]) * (1 - np.exp(-dt / (0.08 if burst > 0.6 else 0.35)))
    act = s.scene % 3 if s.drops else 0
    x, y = at.x, at.y
    if act == 1:  # one long swell runs right across both
        wave = (0.10 + 0.26 * rough) * np.sin(TAU * (0.35 * x + 0.12 * at.z - st["time"] / 8))
    elif act == 2:  # the whole sea seesaws
        wave = 0.42 * rough * x * np.sin(TAU * st["time"] / 16)
    else:
        wave = (0.04 + 0.09 * rough) * np.sin(TAU * (0.9 * x + 0.5 * at.z - st["time"] / 4))
    levels = st["low"] + st["heave"]

    # --- whose water is it here? From the broken seam outwards, in fingers
    edge = -0.9 + 2.8 * pour if pour < 1 else 9.0
    crossed = np.clip((edge - (1.2 * np.abs(x) + st["finger"] * 1.2)) * 8, 0, 1) if pour < 1 else 1.0
    home = np.clip(x * side * 40 + 0.5, 0, 1)  # one on the jade's side once it has settled
    jade = home * crossed + (1 - home) * (1 - crossed)

    # --- rings, one a note, each only in its own water
    for hand, hero in enumerate((right, left)):
        if hero.note:
            where = side if hand == 0 else -side
            st["rings"] = st["rings"][-4:] + [[0.0, hand, np.array([where * (0.55 + 0.4 * hero.pitch), levels[hand], 1.0], np.float32)]]
    for ring in st["rings"]:
        ring[0] += beats * 0.9
    st["rings"] = [r for r in st["rings"] if r[0] < 2.6]

    seam = np.clip((np.abs(x) - 0.05 - 0.55 * gape) * 30, 0, 1) if pour >= 1 else 1.0
    pairs = (("jade", "deepjade", "foam", jade, right, ear.crack), ("plum", "deepplum", "petal", 1 - jade, left, ear.thump))
    for hand, (main, deep, top, mine, hero, hit) in enumerate(pairs):
        on = np.flatnonzero((mine > 0.01) & (y < levels[hand] + wave + 0.4))  # work only where this water can be
        mine, close, under = mine[on], near[on], (levels[hand] + wave - y)[on]
        wet = np.clip(under * 14, 0, 1) * mine * close
        skin = np.clip((0.13 + 0.07 * hero.level + 0.05 * rough - np.abs(under)) * 14, 0, 1) * mine
        ripple = np.zeros(len(on), np.float32)
        for age, whose, middle in st["rings"]:
            if whose == hand:
                far = np.sqrt(np.square(st["xyz"][on] - middle).sum(axis=1))
                ripple += np.clip(1.6 - np.abs(far - age) * 9, 0, 1) * (1 - age / 2.6)
        # currents: broad dark and light bands, sliding down one side and along the floor
        band = np.sin(TAU * (0.8 * under + 0.45 * np.abs(x[on]) - st["time"] / 8))
        band = np.clip(band * 6 - 2.6, 0, 1)
        shine = 0.13 + 0.30 * rough + 0.42 * hit * rough + 0.35 * burst
        lit = shine * band + 0.16 * np.clip(1 - under / 0.5, 0, 1) + (0.75 + 0.3 * hero.level) * np.minimum(ripple, 1)
        water = c[deep] * (wet * (0.26 + 0.12 * rough) * (1 - 0.6 * gape))[:, None]
        water += c[main] * (wet * lit * (1 - 0.7 * gape))[:, None]
        water *= (1 - 0.7 * skin)[:, None]
        glow = (0.60 + 0.45 * hero.level) * (1 - 0.6 * gape)
        water += (c[main] + (c[top] - c[main]) * min(1.0, 0.25 + 0.6 * hero.level)) * (skin * glow * close)[:, None]
        rgb[on] += water
    if pour < 1:  # white water wherever the two are tearing past each other
        torn = np.clip(1 - np.abs(edge - (1.2 * np.abs(x) + st["finger"] * 1.2)) * 3.2, 0, 1)
        rgb += c["foam"] * (torn * near * (1 - pour) * 1.1)[:, None]
    if np.ndim(seam):
        rgb *= seam[:, None]
    rgb *= s.hero_light * alive
