"""A horned sea mine. A black iron ball hangs in murky teal water: a hole in the light with red horns, sliding round
the front square. Every growl of the bass rolls it one horn further, to the next corner or the middle of the next edge.
The water is a net of hard teal bars, and each kick sends a pressure wave out of the mine that shoves the bars aside as
it passes. On the snare the cube is a mine itself: red horns shoot out of its corners. The drop is contact: one white
dot, half a beat of nothing, then a shock front that bends the whole net outwards. Later drops bring a second mine.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "05 - Contact (Noisia Remix)", "artist": "", "bpm": 172.0, "seconds": 350}
SWATCHES = {"murk": "#007a78", "net": "#00c9b4", "iron": "#5f8fa8", "horn": "#ff1408", "flash": "#f2fff8", "blast": "#ff7a1c"}
SIZE = 0.60  # the ball, in metres


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    each = np.arange(cube.n)
    front = np.clip(0.62 + 0.38 * at.z, 0.3, 1).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "p": p, "xyz": [p[:, k].copy() for k in range(3)], "side": np.sign(p[:, 0] * p[:, 1]), "axis": axis, "each": each,
            "u": p[each, axis], "front": front, "bite": at.gaps.min(axis=1).astype(np.float32) * 2.6,
            "place": 1.0, "goal": 1, "wait": 0.0, "shells": [], "flow": 0.0, "horns": 0.0, "swell": 0.0, "count": 0, "tide": 0.0, "slant": False, "touch": spot(1.0)}


def spot(place):
    """Eight stops round the front square: corners at odd numbers, middles of edges at even ones."""
    a = place * np.pi / 4
    c, s = np.cos(a), np.sin(a)
    return np.array([np.clip(1.5 * c, -1.06, 1.06) * 1.12, np.clip(1.5 * s, -1.06, 1.06) * 1.12, 1.25], np.float32)


def far(xyz, at):
    """Metres from every light to one place."""
    a, b, c = xyz[0] - at[0], xyz[1] - at[1], xyz[2] - at[2]
    return np.sqrt(a * a + b * b + c * c)


def add(rgb, tone, amount):
    rgb += tone * amount[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p, u = s.ear, st["p"], st["u"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["shells"].clear()
        st["horns"] = 0.0
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    scene = s.scene % 4
    twin = storm > 0.5 and (scene == 2 or s.drops >= 2 and scene != 1)

    # The mine: hangs and drifts in a breakdown, lunges one stop for each bass note when the beat is on
    st["wait"] -= beats
    st["tide"] += beats * 0.10
    if h.note and drive > 0.4 and st["wait"] <= 0:
        st["count"] += 1
        st["goal"] += -1 if s.scene % 2 else 1
        st["wait"] = 0.85
    if drive < 0.4:
        st["place"] += beats * 0.11
        st["goal"] = round(st["place"])
    else:
        st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / 0.16))
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-beats / 0.12))
    m = spot(st["place"])
    m[1] += 0.05 * np.sin(st["tide"] * 9)
    mines = [m, m * np.array([-1, -1, 1], np.float32)] if twin else [m]
    dist = [far(st["xyz"], at) for at in mines]

    # Pressure waves: [centre, beats old, strength]
    if s.drop:
        touch = spot(st["place"] + 0.9)
        st["shells"] = [[touch, -0.5, 2.2]]
        st["touch"] = touch
    elif ear.beat and drive > 0.4 and s.since > 1.5:
        st["shells"] = st["shells"][-2:] + [[mines[ear.beats % len(mines)].copy(), 0.0, 0.8 + 0.4 * storm]]
    shove = np.zeros_like(u)
    front_light = np.zeros_like(u)
    for shell in st["shells"]:
        shell[1] += beats
        if shell[1] <= 0:
            continue
        r = far(st["xyz"], shell[0])
        reach = shell[1] * (1.7 if shell[2] < 2 else 1.25)
        wave = np.clip(1 - np.abs(r - reach) / (0.26 + 0.14 * shell[2]), 0, 1)
        fade = np.exp(-shell[1] / (1.3 if shell[2] < 2 else 2.6)) * shell[2]
        shove += wave * (u - shell[0][st["axis"]]) / np.maximum(r, 0.2) * 0.33 * fade
        front_light = np.maximum(front_light, wave * min(1.0, 1.1 * fade))
    st["shells"] = [x for x in st["shells"] if x[1] < (2.6 if x[2] < 2 else 4.0)]

    # The water. Quiet: slow blots of murk. Loud: a net of bars that the waves push about
    quiet = 1 - min(1.0, drive * 1.3)
    if quiet > 0.02:
        t = st["tide"]
        blot = np.sin(2.3 * p[:, 0] + 3.1 * t) + np.sin(2.9 * p[:, 1] - 2.3 * t + 1.4 * p[:, 2]) + np.sin(1.9 * p[:, 2] + 1.7 * t)
        add(rgb, c["murk"], np.clip(blot * 1.6 - 0.2, 0, 1) * (0.42 * quiet * alive) * st["front"])
        # the chain it hangs from: links running up out of the water
        links = (np.abs(g.x - np.sign(m[0] + 1e-6)) < 0.3) & g.post & (g.z > 0) & (p[:, 1] < m[1]) & ((p[:, 1] * 5 + 2 * t) % 1 < 0.45)
        add(rgb, c["iron"], links * (0.5 * quiet * alive))
    if drive > 0.05:
        st["flow"] += beats * (0.0, 0.35, 0.0, -0.6)[scene] * (0.5 + ear.rumble)
        duty = (0.30, 0.26, 0.34, 0.24)[scene] + 0.08 * ear.rumble + 0.10 * storm
        bars = np.abs((( u - shove) * 1.9 + st["flow"]) % 1 - 0.5) < duty / 2
        level = (0.30 + 0.24 * storm + 0.20 * ear.rumble) * min(1.0, drive * 1.2) * alive
        level *= 1 + 0.7 * np.exp(-s.since / 7)
        wide = np.where(g.z > 0.7, 1.0, 0.08 + 0.92 * storm * st["front"])  # before the drop the water is only in front
        add(rgb, c["net"], bars * level * wide)
    if st["shells"]:
        hot = c["blast"] if s.drops >= 2 or scene == 3 and storm > 0.5 else c["flash"]
        add(rgb, hot, front_light * front_light * (0.95 * alive) * st["front"])

    # The snare: the cube grows horns of its own
    st["horns"] = 1.0 if ear.snap and drive > 0.4 and st["horns"] < 0.35 else st["horns"] * np.exp(-beats / 0.45)
    if st["horns"] == 1.0:
        st["slant"] = not st["slant"]
    if st["horns"] > 0.02:
        spike = np.clip((0.30 + 0.42 * st["horns"] - st["bite"]) * 9, 0, 1)
        if storm < 0.5:  # before the drop, two corners at a time: one slant, then the other
            spike = spike * (st["side"] == (1 if st["slant"] else -1)) * (g.z > 0)
        rgb *= (1 - spike * min(1.0, 2 * st["horns"]))[:, None]
        add(rgb, c["horn"], spike * (st["horns"] ** 0.7 * alive) * st["front"])

    if s.togo < 8:  # hold the water down before a drop
        rgb *= 0.35 + 0.65 * s.togo / 8
    rgb *= s.light

    # The mine itself: black, with an iron rim, and horns that reach as far as the bass is loud
    size = SIZE * (1 + 0.12 * st["swell"])
    for at, d in zip(mines, dist):
        rgb *= np.clip((d - size) * 14, 0, 1)[:, None]
        rim = np.clip(1.4 - np.abs(d - size) / 0.045, 0, 1)
        add(rgb, c["iron"], rim * (0.9 * alive * s.hero_light))
        turn = np.arctan2(p[:, 1] - at[1], p[:, 0] - at[0]) + (st["place"] - st["goal"]) * np.pi / 4
        prong = np.abs((turn * 4 / np.pi + 0.5) % 1 - 0.5) < 0.42
        length = 0.16 + 0.50 * st["swell"]
        out = (d - size) / length
        horn = prong & (out > 0) & (out < 1) & (p[:, 2] > 0.6)
        rgb[horn] *= 0.1
        add(rgb, c["horn"], horn * ((0.55 + 0.6 * st["swell"]) * alive * s.hero_light))
        if h.since < 0.2:
            add(rgb, c["flash"], (horn & (out > 0.62)) * ((1 - h.since / 0.2) * alive * s.hero_light))

    # Contact
    if s.since < 0.5 and s.drops:
        rgb[:] = 0
        gap = far(st["xyz"], st["touch"])
        add(rgb, c["flash"], np.clip((0.24 - gap) * 14, 0, 1) * 1.0)
