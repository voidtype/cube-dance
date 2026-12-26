"""One post takes it for everyone. The front right post is a lightning rod in dull copper. Violet
bolts leave the other top corners, bend along the rails and strike only that post. Each hit leaves
it whiter, from the top down, while the other three posts are spared.

Quiet parts: storm clouds hang in the three far corners, and each clear note sends a thin bolt along
the front. When the drums play, the whole field leans in: violet bands slide along every rail towards
the rod, the kick strikes over the top, the snare strikes from the floor, and the bass melts the
copper out into its neighbours. At the drop every bolt lands at once and the rod is white to the root.
The second drop aims at a point that climbs and sinks along the rod, with bands closing twice as thick.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Martyr", "artist": "Break, SpectraSoul", "bpm": 171.94, "seconds": 381}
SWATCHES = {"copper": "#b8430e", "molten": "#ff7a1a", "violet": "#6a18ff", "deep": "#2c06a8", "white": "#f2e4ff"}

# corners: 4 is right, 2 is top, 1 is front. The rod stands between 7 and 5.
WAYS = {"front": (3, 7, 5), "side": (6, 7, 5), "far": (2, 3, 7, 5), "floor": (1, 5, 7)}
BLOCKS = 14


def setup(cube):
    at = Place(cube)
    ways = {}
    for name, stops in WAYS.items():
        legs = []
        for i, (a, b) in enumerate(zip(stops, stops[1:])):
            idx, along = cube.route(a, b)
            axis = {4: 0, 2: 1, 1: 2}[a ^ b]
            p, q = [cube.xyz[idx, k] - np.median(cube.xyz[idx, k]) for k in range(3) if k != axis]
            legs.append((idx, along + i, (p > 0) * 2 + (q > 0), np.minimum(along * BLOCKS, BLOCKS - 1).astype(int) + i * BLOCKS))
        ways[name] = legs
    x, y, z = at.x, at.y, at.z
    rod = (x > 0.72) & (z > 0.72)
    spared = (np.abs(x) > 0.72) & (np.abs(z) > 0.72) & (np.abs(y) < 0.75) & ~rod
    clouds = np.min([at.gaps[:, k] for k in (3, 6, 2)], axis=0)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "ways": ways,
            "rod": rod, "open": (~rod & ~spared).astype(np.float32), "spared": spared.astype(np.float32),
            "off": np.hypot(x - 1, z - 1) / 2.83, "clouds": clouds, "down": (1 - y) / 2,
            "front": (0.45 + 0.55 * (z > 0.6)).astype(np.float32),
            "bolts": [], "charge": 0.1, "hit": 0.0, "crack": 0.0, "slide": 0.0, "scene": 0, "aim": 0.0, "drip": 0.0}


def strike(f, s, way, power, wide):
    s["bolts"] = s["bolts"][-6:] + [[0.0, way, power, wide, f.cube.rng.integers(0, 4, 3 * BLOCKS)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["bolts"].clear()
        st["charge"] = 0.1
    alive = min(1.0, 3 * f.energy)
    power = max(s.storm, 0.9 * s.drive)
    second = s.drops >= 2

    # --- who gets struck, and when
    if s.drop:
        st["charge"], st["hit"] = 1.0, 1.0
        st["bolts"].clear()
        for way in WAYS:
            strike(f, st, way, 1.0, True)
    elif power > 0.4:
        if ear.beat:
            st["hit"] = 1.0
            st["charge"] = min(1.0, st["charge"] + 0.022)
            strike(f, st, ("front", "side", "front", "far")[ear.beats % 4], 0.9, True)
        if ear.snap and st["crack"] < 0.3:
            st["crack"] = 1.0
            strike(f, st, "floor", 1.0, True)
    if h.note and power <= 0.4:
        st["charge"] = min(0.8, st["charge"] + 0.03)
        strike(f, st, "front", 0.8, False)
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        if s.since > 8:
            st["charge"] = 0.3  # it cools, and takes the next eight bars from the top
    if power < 0.3:
        st["charge"] += (0.15 - st["charge"]) * (1 - np.exp(-beats / 30))
    st["hit"] *= np.exp(-beats / 0.55)
    st["crack"] *= np.exp(-beats / 0.5)

    # --- clouds in the other corners
    calm = 1 - power
    breathe = 0.5 + 0.5 * np.sin(0.4 * np.pi * f.t / s.span / 4)
    cloud = np.clip((0.22 + 0.08 * breathe + 0.10 * h.level - st["clouds"]) * 7, 0, 1)
    rgb += (cloud * (0.3 + 0.25 * h.level) * alive * (0.35 + 0.65 * calm))[:, None] * c["violet"]
    rgb += (st["spared"] * 0.10 * alive * calm)[:, None] * c["copper"]

    # --- the field leans in on the rod
    st["slide"] = (st["slide"] + beats * (0.5 if s.since > 16 else 1.0)) % 64
    if power > 0.05:
        st["aim"] += beats / 16
        scene = s.scene % 3
        height = np.sin(np.pi * st["aim"]) if second or scene == 1 else 1.0 if scene == 0 else -1.0
        y = st["at"].y
        far = np.sqrt(np.square(2.83 * st["off"]) + np.square((y - height) * (0.45 if scene else 0.12)))
        gap = 0.72 if scene != 2 else 0.5
        band = (far / gap + st["slide"]) % 1.0
        wide = 0.22 + 0.10 * second + 0.08 * st["hit"] + 0.12 * (s.since < 16)
        body = np.clip((wide - band) * 14, 0, 1) * np.clip(band * 14, 0, 1)
        lip = np.clip(1 - band / 0.10, 0, 1) * np.clip(band * 40, 0, 1)
        field = st["open"] * st["front"] * power
        rgb += (body * field * (0.50 + 0.30 * st["hit"]))[:, None] * c["violet"]
        rgb += (lip * field * 0.75)[:, None] * c["white"]
        # the bass melts the copper out along the rails
        melt = np.clip((0.06 + 0.22 * ear.rumble - st["off"]) * 12, 0, 1) * ~st["rod"]
        rgb *= (1 - 0.8 * melt * power)[:, None]
        rgb += (melt * power * (0.35 + 0.5 * ear.rumble))[:, None] * c["molten"]

    # --- the rod itself: copper, whiter from the top with every hit
    rod, down = st["rod"], st["down"][st["rod"]]
    white = np.clip((st["charge"] * 1.08 - down) * 12, 0, 1)
    st["drip"] = (st["drip"] + beats / 4) % 1.0
    ember = np.clip(1 - np.abs((down * 2 - st["drip"]) % 1.0 - 0.5) * 7, 0, 1) * (1 - white)
    rgb[rod] = 0
    rgb[rod] += ((0.45 + 0.35 * st["hit"] * power) * (1 - white))[:, None] * c["copper"] * alive
    rgb[rod] += (ember * 0.7 * alive)[:, None] * c["molten"]
    glow = white * (0.38 + 0.62 * max(st["hit"], st["crack"], 0.6 * h.level * calm)) * alive
    rgb[rod] += glow[:, None] * (c["white"] * 0.85 + c["molten"] * 0.15)
    rgb *= s.light

    # --- the bolts, last so they're on top
    keep = []
    for bolt in st["bolts"]:
        bolt[0] += beats
        age, way, strong, wide, pattern = bolt
        head = age * (7.0 if wide else 3.5)
        fade = np.exp(-age / (0.32 if wide else 0.6)) * strong * s.hero_light
        if fade < 0.10:
            continue
        keep.append(bolt)
        tail = 9.0 if s.since < 1.5 else 1.3  # only the drop's bolts reach all the way back
        for idx, along, side, block in st["ways"][way]:
            seen = np.clip((head - along) * 10, 0, 1) * np.clip((along - head + tail) * 4, 0, 1) * fade
            lane = pattern[block]
            core = side == lane
            if wide:
                core = core | (side == (lane ^ 1))
            rgb[idx] += (seen * core * 1.1)[:, None] * c["white"]
            rgb[idx] += (seen * (side != (lane ^ 3)) * (0.45 if wide else 0.3))[:, None] * c["violet"]
    st["bolts"] = keep
