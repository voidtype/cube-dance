"""A trail truck crawling over rocks, seen from underneath. Its belly plate is one flat slab of brushed steel
cutting through the frame, and jagged rust-brown humps roll through below and heave it up and over; every funk
stab wrenches the plate and scores a bright gouge in it. The drop drops the whole truck on the biggest rock:
the plate comes down and rocks on that single point, so steep that it cuts through the top and the floor, and
turquoise sparks fan out along the steel wherever it grinds. Later it barrel-rolls, then a second truck lands."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01 - Opiuo & ASHEZ - Bash Plate", "artist": "", "bpm": 140.0, "seconds": 277}
SWATCHES = {"steel": "#7898c8", "shine": "#eef6ff", "rust": "#b8410c", "ochre": "#ff8a2a", "spark": "#10f0d8"}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32).copy()
    run = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        run[part] = i
    rng = cube.rng
    # one long trail of rocks: sharp peaks of different heights, 0 to 1, that joins up with itself
    at = np.arange(512) / 512
    peaks = [(0.06, 0.55, 0.07), (0.19, 0.85, 0.09), (0.30, 0.45, 0.05), (0.42, 1.0, 0.10), (0.55, 0.6, 0.05),
             (0.63, 0.7, 0.07), (0.78, 0.95, 0.09), (0.91, 0.5, 0.06)]
    rocks = np.zeros(512)
    for where, tall, wide in peaks:
        gap = np.abs((at - where + 0.5) % 1 - 0.5)
        slope = np.clip(1 - gap / wide, 0, 1)
        rocks = np.maximum(rocks, tall * np.where(at < where, slope, np.minimum(1, slope * 1.5) * slope**0.5))
    lane = rng.random(len(cube.runs))[run].astype(np.float32)
    grain = rng.random(cube.n).astype(np.float32)
    # the big rock: tallest in the middle, and cracked, with some faces in shadow
    boulder = -0.62 - 0.22 * np.abs(x) + 0.16 * np.abs((x * 1.7 + z * 1.1) % 2 - 1)
    split = (x * 0.9 - z * 0.7 + y * 0.8 + 9) % 0.62
    facet = np.where(split < 0.17, 0.0, np.where((x * 0.9 - z * 0.7 + y * 0.8 + 9) % 1.24 < 0.62, 1.0, 0.2))
    return {"boulder": boulder.astype(np.float32), "facet": facet.astype(np.float32), "hero": Hero("stab", 280, 1600), "score": Score(), "x": x, "y": y, "z": z, "rocks": rocks.astype(np.float32),
            "lane": lane, "grain": grain, "brush": (0.72 + 0.28 * np.sin(lane * 50 + (x + y + z) * 30)).astype(np.float32),
            "rolled": 0.0, "lift": -0.45, "roll": 0.0, "roll_v": 0.0, "pitch": 0.0, "pitch_v": 0.0, "side": 1.0,
            "barrel": 0.0, "barrel_to": 0.0, "gouges": [], "sparks": [], "slam": 99.0, "heavy": 0.0, "flare": 0.0,
            "rest": 0.0, "hits": 0, "wait": 0.0}


def ground(st, x, z, tall=1.0):
    """How high the rocks are here, in metres. The two wheel tracks aren't quite in step."""
    u = (0.115 * x + 0.03 * z + st["rolled"]) % 1.0
    return -1.62 + 1.25 * tall * st["rocks"][(np.asarray(u) * 512).astype(int) % 512]


def plate(st, roll, pitch, height, yaw=0.0):
    """Metres above the plate for every light."""
    a, b = np.sin(roll), np.sin(pitch)
    up = np.cos(roll) * np.cos(pitch)
    a, b = a * np.cos(yaw) - b * np.sin(yaw), a * np.sin(yaw) + b * np.cos(yaw)
    return (np.float32(-a) * st["x"] + np.float32(up) * (st["y"] - np.float32(height)) + np.float32(-b) * st["z"])


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["gouges"].clear(), st["sparks"].clear()
        st.update(slam=99.0, rest=0.0, barrel=0.0, barrel_to=0.0, roll=0.0, pitch=0.0, roll_v=0.0, pitch_v=0.0)

    # --- the weight: some choruses are light, and the truck really lands when the bass does ---
    st["heavy"] += (min(1.0, ear.drive) - st["heavy"]) * (1 - np.exp(-beats / (0.8 if ear.drive > st["heavy"] else 3)))
    st["slam"] += beats
    st["rest"] = st["rest"] + beats if ear.drive < 0.45 else st["rest"]
    landed = s.drop or st["rest"] > 12 and ear.drive > 0.6 and ear.beat and st["slam"] > 12 and s.togo > 8
    if ear.drive > 0.6 and ear.beat:
        st["rest"] = 0.0
    if landed:
        st["slam"], st["wait"] = 0.0, 0.0
        st["hits"] += 1
        st["roll_v"], st["pitch_v"], st["barrel"], st["barrel_to"] = 5.0 * st["side"], 2.0, 0.0, 0.0
    down = 1.0 if st["slam"] < 24 else s.storm if s.storm > 0.5 else 0.0
    down = max(down, st["heavy"] if st["hits"] else 0.0)
    down = down if s.calm < 4 or st["slam"] < 8 else 0.0
    grind = down > 0.5
    scene = int(s.scene + st["hits"] - 1) % 4 if grind else -1

    # --- the plate rides on the rocks ---
    st["rolled"] = (st["rolled"] + beats * (0.012 if s.drive < 0.5 else 0.022)) % 1.0
    if h.note:
        st["side"] = -st["side"]
        st["flare"] = 1.0
        kick = 0.6 + 0.8 * h.level
        st["roll_v"] += st["side"] * kick * (3.0 if grind else 1.6)
        st["pitch_v"] += (h.pitch - 0.4) * kick * (3.0 if grind else 1.5)
        rng = f.cube.rng
        st["gouges"] = st["gouges"][-4:] + [[0.0, st["side"], rng.uniform(-0.9, 0.9), rng.uniform(-0.35, 0.35)]]
        if grind or h.level > 0.8:
            st["sparks"] = st["sparks"][-2:] + [[0.0, st["side"]]]
    st["flare"] *= np.exp(-beats / 0.4)
    spots = ground(st, np.array([-1.15, 1.15, -1.15, 1.15]), np.array([-1.15, -1.15, 1.15, 1.15]))
    if grind:
        # balanced on one rock: it tips further than it can hold, and comes back
        beat = (ear.beats + (f.audio.beat if f.audio.bpm else 0)) * np.pi
        want_roll, want_pitch, height = 0.50 * np.sin(beat / 2), 0.26 * np.sin(beat / 4 + 0.6), 0.12
    else:
        want_roll = np.clip((spots[1] + spots[3] - spots[0] - spots[2]) / 4.6, -0.3, 0.3)
        want_pitch = np.clip((spots[2] + spots[3] - spots[0] - spots[1]) / 4.6, -0.2, 0.2)
        height = float(spots.mean()) + 0.62
    for _ in range(2):
        step = min(beats, 0.25) / 2
        for name, want in (("roll", want_roll), ("pitch", want_pitch)):
            st[name + "_v"] += (14 * (want - st[name]) - 3.4 * st[name + "_v"]) * step
            st[name] = float(np.clip(st[name] + st[name + "_v"] * step, -0.95, 0.95))
    fall = 1.1 * max(0.0, 1 - st["slam"] / 0.3) if grind else 0.0
    st["lift"] += (height - st["lift"]) * (1 - np.exp(-beats / (0.12 if grind else 0.7)))
    if scene == 1 and ear.beat and ear.beats % 4 == 0:
        st["barrel_to"] += np.pi / 2  # thrown a quarter over, once a bar
    elif scene != 1:
        st["barrel_to"] = round(st["barrel_to"] / np.pi) * np.pi
    st["barrel"] += (st["barrel_to"] - st["barrel"]) * (1 - np.exp(-beats / 0.35))
    d = plate(st, st["roll"] + st["barrel"], st["pitch"], st["lift"] + fall)
    thick = (0.19 if grind else 0.12) + 0.05 * ear.thump
    second = None
    if scene == 3:  # the second truck, lying across the first
        second = plate(st, -st["roll"] * 0.9, -st["pitch"] - 0.25, st["lift"], np.pi / 2)

    # --- rocks ---
    y = st["y"]
    if grind:
        # one enormous rock, split into slabs, that fills everything under the steel and jolts with each kick
        peak = st["boulder"] + 0.34 * ear.thump
        rust = (y < peak) * (d < 0) * st["facet"] * (0.40 + 0.60 * ear.thump)
    else:
        depth = ground(st, st["x"], st["z"], 1.0 + 0.12 * ear.thump) - y
        crest = np.clip(1.6 - np.abs(depth - 0.05) / 0.05, 0, 1)
        rust = (depth > 0) * np.clip(0.55 - 0.45 * depth, 0.10, 1) * (0.45 + 0.55 * ear.thump * s.drive) + 0.5 * crest
    rgb += (c["rust"] + (c["ochre"] - c["rust"]) * (st["grain"] > 0.8)[:, None] * 0.6) * (rust * (0.75 + 0.35 * ear.rumble) * alive)[:, None]

    # --- turquoise sparks fly off along the steel, each strip at its own speed ---
    for spark in st["sparks"]:
        spark[0] += beats
    st["sparks"] = [q for q in st["sparks"] if q[0] < 1.6]
    if landed or grind and ear.beat and ear.beats % 2 == 0:
        st["sparks"] = st["sparks"][-2:] + [[0.0, 0.0]]
    if st["sparks"]:
        off = np.abs(d) if second is None else np.minimum(np.abs(d), np.abs(second))
        total = np.zeros(len(rgb), np.float32)
        for age, side in st["sparks"]:
            go = np.float32((1 - np.exp(-2.2 * age)) * (1.5 if st["slam"] < 2 else 1.0))
            behind = (np.float32(0.3) + np.float32(1.1) * st["lane"]) * go + np.float32(0.2) - off
            fly = (behind > 0) * np.clip(1 - behind / np.float32(0.34), 0, 1) * np.float32(np.exp(-age / 0.7))
            total += fly * (st["x"] * side > 0) if side else fly
        rgb += c["spark"] * (total * np.float32((1.2 if grind else 0.6) * alive))[:, None]
    rgb *= s.light

    # --- the hero: the steel itself, on top of everything ---
    hot = st["flare"]
    show = s.hero_light * alive
    for one in (d,) if second is None else (d, second):
        gap = np.abs(one)
        cut = np.clip((thick - gap) / 0.02, 0, 1)
        rgb *= (1 - np.clip((thick + 0.06 - gap) / 0.02, 0, 1) * (0.92 if s.light > 0.3 else 0))[:, None]  # its hard black shadow
        lip = np.clip(1.5 - np.abs(gap - thick + 0.03) / 0.025, 0, 1)
        rgb += c["steel"] * (cut * st["brush"] * (0.50 + 0.30 * hot + 0.25 * ear.thump * s.drive) * show)[:, None]
        rgb += c["shine"] * (cut * lip * (0.12 + 0.9 * hot) * show)[:, None]
    # each stab scores the plate: a slanting line of light that cools from white to turquoise
    for g in st["gouges"]:
        g[0] += beats
    st["gouges"] = [g for g in st["gouges"] if g[0] < 3]
    if st["gouges"]:
        total = np.zeros(len(rgb), np.float32)
        near = np.abs(d) < 0.8
        for age, side, along, slant in st["gouges"]:
            line = np.abs(st["z"] - np.float32(along) - np.float32(slant) * (st["x"] + y))
            total += (line < 0.10) * near * (st["x"] * side > 0) * np.float32(np.exp(-age / 0.7))
        white = np.exp(-st["gouges"][-1][0] / 0.15)
        rgb += (c["spark"] + (c["shine"] - c["spark"]) * white) * (total * np.float32(show))[:, None]
    if st["slam"] < 1.5 and grind:  # the landing rings through the steel
        rgb += c["shine"] * (np.clip((0.28 - np.abs(d)) / 0.03, 0, 1) * np.exp(-st["slam"] / 0.35) * 0.9)[:, None]
