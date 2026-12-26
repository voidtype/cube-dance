"""A vibraphone. Eight silver bars, each shorter than the last, lie along the top of the front, and
every note taps the one at its pitch with a soft plum mallet. Under them the four posts are the
tubes: a little disc turns in each, so the plum light in the tube and the bar above it open and
shut, open and shut, a moment apart. Kicks drop a plum block down the tubes to the floor.

Before the drop the motor winds down and the tubes close. Then it's switched up: the disc is as big
as the cube, one silver blade spinning across the front with plum ghosts of itself behind it, and
the shimmer turns into a throb. Every eight bars the disc turns on another axle, and later there
are two, going opposite ways. The bars keep being played over the top of it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Vibe", "artist": "Foreign Concept & Slay & Roxiie Reese", "bpm": 174.0, "seconds": 266}
SWATCHES = {"silver": "#d3e6ff", "steel": "#34507e", "plum": "#b3127c", "mallet": "#ff5cb4"}
BARS = 8


def setup(cube):
    g = Place(cube)
    x, y, z, up = (v.astype(np.float32) for v in (g.x, g.y, g.z, g.up))
    size = 0.84 ** np.arange(BARS)
    ends = np.concatenate(([0], np.cumsum(size) / size.sum())) * 2 - 1
    bar = np.clip(np.searchsorted(ends, x, side="right") - 1, 0, BARS - 1)
    face = np.abs(z) > 0.75
    return {
        "hero": Hero("lead", 300, 1100), "score": Score(),
        "x": x, "up": up, "mid": np.abs(y), "post": g.post, "bar": bar,
        "in_bar": (np.abs(x - (ends[bar] + ends[bar + 1]) / 2) / (ends[bar + 1] - ends[bar])).astype(np.float32),
        "top": (z > 0.75) & (up > 0.88) & ~g.post, "floor": face & (up < 0.12) & ~g.post,
        "wall": np.where(x < 0, 0.0, 0.25).astype(np.float32), "in_wards": 1 - np.abs(x),
        "clock": np.arctan2(y, x).astype(np.float32) / np.pi, "roll": np.arctan2(y, z).astype(np.float32) / np.pi,
        "ring": np.zeros(BARS), "tap": np.full(BARS, 99.0), "motor": 0.0, "speed": 0.25, "spin": 0.0,
        "drips": [], "taps": 0, "power": 0.0,
    }


def disc(angle, turn):
    """A blade across the whole cube, and its ghosts: how silver and how plum each light is."""
    p = (turn - angle) % 1
    ghost = (p > 0.13) & (p < 0.60) & ((p - 0.13) % 0.118 < 0.074)
    return p < 0.10, ghost * (1.05 - 1.3 * p)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["drips"].clear()
        st["tap"][:], st["ring"][:] = 99.0, 0.0
    alive = min(1.0, 3 * f.energy)
    playing = s.storm > 0.5 and s.since < 900
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["power"] += (float(playing) - st["power"]) * (1 - np.exp(-beats / (0.1 if playing else 2.0)))
    power = st["power"]

    # --- the motor. It runs down just before a drop -----------------------------------------
    slow = np.clip((s.togo - 1) / 8, 0, 1) if not playing else 1.0
    st["speed"] += ((0.5 if playing else 0.25 * slow) - st["speed"]) * (1 - np.exp(-beats / 0.8))
    st["motor"] = (st["motor"] + way * beats * st["speed"]) % 64
    st["spin"] = (st["spin"] + way * beats * (0.30 + 0.12 * ear.thump + 0.12 * ear.rumble)) % 64

    # --- the big disc ------------------------------------------------------------------------
    if power > 0.03:
        part = (s.scene + 2 * (s.drops >= 2)) % 4
        spin = st["spin"]
        blade, ghost = disc(st["roll"] if part == 1 else st["clock"], spin)
        if part == 2:  # two, going opposite ways
            b2, g2 = disc(-st["clock"], spin + 0.5)
            blade, ghost = blade | b2, np.maximum(ghost, g2 * 0.8)
        elif part == 3:  # one on each axle
            b2, g2 = disc(-st["roll"], spin * 0.5)
            blade, ghost = blade | b2, np.maximum(ghost, g2 * 0.8)
        throb = 0.45 + 0.65 * ear.rumble
        rgb += c["plum"] * (ghost * throb * power * 1.3)[:, None]
        rgb[blade] = c["silver"] * ((0.65 + 0.35 * ear.thump) * power)

    # --- the tubes, open and shut -------------------------------------------------------------
    swing = np.abs(np.sin(np.pi * (st["motor"] + st["wall"])))
    tube = st["post"] & (st["mid"] < swing * 0.80)
    lip = tube & (st["mid"] > swing * 0.80 - 0.10)
    calm = 1 - power
    if calm > 0.02:
        much = calm * (0.32 + 0.35 * h.shine + 0.2 * ear.rumble)
        rgb += c["plum"] * (tube * much)[:, None] + c["silver"] * (lip * much * 0.8)[:, None]

    # --- plum runs down the tubes to the floor and along it ---------------------------------------
    if ear.kick and (s.drive > 0.3 or playing):
        st["drips"] = st["drips"][-3:] + [0.0]
    for i, age in enumerate(st["drips"]):
        st["drips"][i] = age = age + beats
        if age > 1.7:
            continue
        head = age / 0.6
        long_ = 0.17 + 0.05 * power
        pipe = st["post"] & (np.abs(1 - head - st["up"]) < long_)
        pool = st["floor"] & (np.abs(st["in_wards"] - 1.3 * (head - 1)) < long_ * 1.2) if head > 0.8 else False
        rgb[pipe | pool] = (c["mallet"] * 0.8 + c["plum"] * 0.2) * (0.55 + 0.45 * power) * (1 - 0.4 * age)
    rgb *= s.light * alive

    # --- the bars ----------------------------------------------------------------------------------
    st["tap"] += beats
    hits = []
    if h.note:
        hits.append(int(np.clip(h.pitch, 0, 0.999) * BARS))
    if ear.snap and s.drive > 0.3:  # both mallets on the snare
        st["taps"] += 1
        a = (st["taps"] * 3) % 4
        hits += [a, a + 4]
    for i in hits:
        st["tap"][i], st["ring"][i] = 0.0, 1.0
    st["ring"] *= np.exp(-beats / (1.3 if playing else 1.8))
    bar, near = st["bar"], st["in_bar"]
    shut = np.abs(np.cos(np.pi * (st["motor"] + 0.07 * np.arange(BARS))))
    tap = st["tap"]
    wide = np.maximum(0.10 + 0.34 * shut, 0.44 * (tap < 0.35))
    hero = alive * s.hero_light
    lies = st["top"] & (near < 0.44)
    rgb[st["top"]] *= 1 - 0.7 * hero  # the bars stay in front of the disc
    rgb += c["steel"] * (lies * 0.22 * hero)[:, None]
    rings = st["top"] & (near < wide[bar])
    rgb += c["silver"] * (rings * st["ring"][bar] * hero)[:, None]
    # its tube mouth on the floor opens as the bar shuts
    mouth = st["floor"] & (near < (0.44 - 0.34 * shut)[bar])
    rgb += c["plum"] * (mouth * (0.08 + 1.0 * st["ring"][bar]) * hero * (1 - 0.5 * power))[:, None]
    # the mallet
    soft = st["top"] & (near < 0.17) & (tap[bar] < 0.55)
    rgb[soft] = c["mallet"] * hero
