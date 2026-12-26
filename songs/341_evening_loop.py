"""The last harbour ferry of the evening. One warm cabin, red lamp behind and green lamp ahead, goes slowly round
and round the front of the frame, over water that ripples along the floor and under streaks of cloud, and as the
laps go by the sky turns from peach to rose, slate and ink. Each note leaves a lantern floating in its wake. The
drop is its bow wave: curved crests roll out from wherever the boat is, right through the cube, and every corner
lights up as the wave reaches that shore. Then the sea tilts, the harbour windows come on, and two boats pass.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Evening Loop", "artist": "Technimatic", "bpm": 175, "seconds": 400}
SWATCHES = {"cabin": "#ffb648", "foam": "#a8f0ff", "sea": "#0a4fd0", "port": "#ff1d2d", "starboard": "#14e66a",
            "peach": "#ff8a4c", "rose": "#ff3f7d", "slate": "#6a5cff", "ink": "#2a14b8"}
KNOBS = {"boat": Knob(1.0, 0.4, 2.5), "waves": Knob(1.0, 0.3, 1.4)}
PADS = {"wave": Pad("fire", "foam"), "lantern": Pad("fire", "cabin"), "later": Pad("fire", "rose")}
TAU = 2 * np.pi
SKY = ("peach", "rose", "slate", "ink")


def spot(p):
    """Where on the front of the frame the boat is, 0-4: along the floor, up, back along the top, down."""
    side, t = int(p % 4), p % 1
    a = 1.3 * (2 * t - 1)
    return np.array([(a, -1.3, 1.3), (1.3, a, 1.3), (-a, 1.3, 1.3), (-1.3, -a, 1.3)][side], np.float32)


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    flat = np.abs(y) > np.abs(x)
    loop = np.where(flat, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2))
    front = np.flatnonzero(at.z > 0.74)
    cloud = np.zeros(cube.n, np.float32)
    for run in cube.runs:                        # long soft streaks, each strip its own
        n = run.stop - run.start
        knots = cube.rng.random(n // 22 + 4)
        cloud[run] = np.interp(np.arange(n) / 22 + cube.rng.random(), np.arange(len(knots)), knots)
    cloud = np.argsort(np.argsort(cloud)).astype(np.float32) / cube.n
    sides = np.flatnonzero(np.abs(y) < 0.78)
    return {"hero": Hero("voice", 320, 1100), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "loop": loop.astype(np.float32), "front": front, "fl": loop[front].astype(np.float32),
            "high": np.flatnonzero(y > 0.1), "low": np.flatnonzero(y < 0.0), "cloud": cloud, "phase": (3 * x + 2 * at.z)[y > 0.1].astype(np.float32),
            "chop": ((x + at.z) * 2.6 + 3 * y)[y < 0].astype(np.float32), "sides": sides,
            "window": cube.rng.random((40, 23)).astype(np.float32), "corner": [np.asarray(i) for i in cube.corner],
            "cxyz": np.asarray(cube.corner_xyz, np.float32), "shore": np.zeros((8, 2)),
            "boat": 0.35, "dusk": 0.0, "tide": 0.0, "waves": [], "lanterns": [], "last": 9.0, "wash": 9.0, "swell": 0.0}


def between(p, q):
    """How far p is ahead of q on the loop, -2 to 2."""
    return (p - q + 2) % 4 - 2


def boat(st, c, rgb, p, way, glow, level):
    idx = st["front"]
    ahead = between(st["fl"], p) * way
    near = np.abs(ahead)
    rgb[idx[near < 0.24]] *= 0.05                # dark water round the hull
    wake = (ahead < -0.2) & (ahead > -1.0)
    w = idx[wake]
    rgb[w] = np.maximum(rgb[w], c["foam"] * (np.square((1.3 + ahead[wake]) * 0.88) * glow)[:, None])
    rgb[idx[near < 0.13]] = c["cabin"] * ((0.6 + 0.4 * level) * glow)
    rgb[idx[near < 0.045]] = (c["cabin"] * 0.4 + 0.6) * glow
    rgb[idx[np.abs(ahead - 0.185) < 0.028]] = c["starboard"] * glow
    rgb[idx[np.abs(ahead + 0.185) < 0.028]] = c["port"] * glow


def render(f, rgb):
    st, c, k, at = f.state, f.colour, f.knob, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        st["waves"], st["lanterns"] = [], []
    busy = s.drive > 0.5
    storm = s.storm > 0.4 and s.drops > 0
    scene = s.scene % 4 if storm else -1
    x, y, z = at.x, at.y, at.z

    # --- The lap, the hour and the tide
    lap = 32.0 if storm else 64.0                # beats for once round
    way = -1 if f.reverse else 1
    st["boat"] = (st["boat"] + way * 4 * step / lap * k["boat"]) % 4
    st["dusk"] += step / 224 * (f.energy > 0.02) + f.pad["later"].pressed
    st["tide"] += step
    st["last"] += step
    st["wash"] += step
    hour = st["dusk"] % 4
    i, mix = int(hour), np.clip((hour % 1 - 0.75) * 4, 0, 1)
    sky = c[SKY[i]] * (1 - mix) + c[SKY[(i + 1) % 4]] * mix

    # --- Sky: streaks of cloud, sliding. Water: ripples along the floor and up the feet of the posts
    calm = 0.38
    high = st["high"]
    drift = st["cloud"][high] + 0.12 * np.sin(st["tide"] / 16 * TAU + st["phase"])
    cover = 0.16 if storm else 0.27
    rgb[high] += sky * ((drift > 1 - cover) * (calm + 0.35 * ear.voice * drift) * alive)[:, None]
    low = st["low"]
    st["swell"] += (ear.rumble - st["swell"]) * (1 - np.exp(-step / 0.4))
    if scene == 1:                               # the whole sea tips from side to side
        tip = np.sin(st["tide"] / 8 * TAU)
        top = -0.05 + 0.75 * tip * x + 0.25 * np.cos(st["tide"] / 8 * TAU) * z + 0.25 * ear.thump
        under = top - y
        wet = np.flatnonzero(under > 0)
        ripple = (under[wet] * 4 - st["tide"] / 2) % 1.0 < 0.34
        rgb[wet] = c["sea"] * (ripple * (0.55 + 0.45 * ear.thump))[:, None]
        rgb[np.flatnonzero(np.abs(under) < 0.10)] = c["foam"]
    else:
        depth = -0.55 + 0.45 * st["swell"] * busy
        wave = y[low] + 0.13 * np.sin(5 * x[low] - st["tide"] / 4 * TAU) + 0.08 * np.sin(4 * z[low] + st["tide"] / 5 * TAU)
        ripple = (st["chop"] - st["tide"] / 4) % 1.0 < 0.26
        rgb[low] += c["sea"] * ((wave < depth) * ripple * (0.45 + 0.45 * ear.thump * busy) * alive)[:, None]
        rgb[low] += c["foam"] * ((np.abs(wave - depth) < 0.035) * 0.55 * alive)[:, None]

    # --- Harbour windows, coming on a few at a time
    if scene == 2:
        idx = st["sides"]
        floor_ = ((y[idx] + 1) * 6).astype(int)
        flat_ = (at.run[idx] * 3 + floor_) % 23
        on = st["window"][(ear.beats // 2) % 40, flat_] < 0.30
        pane = ((y[idx] + 1) * 6) % 1 < 0.6
        rgb[idx] = np.where((on & pane)[:, None], c["cabin"] * (0.4 + 0.5 * ear.crack), rgb[idx] * 0.5)

    # --- Waves: a kick makes a bow wave, a snare sends one back from the far side
    def launch(p, tone, size):
        gap = np.sqrt(np.square(st["xyz"] - p).sum(1))
        st["waves"] = st["waves"][-2:] + [[0.0, gap, tone, size, np.linalg.norm(st["cxyz"] - p, axis=1)]]

    here = spot(st["boat"])
    if s.drop or f.pad["wave"].pressed:
        launch(here, "foam", 0.50)
        st["wash"] = 0.0
    elif ear.kick and busy and st["wash"] > (0.7 if storm else 3.5):
        launch(here, "foam", 0.15 if storm else 0.07)
        st["wash"] = 0.0
    if ear.snap and busy and storm and st["last"] > 0.9:
        st["last"] = 0.0
        launch(spot(st["boat"] + 2), "rose" if i != 1 else "slate", 0.13)
    st["shore"][:, 0] *= np.exp(-step / 0.45)
    for wave in st["waves"]:
        before = wave[0] * 1.7
        wave[0] += step
        r = wave[0] * 1.7
        fade = np.clip(1.25 - wave[0] / 3.0, 0, 1) * k["waves"] * (1.0 if storm else 0.65)
        crest = np.flatnonzero(np.abs(wave[1] - r) < wave[3])
        rgb[crest] = np.maximum(rgb[crest] * 0.3, c[wave[2]] * min(1.0, fade))
        hit = (wave[4] >= before) & (wave[4] < r)
        st["shore"][hit] = fade, wave[2] == "foam"
    st["waves"] = [w for w in st["waves"] if w[0] < 3.7]
    for idx, (glow, cold) in zip(st["corner"], st["shore"]):
        if glow > 0.12 and storm:
            rgb[idx] = np.maximum(rgb[idx], (c["foam"] if cold else sky) * min(1.0, glow))
    rgb *= s.light * (1 - 0.25 * h.shine)

    # --- Lanterns: each note leaves one bobbing where the boat was
    light = max(s.light, s.hero_light) * alive
    if (h.note or f.pad["lantern"].pressed) and (not st["lanterns"] or st["lanterns"][-1][0] > 0.4):
        slot = len(st["lanterns"]) % 3 * 0.24
        st["lanterns"] = st["lanterns"][-6:] + [[0.0, (st["boat"] - way * (0.42 + slot)) % 4]]
    front, fl = st["front"], st["fl"]
    for lamp in st["lanterns"]:
        lamp[0] += step
        lamp[1] = (lamp[1] - way * step * 0.03) % 4
        glow = np.exp(-lamp[0] / 5)
        if glow > 0.08:
            on = front[np.abs(between(fl, lamp[1])) < 0.035 + 0.05 * np.exp(-lamp[0] / 0.5)]
            rgb[on] = np.maximum(rgb[on], c["cabin"] * (glow * light))
    boat(st, c, rgb, st["boat"], way, light, h.level)
    if scene == 3:                               # the other boat, going home
        boat(st, c, rgb, (-st["boat"] + 1) % 4, -way, light, h.level)
    np.clip(rgb, 0, 1, out=rgb)
