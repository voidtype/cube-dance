"""A slow kiss in a planetarium. Two nebulae, one rose and one violet, court each other round the frame.

Abstract ideas, and how each looks:
  two bodies   a rose ball and a violet ball of torn cloud. The frame shows only what they cut.
  the kiss     champagne light exists ONLY where the two overlap, and every kick presses them closer.
  the sky      in the breakdown the lovers go out and a star map wheels round a tilted pole, with
               one meridian hoop swinging over it, like the dome when the projector starts.
  the hero     each note of the lead is a star with long spikes, in a corner. The next one draws a
               thread to a neighbour, so the tune writes a constellation.
Intro: rose alone, then violet across the room, then closer. The drop: they touch, and the touch goes out
as a two-coloured shell. First drop: a waltz on one edge. Second: two linked rings. Later: an eclipse.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, donut, inside, skin, turned

API = 1
SONG = {"title": "01 - Love Theme", "artist": "", "bpm": 124.99, "seconds": 485}
SWATCHES = {"rose": "#ff1c5c", "violet": "#5b16ff", "kiss": "#ffd08a", "star": "#f4e6ff"}
KNOBS = {"stars": Knob(1.0, 0, 1.5), "waltz": Knob(1.0, 0.2, 2.5)}
PADS = {"kiss": Pad("fire", "kiss"), "sky": Pad("hold", "violet")}
SIDE = 1.3
# Where the lovers meet: the middle of an edge, the way the edge runs, and a way to lean out of it
MEET = [np.array(v, float) for v in (
    ((0, 1, 1), (1, 0, 0), (0, -1, 0)), ((1, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((1, 1, 0), (0, 0, 1), (0, -1, 0)), ((-1, 0, 1), (0, 1, 0), (0, 0, -1)))]
SHOWS = ("waltz", "rings", "eclipse")


def _clouds(rng, size):
    """Soft noise that wraps, every level equally common."""
    fy, fx = np.fft.fftfreq(64)[:, None] * 64, np.fft.rfftfreq(128)[None] * 128
    n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((64, 128))) * np.exp(-(fx**2 + fy**2) / size**2))
    return (np.argsort(np.argsort(n.ravel())).reshape(n.shape) / n.size).astype(np.float32)


def setup(cube):
    g = Place(cube)
    sky = np.zeros((64, 128), np.float32)
    for lat, lon in zip(np.arcsin(cube.rng.uniform(-0.93, 0.93, 95)), cube.rng.integers(0, 128, 95)):
        row, wide = int((lat / np.pi + 0.5) * 64), max(1, round(1.2 / np.cos(lat)))
        for r in (row, (row + 1) % 64):
            sky[r, (lon + np.arange(wide + 1)) % 128] = cube.rng.uniform(0.45, 1.0)
    legs = {}
    for a in range(8):
        for d in (1, 2, 4):
            legs[a, a ^ d] = cube.route(a, a ^ d)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": g,
            "rows": ((g.y + 0.35 * g.z) * 22).astype(int), "cols": ((g.x - 0.6 * g.z) * 30).astype(int), "sky": sky, "legs": legs,
            "xyz": np.array(cube.xyz, np.float32), "gaps": g.gaps.T.astype(np.float32).copy(), "fog": _clouds(cube.rng, 7), "turn": 0.0, "dance": 0.0,
            "press": 0.0, "gap": 1.5, "shell": 99.0, "from": SIDE * MEET[0][0], "notes": [], "corner": 5,
            "night": 0.0, "last": (0, 0)}


def _lovers(f, rgb, one, two, veil, alone, bright):
    """Rose, violet, and champagne only where they overlap."""
    c, press, storm = f.colour, f.state["press"], f.state["score"].storm
    a, b = inside(one, 0.03), inside(two, 0.03) * (0.0 if alone else 1.0)
    both = a * b
    torn = np.clip((veil - 0.58) * 14, 0, 1)  # cloud with holes in it, not a haze
    strong = (0.30 + 0.75 * storm + 0.30 * press) * bright
    rose = (a - both) * 0.95 * torn + 0.9 * skin(one, 0.07)  * (1 - b)
    blue = (b - both) * 0.95 * np.clip((0.42 - veil) * 14, 0, 1) + 0.9 * skin(two, 0.07) * (1 - a) * (not alone)
    rgb += c["rose"] * (rose * strong)[:, None] + c["violet"] * (blue * strong * 1.25)[:, None]
    rgb += c["kiss"] * (both * (0.40 + 0.75 * press) * bright)[:, None]


def render(f, rgb):
    st, c, g, hero = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, hero)
    beats, xyz, ear = f.dt / s.span, st["xyz"], s.ear
    if f.discontinuity:
        st["notes"].clear()
        st["shell"] = 99.0
    alive = min(1.0, 3 * f.energy)
    st["turn"] += beats * (-1 if f.reverse else 0 if f.freeze else 1)
    st["dance"] += beats * f.knob["waltz"] * (0.6 + 0.4 * s.storm)
    st["press"] = 1.0 if ear.beat and s.drive > 0.4 else st["press"] * np.exp(-beats / 0.45)
    press, turn, dance = st["press"], st["turn"], st["dance"]
    asleep = max(float(s.drive < 0.5 and s.since > 16), f.pad["sky"].held)
    st["night"] += (asleep - st["night"]) * (1 - np.exp(-beats / 1.5))
    if s.drop:
        st["night"] = 0.0  # the dome goes out as they touch
    night = st["night"]

    # --- the lovers: where each body is, as metres to its surface -----------------------------
    turned_out = max(0, s.drops - 1)
    show = SHOWS[(s.scene + turned_out) % 3] if s.drops else "waltz"
    act = min(3, s.opened // 32)
    spot, along, lean = MEET[(s.scene // 3 + s.scene + turned_out) % 4 if s.drops else act % 4]
    fog = st["fog"]
    drift = turn * 0.9
    veil = fog[(st["rows"] + int(drift)) % 64, (st["cols"] - int(1.4 * drift)) % 128]
    alone, meet = False, SIDE * spot
    if show == "waltz":
        # Apart in the intro and a little nearer every eight bars. In the drop they stay close.
        goal = 0.68 + 0.24 * np.sin(dance * np.pi / 8) if s.storm > 0.5 else (1.5, 1.2, 0.95, 0.75)[act]
        st["gap"] += (goal - st["gap"]) * (1 - np.exp(-beats / 1.2))
        apart = st["gap"] - 0.20 * press
        phi = 0.65 * np.sin(dance * np.pi / 16)
        way = np.cos(phi) * along + np.sin(phi) * lean
        size = 0.62 + 0.42 * s.storm
        # The same pair across the room, the other way round, so both sides of the floor see them
        near = np.where((xyz @ spot.astype(np.float32) >= 0)[:, None], xyz, -xyz)
        one, two = ball(near - (meet + apart * way).astype(np.float32), size), ball(near - (meet - apart * way).astype(np.float32), size)
        alone = act == 0 and not s.drops
    elif show == "rings":
        # Two wedding rings, each through the other, tumbling
        spin = dance * np.pi / 16
        one = donut(turned(xyz, spin, 0.5 + 0.35 * np.sin(spin), 0, (0.55, 0, 0)), 1.62, 0.25 + 0.09 * press)
        two = donut(turned(xyz, spin, 0.5 + 0.35 * np.sin(spin) + np.pi / 2, 0, (-0.55, 0, 0)), 1.62, 0.25 + 0.09 * press)
    else:
        # A violet moon slides over a rose sun and back. Only a crescent and the overlap are left.
        spin = dance * np.pi / 16
        sun = 1.25 * np.array([np.cos(spin), 0.45, np.sin(spin)])
        moon = 1.25 * np.array([np.cos(-spin * 1.5 + 1), -0.25 + 0.5 * np.sin(spin), np.sin(-spin * 1.5 + 1)])
        one, two = ball(xyz - sun.astype(np.float32), 0.98 + 0.07 * press), ball(xyz - moon.astype(np.float32), 0.98 + 0.07 * press)
    if s.drop or f.pad["kiss"].pressed:
        st["shell"], st["from"] = 0.6, meet

    if night < 0.97:
        _lovers(f, rgb, one, two, veil, alone, (1 - night) * alive)

    # --- the dome: stars wheel round a tilted pole, with nebula in two folds and one hoop --------
    if night > 0.01:
        p = turned(xyz, 0.4, 0.42, 0.25)
        lon = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)
        lat = np.arcsin(np.clip(p[:, 1] / np.sqrt(np.square(p).sum(axis=1)), -1, 1)) / np.pi + 0.5
        up = np.minimum(63, (lat * 64).astype(int))
        stars = st["sky"][up, ((lon + turn / 128) * 128).astype(int) % 128]
        rgb += c["star"] * (stars * night * alive * 0.75)[:, None]
        # The two clouds slide opposite ways. Where they fold over each other is the only warmth.
        r = np.clip((fog[up, ((lon + turn / 90) * 128).astype(int) % 128] - 0.87) * 16, 0, 1)
        v = np.clip((fog[(up + 29) % 64, ((lon - turn / 70) * 128).astype(int) % 128] - 0.84) * 16, 0, 1)
        breath = 0.32 + 0.18 * np.sin(turn * np.pi / 8)
        rgb += (c["rose"] * (r * breath)[:, None] + c["violet"] * (v * (0.8 - breath))[:, None]
                + c["kiss"] * (r * v * 0.5)[:, None]) * (night * alive)
        hoop = np.abs(turned(xyz, turn * np.pi / 32, 0, 1.15)[:, 1])
        rgb += c["violet"] * (skin(hoop, 0.07) * 0.8 * night * alive)[:, None]

    # --- the touch: a shell from the kiss, rose going one way and violet the other -----------------
    st["shell"] += beats
    if st["shell"] < 7:
        away = np.sqrt(np.square(xyz - st["from"].astype(np.float32)).sum(axis=1))
        ring = away - 0.70 * st["shell"]
        fade = 1 - st["shell"] / 7
        rgb *= np.where(ring > 0, 0.12, 1.0)[:, None]  # it's dark until the kiss gets there
        # Behind the front each half blushes in its own colour, in hard bands that thin out as it goes
        bands = (np.sin(9 * ring) > 0.9 - 1.5 * fade) * (ring < 0)
        wave = np.maximum(skin(ring, 0.30), 0.75 * bands * fade)
        half = (xyz @ along.astype(np.float32) > 0)[:, None]
        rgb += np.where(half, c["rose"], c["violet"]) * (1.3 * wave)[:, None]
        rgb += c["kiss"] * (skin(ring, 0.16) * 1.3 * fade)[:, None]
    rgb *= (1 - 0.45 * hero.shine * (st["shell"] > 7)) * s.light

    # --- the hero: a spiked star in a corner, and the thread that led to it ---------------------
    notes = st["notes"]
    if hero.note:
        old = st["corner"]
        # A high note climbs if it can, a low one falls. Otherwise it goes across.
        high = f.cube.corner_xyz[old, 1] > 0
        climb = (hero.pitch > 0.5) != high and len(notes) % 3 == 0
        side = (1, 4)[st["last"][0] % 2]
        new = old ^ (2 if climb else side)
        st["last"], st["corner"] = (st["last"][0] + (not climb), 0), new
        st["notes"] = notes = notes[-4:] + [[0.0, old, new, 0.16 + 0.24 * hero.pitch]]
    bright = f.knob["stars"] * alive * s.hero_light * (0.7 + 0.5 * s.storm)
    for n in notes:
        newest = n is notes[-1]
        n[0] += beats * (0.25 if newest and hero.on else 1)
        glow = np.exp(-n[0] / 0.8)
        if glow < 0.06:
            continue
        idx, far = st["legs"][n[1], n[2]]
        drawn = (far < n[0] * 6 + 0.1) * (far > min(1, n[0] - 0.6))
        rgb[idx] += c["star"] * (drawn * glow * 0.40 * bright)[:, None]
        reach = n[3] * (0.65 + 0.35 * glow) * f.size
        gap = st["gaps"][n[2]]
        spikes = np.flatnonzero(gap < reach)
        core = np.clip((0.50 * reach - gap[spikes]) * 14, 0, 1)[:, None] * glow
        # White hot in the middle. The spikes, and the star as it goes out, take a lover's colour.
        tone = c["star"] * core + c["rose" if n[2] % 2 else "violet"] * (1 - core)
        rgb[spikes] += tone * (glow * 1.25 * bright)
    f.light("kiss", c["kiss"], 0.3 + 0.7 * press)
