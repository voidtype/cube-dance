"""A slow kiss in a planetarium. Two nebulae, one rose and one violet, court each other round the frame.

Abstract ideas, and how each looks:
  two bodies   a rose ball and a violet ball of torn cloud. The frame shows only what they cut.
  the kiss     champagne light exists ONLY where the two overlap, and every kick presses them closer.
  the sky      in the breakdown the lovers go out and a star map wheels round a tilted pole, with
               one meridian hoop swinging over it, like the dome when the projector starts.
  the hero     each note of the lead is a star with long spikes, in a corner. The next one draws a
               thread to a neighbour, so the tune writes a constellation.
Intro: rose alone as a bare outline, then violet across the room, then closer, and only then the cloud.
Before a drop the dark closes in round the place where they'll meet. Each kiss lands differently:
  first    one great champagne ball, held for a beat, that hollows out and leaves rose and violet halves
  second   a tilted champagne sheet that parts like lips, rose going up and violet down
  third    two kisses on opposite sides of the room, whose shells cross in the middle
Between kisses they waltz on an edge, chase each other round the frame as two comets, link as rings and
eclipse. After 32 bars of a chorus the clouds turn into hard bars and each wears the other's outline.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, donut, inside, skin, slab, turned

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
SHOWS = ("waltz", "orbit", "rings", "eclipse")
OPENS = (0, 2, 3)  # the show each chorus starts with
LOOP = (1, 3, 2, 6, 4, 5)  # six edges that make one closed walk round the frame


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
    walk = np.full(cube.n, -99.0, np.float32)  # how far round the loop each light is, 0 to 6
    for k, a in enumerate(LOOP):
        idx, far = cube.route(a, LOOP[(k + 1) % 6])
        fresh = walk[idx] < 0
        walk[idx[fresh]] = k + far[fresh]
    return {"walk": walk, "posts": np.array([cube.corner_xyz[a] for a in LOOP]), "hero": Hero("lead", 300, 1100), "score": Score(), "at": g,
            "rows": ((g.y + 0.35 * g.z) * 22).astype(int), "cols": ((g.x - 0.6 * g.z) * 30).astype(int), "sky": sky, "legs": legs,
            "xyz": np.array(cube.xyz, np.float32), "gaps": g.gaps.T.astype(np.float32).copy(), "fog": _clouds(cube.rng, 7), "turn": 0.0, "dance": 0.0,
            "press": 0.0, "gap": 1.5, "shell": 99.0, "from": SIDE * MEET[0][0], "way": MEET[0][1], "notes": [], "corner": 5,
            "night": 0.0, "side": 0, "tune": 0.5}


def _lovers(f, rgb, one, two, veil, alone, bright, wed):
    """Rose, violet, and champagne only where they overlap."""
    c, press, storm = f.colour, f.state["press"], f.state["score"].storm
    a, b = inside(one, 0.03), inside(two, 0.03) * (0.0 if alone else 1.0)
    both = a * b
    # Cloud with hard holes in it, not a haze. There is less of it while the song is quiet.
    cut = 0.60 + 0.16 * (1 - storm)
    act = 4 if f.state["score"].drops else f.state["score"].opened // 32
    cloud = 0.95 if act > 1 else 0.0
    strong = (0.30 + 0.72 * storm**1.5 + 0.25 * press * storm) * bright
    rose = (a - both) * cloud * np.clip((veil - cut) * 16, 0, 1)
    blue = (b - both) * cloud * np.clip((1 - cut - veil) * 16, 0, 1)
    rim, moon = skin(one, 0.08) * (1 - b), skin(two, 0.08) * (1 - a) * (not alone)
    if wed:
        rim, moon = moon, rim
    rgb += c["rose"] * (np.maximum(rose, rim) * strong)[:, None]
    rgb += c["violet"] * (np.maximum(blue, moon) * strong * 1.25)[:, None]
    rgb += c["kiss"] * (both * (0.40 + 0.75 * press) * (0.4 + 0.6 * storm) * bright)[:, None]


def _orbit(f, rgb, bright, wed):
    """Two comets run the loop opposite ways. Champagne blooms where they pass through each other."""
    st, c = f.state, f.colour
    walk, posts, xyz = st["walk"], st["posts"], st["xyz"]
    go = st["dance"] * 6 / 16
    ways = ((go, -1.25 * go), (go + 3, -1.25 * go + 3)) if wed else ((go, -1.25 * go),)
    for p, q in ways:
        back, front = (p - walk) % 6, (walk - q) % 6  # behind each head
        on = walk >= 0
        # A solid head, then a tail chopped into dashes that stay put as the comet leaves them
        dash = (walk * 7) % 1 < 0.5
        rose = on * ((back < 0.55) | (back < 1.35) * dash)
        blue = on * ((front < 0.55) | (front < 1.35) * dash)
        both = rose * blue
        rgb += c["rose"] * ((rose & ~both) * bright * 1.05)[:, None] + c["violet"] * ((blue & ~both) * bright * 1.35)[:, None]
        rgb += c["kiss"] * (both * bright * 1.1)[:, None]
        apart = (p - q + 3) % 6 - 3
        close = max(0.0, 1 - abs(apart) / 1.1)
        if close > 0:
            mid = (q + apart / 2) % 6
            k = int(mid) % 6
            spot = posts[k] + (posts[(k + 1) % 6] - posts[k]) * (mid - k)
            bloom = inside(ball(xyz - spot.astype(np.float32), 0.35 + 0.95 * close), 0.03)
            rgb *= (1 - bloom)[:, None]
            rgb += c["kiss"] * (bloom * bright * (0.65 + 0.45 * st["press"]))[:, None]


def _kiss(f, rgb, kind, k):
    """The drop, k beats old. Champagne first, big and hard edged, then it parts into the two lovers."""
    st, c, xyz = f.state, f.colour, f.state["xyz"]
    fade = min(1.0, (7 - k) / 3)
    apart = max(0.0, k - 1.0)  # it's held for the first beat
    if kind == 1:
        height = turned(xyz, 0.6, 0.6, 0.25)[:, 1]
        lip = 0.46 - 0.05 * min(apart, 5)
        far = 0.62 * apart
        up, down = inside(np.abs(height - far) - lip, 0.02), inside(np.abs(height + far) - lip, 0.02)
        gold = up * down
        rgb *= (np.abs(height) < far - lip)[:, None]  # the show comes back between the lips
        edge = skin(np.abs(height) - lip - 0.12, 0.12) if k < 1 else 0.0 * height
        up, down = up - gold + edge * (height > 0), down - gold + edge * (height < 0)
    elif kind == 2:
        a, b = (np.sqrt(np.square(xyz - w * st["from"].astype(np.float32)).sum(axis=1)) for w in (1, -1))
        if k < 1:
            gold = np.maximum(inside(a - 1.35, 0.02), inside(b - 1.35, 0.02))
            up, down = skin(a - 1.49, 0.14), skin(b - 1.49, 0.14)
            rgb *= 0
        else:
            grow = 1.35 + 0.75 * apart
            up, down = inside(np.abs(a - grow) - 0.28, 0.02), inside(np.abs(b - grow) - 0.28, 0.02)
            gold = up * down
            up, down = up - gold, down - gold
            rgb *= (np.minimum(a, b) < grow - 0.28)[:, None]
    else:
        away = np.sqrt(np.square(xyz - st["from"].astype(np.float32)).sum(axis=1))
        outer, inner = 1.7 + 0.55 * apart, 1.05 * apart
        gold = inside(away - outer, 0.02) * (away >= inner)
        # Behind it each half blushes in its own colour, in hard bands that thin out
        bands = (np.sin(9 * (away - inner)) > 0.9 - 1.5 * fade * (1 - k / 7)) * (away < inner) * 0.8
        half = xyz @ st["way"].astype(np.float32) > 0
        edge = skin(away - outer - 0.12, 0.12) if k < 1 else 0.0
        rgb *= (away < inner)[:, None]
        up, down = (bands + edge) * half, (bands + edge) * ~half
    rgb += c["kiss"] * (1.15 * fade * gold)[:, None]
    rgb += c["rose"] * (1.1 * fade * up)[:, None] + c["violet"] * (1.4 * fade * down)[:, None]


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
    show = SHOWS[(s.scene + OPENS[turned_out % 3]) % 4] if s.drops else "waltz"
    if f.track is None and not s.drops and s.opened >= 128:
        show = SHOWS[s.opened // 32 % 4]  # nobody says where the song is, and no drop was heard yet
    wed = s.drops > 0 and s.scene >= 4
    act = min(3, s.opened // 32)
    spot, along, lean = MEET[(s.scene // 3 + s.scene + turned_out) % 4 if s.drops else act % 4]
    fog = st["fog"]
    drift = turn * 0.9
    veil = fog[(st["rows"] + int(drift)) % 64, (st["cols"] - int(1.4 * drift)) % 128]
    if wed:  # the clouds turn into bars of light, sliding through both
        veil = 0.5 + 0.5 * np.sin(8 * (xyz @ np.array((0.8, 1.0, -0.6), np.float32)) - turn * np.pi / 4)
    alone, meet = False, SIDE * spot
    one = two = None
    if show == "waltz":
        # Apart in the intro and a little nearer every eight bars. In the drop they stay close.
        goal = 0.68 + 0.24 * np.sin(dance * np.pi / 8) if s.storm > 0.5 else (1.5, 1.2, 0.95, 0.75)[act]
        st["gap"] += (goal - st["gap"]) * (1 - np.exp(-beats / 1.2))
        apart = st["gap"] - 0.20 * press
        phi = 0.65 * np.sin(dance * np.pi / 16)
        way = np.cos(phi) * along + np.sin(phi) * lean
        size = 0.62 + 0.42 * s.storm
        # Rose starts on one side only. After that the same pair is also across the room, the other way
        # round, so both sides of the floor see them
        alone = act == 0 and not s.drops
        near = xyz if alone else np.where((xyz @ spot.astype(np.float32) >= 0)[:, None], xyz, -xyz)
        one, two = ball(near - (meet + apart * way).astype(np.float32), size), ball(near - (meet - apart * way).astype(np.float32), size)
    elif show == "orbit":
        pass
    elif show == "rings":
        # Two wedding rings, each through the other, tumbling
        spin = dance * np.pi / 16
        one = donut(turned(xyz, spin, 0.5 + 0.35 * np.sin(spin), 0, (0.55, 0, 0)), 1.62, 0.19 + 0.08 * press)
        two = donut(turned(xyz, spin, 0.5 + 0.35 * np.sin(spin) + np.pi / 2, 0, (-0.55, 0, 0)), 1.62, 0.19 + 0.08 * press)
    else:
        # A violet moon slides over a rose sun and back. Only a crescent and the overlap are left.
        spin = dance * np.pi / 16
        sun = 1.25 * np.array([np.cos(spin), 0.45, np.sin(spin)])
        moon = 1.25 * np.array([np.cos(-spin * 1.5 + 1), -0.25 + 0.5 * np.sin(spin), np.sin(-spin * 1.5 + 1)])
        one, two = ball(xyz - sun.astype(np.float32), 0.86 + 0.07 * press), ball(xyz - moon.astype(np.float32), 0.86 + 0.07 * press)
    if s.drop or f.pad["kiss"].pressed:
        st["shell"], st["from"], st["way"] = 0.0, meet, along

    # The dome comes down over the room like a shutter: sky above its hard rim, the lovers below it
    sky = xyz[:, 1] > 1.5 - 3.1 * night
    if night < 0.97:
        if show == "orbit":
            _orbit(f, rgb, alive * (0.35 + 0.65 * s.storm), wed)
        else:
            _lovers(f, rgb, one, two, veil, alone, alive, wed)

    # --- the dome: stars wheel round a tilted pole, with nebula in two folds and one hoop --------
    if night > 0.01:
        rgb *= ~sky[:, None]
        shown = sky * alive
        p = turned(xyz, 0.4, 0.42, 0.25)
        lon = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)
        lat = np.arcsin(np.clip(p[:, 1] / np.sqrt(np.square(p).sum(axis=1)), -1, 1)) / np.pi + 0.5
        up = np.minimum(63, (lat * 64).astype(int))
        stars = st["sky"][up, ((lon + turn / 128) * 128).astype(int) % 128]
        rgb += c["star"] * (stars * shown * 0.85)[:, None]
        # The two clouds slide opposite ways. Where they fold over each other is the only warmth.
        r = np.clip((fog[up, ((lon + turn / 90) * 128).astype(int) % 128] - 0.91) * 20, 0, 1)
        v = np.clip((fog[(up + 29) % 64, ((lon - turn / 70) * 128).astype(int) % 128] - 0.90) * 20, 0, 1)
        breath = 0.32 + 0.18 * np.sin(turn * np.pi / 8)
        rgb += (c["rose"] * (r * breath)[:, None] + c["violet"] * (v * (0.8 - breath))[:, None]
                + c["kiss"] * (r * v * 0.5)[:, None]) * shown[:, None]
        hoop = np.abs(turned(xyz, turn * np.pi / 32, 0, 1.15)[:, 1])
        rgb += c["violet"] * (skin(hoop, 0.07) * 0.8 * shown)[:, None]

    # --- leaning in: the dark closes round the place where the next kiss will be ---------------------
    lean_in = s.togo < 8 and s.since > 20
    if lean_in:
        there = (SIDE * MEET[s.drops % 4][0]).astype(np.float32)
        rgb *= inside(ball(xyz - there, 0.45 + 0.42 * s.togo), 0.03)[:, None] * (s.togo > 1)

    # --- the kiss ---------------------------------------------------------------------------------
    rgb *= (1 - 0.45 * hero.shine * (st["shell"] > 7)) * s.light
    if st["shell"] < 7:
        _kiss(f, rgb, turned_out % 3, st["shell"])
    st["shell"] += beats

    # --- the hero: a spiked star in a corner, and the thread that led to it ---------------------
    notes = st["notes"]
    if hero.note:
        old = st["corner"]
        # A note higher than the tune has been lately goes up, a lower one goes down. Otherwise across.
        high = f.cube.corner_xyz[old, 1] > 0
        climb = (hero.pitch > st["tune"]) != high
        st["side"] += not climb
        new = old ^ (2 if climb else (1, 4)[st["side"] % 2])
        st["tune"] += 0.25 * (hero.pitch - st["tune"])
        st["corner"] = new
        st["notes"] = notes = notes[-4 if s.drops else -1:] + [[0.0, old, new, 0.16 + 0.24 * hero.pitch]]
    bright = f.knob["stars"] * alive * s.hero_light * (0.7 + 0.5 * s.storm) * (0.0 if lean_in and s.togo < 1 else 1.0)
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
