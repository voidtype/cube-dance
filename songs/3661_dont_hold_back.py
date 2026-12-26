"""A bundle of letters nobody dared post, held by one red rubber band. Paper edges in cream and pale blue
are packed round the middle of every side of the frame, with the red band at the waist. More are shoved in
each bar, the block swells towards the corners and the band goes thin and pink and hums. The drop pings it
off into a corner, and the letters fly out flat in all six directions and slap against the faces, one a
beat, each printing its red and blue airmail border. Later a single huge letter tumbles through the cube,
then whole handfuls burst from the middle, while the band ricochets from corner to corner."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Don't Hold Back - Lloydski Edit", "artist": "KinK", "bpm": 126, "seconds": 381}
SWATCHES = {"cream": "#ffdfae", "pale": "#6fb0ff", "band": "#ff1010", "taut": "#ff7d9c", "ink": "#1c4be0"}

# Where each letter goes: every other one hits the front, where the crowd is
POST = ((2, 1), (0, 1), (2, 1), (1, 1), (2, 1), (0, -1), (2, 1), (1, -1))
HOPS = (3, 7, 1, 5, 7, 3, 5, 1)          # the front corners the band bounces between


def setup(cube):
    at = Place(cube)
    xyz = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    axis = np.abs(xyz).argmin(axis=1)
    c = xyz[np.arange(cube.n), axis]
    leaf = np.floor((c + 1) * 13).astype(int)            # one letter's edge, end on
    paper = ((c + 1) * 13 % 1 < 0.62).astype(np.float32)
    front = np.where(at.z > 0.6, 1.0, 0.2).astype(np.float32)
    kind = np.floor((c + 1) * 4.5).astype(int)
    faces = {(a, s): np.flatnonzero(xyz[:, a] * s > 0.74) for a in range(3) for s in (-1, 1)}
    return {"hero": Hero("voice"), "score": Score(), "at": at, "xyz": xyz, "c": c, "m": np.abs(c),
            "leaf": leaf + axis * 26 + 78 * (at.z > 0), "paper": paper, "front": front, "kind": kind,
            "faces": faces, "luck": cube.rng.random(200).astype(np.float32),
            "wide": 0.3, "hot": np.zeros(200, np.float32), "count": 0, "hum": 0.0, "roll": 0.0,
            "hit": {k: 0.0 for k in faces}, "hop": 0, "hopped": 9.0}


def over(rgb, amount, tint):
    k = np.flatnonzero(amount > 0.01)
    a = np.clip(amount[k], 0, 1)[:, None]
    rgb[k] = rgb[k] * (1 - a) + a * tint


def render(f, rgb):
    st = f.state
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, m, c = s.ear, f.dt / s.span, st["m"], st["c"]
    cream, pale, red, taut, ink = (f.colour[k] for k in ("cream", "pale", "band", "taut", "ink"))
    if f.discontinuity:
        st["wide"], st["hopped"] = 0.3, 9.0
        st["hit"] = {k: 0.0 for k in st["hit"]}
    phase = float(f.audio.beat) if f.audio.bpm else 0.0
    if ear.beat:
        st["count"] += 1
    if ear.beat or h.note:
        st["hot"][f.cube.rng.integers(0, 200, 14)] = 1.0      # letters pushed in
    st["hot"] *= np.exp(-beats / 0.8)
    if s.drop:
        st["count"], st["hopped"] = 0, 0.0
    st["hopped"] += beats
    st["hum"] += beats
    flying = s.storm > 0.5 and s.drops > 0 or s.since < 16
    build = float(np.clip(1 - s.togo / 16, 0, 1))
    n = st["count"]

    if not flying:                       # the bundle
        packed = 0.36 + 0.5 * ((s.opened % 64) / 64) if s.drive > 0.4 else 0.40 + 0.35 * min(1.0, s.calm / 64)
        packed = packed + 0.1 * build
        if s.togo < 4:                   # the last bar: held in tight
            packed = 0.12 + 0.05 * s.togo
        st["wide"] += (packed - st["wide"]) * (1 - np.exp(-beats / (1.5 if s.togo > 4 else 0.4)))
        wide = st["wide"] + 0.07 * ear.thump * s.drive
        block = st["paper"] * np.clip((wide - m) * 30, 0, 1) * st["front"]
        glow = (0.30 + 0.25 * s.drive + 0.2 * h.level) * (0.55 + 0.45 * st["luck"][st["leaf"]]) + 0.8 * st["hot"][st["leaf"]]
        blue = st["leaf"] % 3 == 1
        lit = (block * glow)[:, None]
        rgb += lit * np.where(blue[:, None], pale, cream)
        # the band: four red marks to a face, thinner, pinker and shaking as the bundle strains
        strain = max(build, np.clip((wide - 0.4) / 0.6, 0, 1))
        shake = (0.02 + 0.09 * build) * np.sin(st["hum"] * 2 * np.pi * 2)
        band = np.clip((0.16 - 0.08 * strain + 0.05 * ear.thump - np.abs(c - shake)) * 40, 0, 1)
        rgb *= (1 - np.clip((0.24 - np.abs(c - shake)) * 40, 0, 1))[:, None]
        rgb *= s.light
        over(rgb, band * (0.6 + 0.4 * ear.thump) * s.hero_light, red * (1 - strain) + taut * strain)
        return

    # Loose: each letter lands on the beat and prints its airmail border on that face
    act = 0 if s.since < 32 else (s.scene + s.drops - 1) % 3
    border = np.array([red, cream * 0.55, ink, cream * 0.0], np.float32)[(st["kind"] + n) % 4]
    now = POST[n % 8]
    for k in st["hit"]:
        st["hit"][k] *= np.exp(-beats / 0.6)
    if ear.beat:
        st["hit"][now] = 1.0
        if s.drops % 2 == 0:             # second time round they go in opposite pairs
            st["hit"][now[0], -now[1]] = 0.8
    print_ = np.zeros(f.cube.n, np.float32)
    for k, i in st["faces"].items():
        v = st["hit"][k] if act == 0 else 0.0
        if k == (2, 1):
            v = max(v, 0.42 + 0.35 * ear.thump)
        if v > 0.05:
            print_[i] = np.maximum(print_[i], v)
    print_[at.corner] = 0.0              # corners stay dark, so the bouncing band is easy to follow
    rgb += print_[:, None] * border
    if act == 0:
        a, way = POST[(n + 1) % 8]       # the next one on its way out from the middle
        gone = phase ** 1.5
        over(rgb, np.clip((0.13 - np.abs(st["xyz"][:, a] * way - gone)) * 25, 0, 1), cream)
        over(rgb, st["paper"] * np.clip(1.5 - m / 0.2, 0, 1) * 0.5 * (1 - phase), pale)
    elif act == 1:                       # one great letter turning over and over
        st["roll"] += beats * np.pi / 4 * (1 + 0.8 * ear.thump)
        d = slab(turned(st["xyz"], 0.35 * np.sin(st["roll"] * 0.31), st["roll"], 0.3), 0.2)
        over(rgb, np.clip(-d * 25 + 0.5, 0, 1), cream)
        over(rgb, np.clip(1.4 - np.abs(d - 0.07) / 0.05, 0, 1), ink)
    else:                                # handfuls, out of the middle of every side at once
        for lag in (0, 1):
            out = (phase + lag) * 0.52
            over(rgb, np.clip((0.10 - np.abs(m - out)) * 30, 0, 1) * st["front"], pale if (n + lag) % 2 else cream)

    # The band: snaps into the top left corner, then ricochets on the snare
    if ear.snap and st["hopped"] > 0.8:
        st["hop"], st["hopped"] = st["hop"] + 1, 0.0
    if s.drop:
        st["hop"] = 0
    here = at.gaps[:, HOPS[st["hop"] % 8]]
    if s.since < 1.6:
        over(rgb, np.clip(1.5 - np.abs(here - 1.45 * (1 - s.since / 1.6) ** 1.5) / 0.07, 0, 1), red)
    size = 0.22 + 0.22 * np.exp(-st["hopped"] / 0.25)
    rgb[here < size + 0.05] *= 0.15
    over(rgb, np.clip((size - here) * 40, 0, 1), red)
    rgb *= max(s.light, 0.0)
