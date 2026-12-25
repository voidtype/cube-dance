"""A cartoon mind explosion. The cube is a head, sawn through at the forehead.

The riff is stars: each note pops one at a corner, three spikes that shoot down its edges and
fly apart. In the intro a pair of googly eyes peers out of the dark while the kick rattles the
lid. A breakdown blows one slow bubblegum bubble. On the drop the lid is thrown open on its
hinge, a hard pink wedge of light with a cyan rim that claps on the kick and swings its hinge
to another side every bar. Then the eyes go mad, then bubbles swell, burst and drip down the
posts. The second drop takes the chin off too: two jaws, opposite hinges, in violet and lime.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "2-19. Lock 'N Load - Blow Ya Mind (Club Caviar Remix)", "artist": "", "bpm": 137.97, "seconds": 187}
SWATCHES = {"gum": "#ff1f86", "star": "#ffd000", "eye": "#fff4e6", "rim": "#00d8ff", "violet": "#6a14ff", "lime": "#9dff00"}
KNOBS = {"stars": Knob(1.0, 0, 1.5), "lid": Knob(1.0, 0.2, 1.4)}
PADS = {"star": Pad("fire", "star"), "bubble": Pad("fire", "gum")}

TOPS = (2, 3, 7, 6)  # the top corners in order round the cube
HOPS = (3, 4, 6, 1, 7, 0, 2, 5)  # each star is far from the last


def setup(cube):
    at = Place(cube)
    low, high = cube.xyz[:, 1].min(), cube.xyz[:, 1].max()
    posts = [np.flatnonzero(at.post & (at.quarter == q)) for q in range(4)]
    return {
        "posts": [(i, cube.xyz[i, 1]) for i in posts],
        "hero": Hero("lead", 440, 1250), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
        "corner": np.asarray(cube.corner_xyz), "gaps": at.gaps.astype(np.float32), "floor": low, "roof": high,
        "drip": cube.rng.random((4, 3)), "stars": [], "hop": 0, "beats": 0.0, "open": 0.0, "speed": 0.0,
        "hinge": 0.0, "look": 0.0, "lids": 0.0, "blink": 1.0, "blow": 0.0, "burst": 99.0, "mouth": 0, "count": 0,
    }


def eye(xyz, centre, sideways, look, lids, size):
    """A googly eye on a corner: how white, and how much iris, at every light."""
    p = xyz - centre
    white = (p[:, 0] ** 2 + p[:, 2] ** 2 + (p[:, 1] / max(lids, 0.06)) ** 2) < size * size
    q = p - np.asarray(sideways) * look * size * 0.55
    gap = np.sqrt(np.square(q).sum(axis=1))
    iris, pupil = gap < 0.58 * size, gap < 0.30 * size
    return (white & ~iris).astype(np.float32), (white & iris & ~pupil).astype(np.float32)


def wedge(at, open_, hinge, flip):
    """The gap under a lid that hinges on one side, and the lid's rim."""
    side = (np.cos(hinge) * at.x + np.sin(hinge) * at.z + 1) / 2
    up = at.y * flip - 0.06
    lid = up - open_ * 1.5 * np.clip(side, 0, 1.2)
    return ((up > 0) & (lid < 0)).astype(np.float32), (np.abs(lid) < 0.06).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stars"].clear()
        st.update(burst=99.0, blow=0.0, open=0.0, speed=0.0)
    st["beats"] += step
    beats, wild = st["beats"], s.storm > 0.5
    second = s.drops >= 2 or s.drops == 1 and s.scene >= 4 and wild
    scene = s.scene % 4 if wild else -1
    calm = s.calm > 3
    if ear.beat:
        st["count"] += 1

    # --- the lid: a springy thing thrown by the kick -------------------------
    if s.drop:
        st["speed"], st["open"] = 1.5, 0.4
    elif ear.beat and not calm:
        st["speed"] += (0.85 if wild else 0.20) * (1 if scene in (0, 3) else 0.5)
    st["speed"] += (-3.2 * st["open"] - 1.7 * st["speed"]) * min(step, 0.2)
    st["open"] = float(np.clip(st["open"] + st["speed"] * min(step, 0.2) * 2.2, 0, 1))
    goal = (st["count"] // 4) * np.pi / 2 + np.pi / 4
    st["hinge"] += (goal - st["hinge"]) * (1 - np.exp(-step / 0.12))

    world = np.zeros_like(rgb)
    if not calm and f.energy > 0.05:
        power = f.knob["lid"] * (1.0 if scene in (0, 3) else 0.75 if wild else 0.55)
        fill, rim = c["violet"] if second else c["gum"], c["lime"] if second else c["rim"]
        jaws = ((1, 0.0), (-1, np.pi)) if second and scene in (0, 3) else ((1, 0.0),)
        if scene not in (1, 2):
            for flip, off in jaws:
                gap, edge = wedge(at, st["open"], st["hinge"] + off, flip)
                world += (gap * (1 - edge) * power * 0.8)[:, None] * fill
                world += (edge * power)[:, None] * rim

    # --- the eyes: in the dark at first, mad in the storm, sleepy when it floats
    if h.note:
        st["look"] = float(np.clip(2.4 * h.pitch - 1.2, -1, 1)) if abs(2.4 * h.pitch - 1.2 - st["look"]) > 0.15 else -st["look"] or 1.0
    st["blink"] = min(1.0, st["blink"] + step * 3)
    if ear.beat and st["count"] % 8 == 0:
        st["blink"] = 0.0
    lids = (0.30 + 0.12 * np.sin(beats * np.pi / 8)) if calm else 1.0
    lids *= abs(2 * st["blink"] - 1)
    if scene in (-1, 1):
        size = (0.72 if second else 0.98) if scene == 1 else 0.74
        first = st["count"] // (4 if scene == 1 else 16)
        pairs = (0, 2) if scene == 1 and second else (0,)
        for pair in pairs:
            a, b = (st["corner"][TOPS[(first + pair + i) % 4]] for i in (0, 1))
            along = (b - a) / 2.6
            for j, corner in enumerate((a, b)):
                if scene == 1:  # rolling, each its own way
                    turn = beats * np.pi / 2 * (1 if j else -1)
                    toward, look = along * np.cos(turn) + np.array([0, -1, 0]) * abs(np.sin(turn)), 1.0
                else:
                    toward, look = along + np.array([0, -0.4, 0]), st["look"] + 0.25 * np.sin(beats * np.pi / 8)
                white, iris = eye(xyz, corner, toward, look, lids, size * (1 + 0.10 * ear.thump))
                bright = 0.95 if scene == 1 else 0.75
                world *= (1 - np.maximum(white, iris))[:, None]
                world += (white * bright)[:, None] * c["eye"] + (iris * bright)[:, None] * (c["lime"] if second else c["rim"])

    # --- bubblegum: swells, bursts on the beat and drips -----------------------
    blowing = calm or scene == 2 or s.togo < 16 and not wild
    if f.pad["bubble"].pressed:
        st["blow"] = 0.9
    if blowing or st["blow"] > 0:
        st["blow"] += step / (16 if calm else 7.5)
        pop = st["blow"] > 1 and (ear.beat or calm or st["blow"] > 1.2) or s.drop
        if pop:
            st["blow"], st["burst"] = 0.0, 0.0
            st["mouth"] += 1
        else:
            m = st["mouth"] % 4
            way = np.array([np.cos(m * np.pi / 2), 0, np.sin(m * np.pi / 2)])
            r = 0.35 + 1.45 * st["blow"] + 0.05 * np.sin(beats * np.pi * 2) * st["blow"]
            gap = np.sqrt(np.square(xyz - way * 1.25 - np.array([0, -1.0 + 0.8 * st["blow"], 0])).sum(axis=1)) - r
            film = (np.abs(gap) < 0.11).astype(np.float32) + 0.13 * (gap < -0.11)
            world += (film * (0.65 if calm else 0.95))[:, None] * c["gum"]
    st["burst"] += step
    if st["burst"] < 6:
        age, fade = st["burst"], min(1, (6 - st["burst"]) / 2)
        for q, (where, high) in enumerate(st["posts"]):
            for start in st["drip"][q]:
                head = st["roof"] - 1.1 * start - 0.30 * age ** 1.5 * (0.5 + start)
                world[where[(high > head) & (high < head + 0.14 + 0.09 * age)]] = c["gum"] * fade

    rgb += world * (1 - 0.45 * h.shine)
    rgb *= s.light

    # --- the stars, last and brightest ----------------------------------------
    if h.note or f.pad["star"].pressed:
        st["hop"] += 1
        where = HOPS[st["hop"] % 8]
        if scene in (-1, 1):  # keep out of the eyes
            where = (0, 5, 1, 4)[st["hop"] % 4]
        st["stars"].append([where, 0.0, 0.24 if scene == 1 else 0.40 if wild else 0.32])
        if second and scene == 2:
            st["stars"].append([7 - where, 0.0, 0.32])
    if s.drop:
        st["stars"] = [[i, 0.0, 0.42] for i in ((0, 1, 4, 5) if second else TOPS)]  # out of the open head, then out of the chin
    keep = []
    for star in st["stars"][-4 if s.since > 2 else -8:]:
        corner, age, reach = star
        gap = st["gaps"][:, corner]
        tip = 0.10 + reach * (1 - np.exp(-3.2 * age))
        tail = max(0.0, tip - 0.14 - 0.30 * np.exp(-1.6 * age)) if age > 0.35 else -1.0
        on = (gap < tip) & (gap > tail)
        fade = min(1.0, (1.6 - age) / 0.6)
        hot = on & (gap > tip - 0.07)
        power = min(1.0, f.knob["stars"] * fade) * s.hero_light
        rgb[on] = rgb[on] * (1 - fade) + c["star"] * power
        rgb[hot] = rgb[hot] * (1 - fade) + c["eye"] * power
        star[1] += step
        if star[1] < 1.6:
            keep.append(star)
    st["stars"] = keep
