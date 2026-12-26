"""A pufferfish that wants to be left alone. A small yellow ball with a white belly sulks in one corner of a dark
sea. A cold blue finger keeps creeping along an edge and pokes it on every snare: the fish flinches, squashes and
shrinks away. After eight pokes it has had enough and swims to another corner, and the finger follows.

The drop is one poke too many: it blows up to fill the frame, a spotted yellow skin swelling across all twelve
edges on the kick, with white spines jabbing out through the braces on the snare. Then it lets go and
flies round the frame like a loose balloon, leaving bubbles, and puffs itself up again corner by corner. Every
other drop it is truly furious: orange, still wedged in its corner, swelling until its skin reaches the far side."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "leavemealone (Nia Archives remix)", "artist": "Fred again.., Baby Keem & Nia Archives",
        "bpm": 174, "seconds": 179}
SWATCHES = {"skin": "#ffc400", "fury": "#ff4a00", "belly": "#fff4d8", "finger": "#19b4ff", "sea": "#0a2cff"}


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    at = Place(cube)
    s = np.sort(np.abs(xyz), axis=1)[:, 0]  # how far along its edge, from the middle
    spines = (np.abs(s - 0.62) < 0.045) | (np.abs(s - 0.84) < 0.045) | np.asarray(cube.diagonals)
    spots = (np.sin(8.5 * xyz[:, 0] + 1) + np.sin(8.5 * xyz[:, 1]) + np.sin(8.5 * xyz[:, 2] + 2)) > 1.25
    return {"hero": Hero("drums"), "score": Score(), "at": at, "xyz": xyz, "spines": spines.astype(np.float32),
            "spots": 1 - 0.85 * spots, "corners": np.asarray(cube.corner_xyz, np.float32) * 0.9,
            "home": 7, "axis": 0, "pokes": 0, "poke": 9.0, "flinch": 0.0, "spike": 0.0,
            "P": np.asarray(cube.corner_xyz[7], np.float64) * 0.9, "R": 0.5, "clock": 0.0, "fly": Walkers(cube, 1),
            "bubbles": [], "next": 0.0, "hop": 0}


def ramp(v):
    return np.clip(v, 0, 1)


def away(xyz, p):
    q = xyz - np.asarray(p, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", q, q))


def bubble(rgb, xyz, p, r, colour):
    """A small lit ball, looked for only near where it is."""
    k = np.flatnonzero(np.abs(xyz[:, 1] - p[1]) < r + 0.05)
    k = k[np.abs(xyz[k, 0] - p[0]) < r + 0.05]
    rgb[k] += ramp((r - away(xyz[k], p)) * 25)[:, None] * colour


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, xyz, y = s.ear, st["xyz"], at.up
    beats = f.dt / s.span
    if f.discontinuity:
        st["bubbles"] = []
    st["clock"] += beats
    now = st["clock"]
    raging = s.storm > 0.5 and s.drops > 0
    fury = raging and s.drops % 2 == 0
    scene = s.scene % 3 if raging else -1
    if s.drop and fury:
        st["home"] = 7 if s.drops % 4 else 1  # it blows up where everyone can see
    wedged = scene == 2 or (scene == 0 and fury)

    # --- the poke, on every snare, with a creeping approach in between
    st["poke"] += beats
    st["flinch"] *= np.exp(-beats / 0.55)
    st["spike"] *= np.exp(-beats / 0.45)
    if ear.snap and st["poke"] > 0.7:
        st["poke"], st["flinch"], st["spike"] = 0.0, 1.0, 1.0
        st["pokes"] += 1
        if st["pokes"] % 8 == 0 and scene != 1:  # had enough: off to the next corner
            st["home"] ^= int((4, 1, 4, 2)[st["pokes"] // 8 % 4])
            st["axis"] = int(f.cube.rng.integers(3))
    home = st["corners"][st["home"]]
    side = (st["axis"] + 1) % 3

    # --- where the fish wants to be, and how big
    grump = st["pokes"] % 8 / 8
    if scene == 1:
        st["fly"].move(beats * 0.85)
        puff = (s.since % 8) / 8
        goal, size, quick = st["fly"].at[0], 1.45 - 0.6 * puff, 0.12
        st["next"] -= beats
        if st["next"] <= 0:
            st["next"] = 0.33
            st["bubbles"] = st["bubbles"][-7:] + [[np.array(st["P"]), 0.0]]
    elif wedged:
        swell = 0.5 - 0.5 * np.cos(np.pi * s.since / 4)
        reach = 2.5 + 0.85 * swell if scene == 0 else 1.6 + 0.7 * ear.thump
        goal, size, quick = home, reach, 0.12
    elif scene == 0:
        goal, size, quick = np.zeros(3), 1.72 + 0.26 * ear.thump, 0.16
    else:
        goal = home.astype(np.float64).copy()
        goal[side] *= 1 - 0.42 * st["flinch"]  # shrinks away along another edge
        size, quick = (0.52 + 0.14 * grump + 0.03 * np.sin(1.2 * now)) * (1 - 0.35 * st["flinch"]), 0.22
    slow = quick if size > st["R"] or raging else 1.1  # goes down in a huff
    st["P"] += (goal - st["P"]) * (1 - np.exp(-beats / (quick if raging else 0.45)))
    st["R"] += (size - st["R"]) * (1 - np.exp(-beats / slow))
    P, R = st["P"], st["R"]

    # --- the sea: slow blue glints on the ceiling, bubbles up the posts
    quiet = 0.35 if raging else 1.0
    glint = np.sin(3.1 * xyz[:, 0] + 0.35 * now) + np.sin(2.7 * xyz[:, 2] - 0.27 * now)
    rgb += (ramp((glint - 1.0) * 9) * (y > 0.85) * 0.55 * quiet)[:, None] * c["sea"]
    rise = (1.5 * y - 0.16 * now * (0.6 + at.lane) + 7 * at.lane) % 1.0
    rgb += ((rise < 0.05) * (at.lane < 0.35) * at.post * 0.6 * quiet)[:, None] * c["finger"]

    # --- the finger: jumps on the snare, slides back and creeps in again
    if not raging:
        back = 0.75 * np.sin(np.pi * min(1.0, st["poke"] / 2.0)) ** 0.7 if st["poke"] < 2 else 0.35 + 0.1 * np.sin(now)
        tip = np.array(home, np.float64)
        tip[st["axis"]] -= np.sign(tip[st["axis"]]) * (0.62 + 1.25 * back)
        start = np.sign(tip[st["axis"]] - home[st["axis"]])
        behind = (xyz[:, st["axis"]] - tip[st["axis"]]) * start
        others = [j for j in range(3) if j != st["axis"]]
        near = (np.abs(xyz[:, others] - home[others]) < 0.36).all(axis=1)
        arm = near * ramp(behind * 30 + 1) * ramp((0.42 - behind) * 30)
        rgb += (arm * (0.75 + 0.5 * st["flinch"]))[:, None] * c["finger"]
    for b in st["bubbles"]:
        b[1] += beats
        b[0][1] += 0.12 * beats
        bubble(rgb, xyz, b[0], 0.42 - 0.08 * b[1], c["finger"])
    st["bubbles"] = [b for b in st["bubbles"] if b[1] < 3]
    rgb *= s.light

    # --- the fish, on top of everything
    d = away(xyz, P)
    body = ramp((R - d) * 25)
    if R > 0.9 and scene != 1:  # blown up it is only a skin
        body = body * ramp((d - R + (1.0 if wedged else 0.36)) * 25)
        body *= st["spots"]
    red = 0.9 if fury else min(0.75, grump * 0.8 + 0.3 * st["flinch"]) if not raging else 0.0
    tone = c["skin"] * (1 - red) + c["fury"] * red
    belly = ramp((P[1] - (0.75 if wedged else 0.45) * R - xyz[:, 1]) * 14) * body
    hush = s.hero_light * (0.8 + 0.4 * max(st["flinch"], ear.thump if raging else 0))
    rgb *= 1 - ramp(body)[:, None]
    rgb += ((body - belly) * hush)[:, None] * tone + (belly * hush)[:, None] * c["belly"]
    # spines: out through the braces on the snare, always a little when it is big
    if raging and scene != 1:
        far = 0.18 + 0.75 * st["spike"]
        jab = st["spines"] * ramp((d - R) * 25 + 0.5) * ramp((R + far - d) * 25)
        rgb += (jab * (0.55 + 0.75 * st["spike"]) * s.hero_light)[:, None] * c["belly"]
    elif st["flinch"] > 0.05:
        jab = ramp((d - R) * 25 + 0.5) * ramp((R + 0.22 * st["flinch"] - d) * 25) * (at.lane > 0.55)
        rgb += (jab * st["flinch"] * s.hero_light)[:, None] * c["belly"]
