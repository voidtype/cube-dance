"""A flea in a glass jar. It's too quick to follow: a hot white speck that sits in a corner and twitches, and
then all there is to see is the ruler-straight line it left from one corner to the next, draining away from
the tail, and a blue ping in the glass where it hit. The bass winds the screw thread of the jar, thin blue
turns climbing the posts. As the drums fill in, more lines cross. At the drop the lid is off: for one bar every
post is a white line shooting up and out of the top and the rim bursts in two, then the flea comes back with nine
friends and every kick and snare throws half of them at the glass. Every eight bars they change their habits: each for
itself, then as mirrored pairs, then all together, up the posts on the kick and along the rails on the
snare. After the second drop the
glass and its pings turn acid green.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ricochet", "artist": "Reso", "bpm": 172, "seconds": 344}
SWATCHES = {"flea": "#fff8ec", "ping": "#0a5cff", "glass": "#0b2f8c", "acid": "#9dff00"}
FLEAS = 10
FRONT = (1, 3, 5, 7)  # corners: +4 is right, +2 is up, +1 is the crowd's side


def setup(cube):
    at = Place(cube)
    legs = {(a, a ^ d): cube.route(a, a ^ d) for a in range(8) for d in (1, 2, 4)}
    turn = np.arctan2(at.z, at.x) / (2 * np.pi)
    return {"hero": Hero("bass", 50, 240), "score": Score(), "at": at, "legs": legs, "rng": cube.rng,
            "sits": [1, 7, 5, 3, 1, 7, 3, 5, 1, 7], "hops": [], "pings": np.full(8, 9.0, np.float32),
            "thread": (at.up * 5 + turn).astype(np.float32), "wind": 0.0, "gaps": at.gaps.astype(np.float32),
            "wall": (at.up < 0.9) & (at.up > 0.1), "rim": at.up > 0.9, "half": 0, "twitch": 0.0, "axis": 0,
            "clang": 0.0, "rest": 9.0, "lid": True}


def leap(st, i, way=None, late=0.0):
    """Send flea i along one edge. It keeps to the crowd's side, with a rare trip round the back."""
    a = st["sits"][i]
    if way is None:
        front = a & 1
        way = 1 if st["rng"].random() < (0.12 if front else 0.75) else int(st["rng"].choice((2, 4)))
    b = a ^ way
    st["hops"].append([-late, a, b])
    st["sits"][i] = b


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["hops"].clear()
        st["pings"][:] = 9.0
        st["lid"] = True
    alive = min(1.0, 3 * f.energy)
    busy = s.drive > 0.45
    party = s.drops > 0 and busy
    tense = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    mode = s.scene % 3
    away = s.since < 4  # the bar with the lid off
    many = (FLEAS if party else 4 if busy else 1) if tense == 1 else 1

    # --- who jumps ------------------------------------------------------------------
    st["rest"] += beats
    hit = (ear.beat or ear.snap) and st["rest"] > 0.89
    if hit:
        st["rest"] = 0.0
    if s.drop:
        st["hops"].clear()
        st["lid"], st["clang"] = False, 1.0
        st["sits"] = [1, 5, 1, 5, 1, 5, 1, 5, 1, 5]
    if away:
        if ear.beat or s.drop:  # straight up and out, a volley on each beat
            for a in (1, 5, 0, 4):
                st["hops"].append([0.0, a, a ^ 2])
    elif not st["lid"]:
        st["lid"], st["clang"] = True, 1.0  # and the lid is slapped back on
        st["sits"] = [3, 7, 3, 7, 1, 5, 3, 7, 2, 6]
        for i in range(FLEAS):
            leap(st, i, late=0.25 * (i % 4))
    elif hit and (busy or ear.beat or h.note):
        if many == 1:
            leap(st, 0)
            if st["rng"].random() < 0.4:
                leap(st, 0, late=0.5)
        elif mode == 2 and party:
            st["axis"] = 2 if ear.beat and ear.beats % 2 == 0 else 4
            for i in range(4):  # one from every front corner that lies that way, in step
                st["sits"][i] = (1, 5, 3, 7)[i]
            pairs = (0, 1) if st["axis"] == 2 else (0, 2)
            for i in pairs:
                leap(st, i, st["axis"])
                leap(st, i, st["axis"], late=0.5 + 0.10 * (i != 0))
            leap(st, 6, late=0.25)
        elif mode == 1 and party:
            st["half"] = (st["half"] + 1) % 2
            for i in range(st["half"], 4, 2):
                a = st["sits"][i]
                way = 4 if st["rng"].random() < 0.4 else 2
                st["sits"][i + 4] = a ^ 4  # its mirror image
                leap(st, i, way, late=0.25 * i)
                leap(st, i + 4, way, late=0.25 * i)
        else:
            st["half"] = (st["half"] + 1) % (3 if party else 2)
            for n, i in enumerate(range(st["half"], many, 3 if party else 2)):
                leap(st, i, late=0.25 * (n % 4))
    st["hops"] = st["hops"][-12:]

    # --- the glass: the jar's screw thread, wound by the bass -----------------------------
    st["wind"] += beats * (0.06 + 0.9 * h.level * s.drive)
    st["clang"] *= np.exp(-beats / 0.9)
    st["pings"] += beats
    turns = np.clip(1.4 - np.abs((st["thread"] - st["wind"]) % 1.0 - 0.5) / (0.05 + 0.09 * h.level * s.drive), 0, 1)
    rgb += (c["acid"] * 0.3 if s.drops >= 2 else c["glass"]) * (turns * st["wall"] * (0.22 + 1.0 * h.level * s.drive) * tense * (not away))[:, None]
    ping = c["acid"] if s.drops >= 2 else c["ping"]
    if st["lid"]:
        rgb += c["ping"] * (st["rim"] * (0.10 + 0.8 * st["clang"]) * tense)[:, None]
    else:  # two halves of the rim fly apart from the middle
        gap = np.clip((np.abs(g.x) - s.since * 0.45) * 12, 0, 1)
        rgb += c["ping"] * (st["rim"] * gap * 1.2)[:, None]

    # --- pings: a shell of light in the glass round each corner that was hit ------------------
    young = np.flatnonzero(st["pings"] < 1.3)
    if len(young):
        age = st["pings"][young]
        shell = np.clip(1.5 - np.abs(st["gaps"][:, young] - 0.06 - 0.42 * age) / 0.07, 0, 1) * (1 - age / 1.3)
        rgb += ping * (shell.max(axis=1) * .63)[:, None]

    # --- the lines, straight and white, on top ----------------------------------------------
    rgb *= s.light
    show = alive * max(s.hero_light, 0.0)
    line = np.zeros(g.n, np.float32)
    last = 0.95 if busy else 1.5
    for hop in st["hops"]:
        was, hop[0] = hop[0], hop[0] + beats
        t = hop[0]
        if t <= 0:
            continue
        idx, along = st["legs"][hop[1], hop[2]]
        if was < 0.14 <= t:
            st["pings"][hop[2]] = 0.0
        head, tail = t / 0.14, max(0.0, t - 0.2) / (last - 0.2)
        on = (along <= head) & (along >= tail)
        # Keep the hot point tiny and let the tail drain continuously.
        # A second hop in quick succession needn't relight the entire rail.
        wake = .41 * max(0., 1 - t / last) + .17
        glow = wake + .26 * (along > min(head, 1) - .046) * (t < .27)
        line[idx] = np.maximum(line[idx], on * glow)
    st["hops"] = [hop for hop in st["hops"] if hop[0] < last]
    rgb *= (1 - 0.9 * np.minimum(line, 1))[:, None]
    rgb *= alive
    # The flea itself, sitting and twitching on the hats
    st["twitch"] += f.dt * (3 + 25 * ear.air)
    if not away and not any(hop[0] < 0.14 for hop in st["hops"]):
        spot = 0.063 + 0.015 * np.sin(st["twitch"]) + 0.023 * ear.crack
        for i in range(1 if many == 1 else 4):
            line = np.maximum(line, np.clip((spot - st["gaps"][:, st["sits"][i]]) * 30, 0, 1))
    rgb += c["flea"] * (line * (.85 * show))[:, None]
