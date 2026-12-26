"""One drop too many. A glass tap at the head of the nearest post lets go a clear bead for each
note. It speeds up as it falls through a lot of darkness, breaks the pool round the floor into
one ring, and a thread of pink curls away through the water and is gone. Then nothing. As the
song goes on the threads last longer before they fade, but the water always clears.

The drop is the half drop too many. The pool goes solid magenta to the brim, with a hard hot
surface, and stays that way for as long as the beat does. It slops on the bass, is stirred
into a leaning whirl, climbs the posts as four thick curls, and hangs in layers with clear
water between. Beads still fall, now punching white holes in the colour. When the beat goes
the colour sinks away and there is only the tap, the bead and the blank.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Scant", "artist": "Monuman", "bpm": 150, "seconds": 209}
SWATCHES = {"glass": "#c8fff4", "water": "#1d6f78", "pink": "#ff5fae", "magenta": "#ff0a86", "deep": "#6a0058"}
KNOBS = {"slop": Knob(1.0, 0, 2), "threads": Knob(1.0, 0.2, 1.5)}
PADS = {"bead": Pad("fire", "glass")}

FALL = 1.5  # beats from tap to pool
TOP, WATER, BED = 1.05, -1.02, -1.13  # metres: the tap, the water's surface, the middle of the pool


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    tap = cube.corner_xyz[7]
    post, _ = cube.route(7, 5)
    off = np.hypot(x - tap[0], z - tap[2])
    pool = np.flatnonzero(y < -.94)
    # Along the floor square from under the tap, both ways round, in edges: 0 there, 2 across from it
    side = np.minimum(np.abs(x - tap[0]), 2.6) / 2.6 + np.minimum(np.abs(z - tap[2]), 2.6) / 2.6
    way = np.where(np.abs(x - tap[0]) / 2.6 > np.abs(z - tap[2]) / 2.6, 0, 1)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "post": post, "py": y[post], "nozzle": np.flatnonzero((off < .32) & (y > 1.02)), "pool": pool,
            "far": off[pool], "side": side[pool].astype(np.float32), "way": way[pool], "wy": y[pool],
            "beads": [], "rings": [], "threads": [], "wait": 0.0, "count": 0, "stain": 0.0,
            "stir": 0.0, "weight": 0.0, "push": 0.0, "swell": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"].clear(), st["rings"].clear(), st["threads"].clear()
        st.update(stain=0.0, weight=.6, wait=0.0)
    alive = .3 + .7 * min(1.0, 3 * f.energy)
    y, pool, wy = st["y"], st["pool"], st["wy"]
    st["stir"] += beats * (-1 if f.reverse else 1)
    if s.drop:
        st["stain"] = st["weight"] = 1.0
        st["beads"].clear(), st["threads"].clear()
        st["rings"] = [[0.0]]
    else:
        # The weight of the bass, averaged over a few bars, holds the colour up. If the needle lands
        # after the chorus the pool has already been spoiled.
        st["weight"] += (max(s.drive, ear.rumble) - st["weight"]) * (1 - np.exp(-beats / 12))
        track = f.track
        spoiled = s.drops or track and any(p.kind == "chorus" and p.end <= (track.elapsed or 0) for p in track.phrases)
        to = 1.0 if spoiled and (st["weight"] > .4 or s.since < 32) else 0.0
        st["stain"] += (to - st["stain"]) * (1 - np.exp(-beats / (3 if to else 7)))
    stain = st["stain"]

    # --- the tap lets go. Sparse at first: one bead at a time
    st["wait"] += beats
    room = 7.5 if s.opened < 32 and not s.drops else 3.5 if stain < .5 else 1.8
    asked = h.note or ear.snap or ear.beat and st["wait"] > 2 * room
    if (asked and st["wait"] > room and s.hero_light > .5 and not s.drop) or f.pad["bead"].pressed:
        st["wait"] = 0.0
        st["count"] += 1
        st["beads"] = st["beads"][-3:] + [0.0]
    st["swell"] += (min(1.0, st["wait"] / room) - st["swell"]) * (1 - np.exp(-beats / .3))
    landed = [b for b in st["beads"] if b + beats >= FALL]
    st["beads"] = [b + beats for b in st["beads"] if b + beats < FALL]
    for _ in landed:
        st["rings"] = st["rings"][-3:] + [[0.0]]
        st["threads"] = st["threads"][-3:] + [[0.0, st["count"] % 2, st["count"] * 2.4]]

    # --- clear water: only its surface, one thin line round the floor
    clear = (1 - stain) * alive
    ripple = np.zeros(len(pool), np.float32)
    crest = np.zeros(len(pool), np.float32)
    for ring in st["rings"]:
        ring[0] += beats
        front = np.clip(1 - np.abs(st["side"] - ring[0] * .55) / .10, 0, 1) * np.exp(-ring[0] / 2.2)
        ripple += front * .06
        crest += front
    st["rings"] = [r for r in st["rings"] if r[0] < 4.5]
    line = np.clip(1.5 - np.abs(wy - WATER - ripple) / .035, 0, 1)
    rgb[pool] += c["water"] * (line * clear * .55)[:, None]
    rgb[pool] += c["glass"] * (crest * clear * .85)[:, None]

    # --- a thread of pink, let out through the water and swirled away
    keep = 4 + min(8, s.opened // 16)  # beats it lasts. Longer and longer
    for thread in st["threads"]:
        thread[0] += beats
        age = thread[0] / keep
        reach = 1.7 * (1 - np.exp(-3 * age))
        curl = BED + .17 * np.sin(TAU * (1.9 * st["side"] - .16 * thread[0]) + thread[2])
        body = (np.abs(wy - curl) < .05 + .05 * age) * (st["side"] < reach) * (st["side"] > .9 * age * age * reach)
        body = body * (st["way"] == thread[1])
        rgb[pool] += c["pink"] * (body * max(0.0, 1 - age) ** .7 * clear * k["threads"])[:, None]
    st["threads"] = [t for t in st["threads"] if t[0] < keep]

    # --- one too many
    if stain > .01:
        st["push"] = 1.0 if ear.kick else st["push"] * np.exp(-beats / .7)
        lean = k["slop"] * (.10 + .30 * st["push"]) * np.cos(TAU * st["stir"] / 4)
        up = 1 - np.exp(-s.since * 6)
        x, z = st["x"] / 1.3, st["z"] / 1.3
        scene = s.scene % 4 if s.drops else 1 + s.scene % 3
        if scene == 2:  # four thick curls climb out of it
            turn = (g.around * 2 + .30 * y - st["stir"] / 8) % 1
            inked = turn < .26
            edge = (turn > .22) & inked
        else:
            if scene == 1:  # stirred: the whole surface leans over and goes round
                a = TAU * st["stir"] / 8
                surface = -.45 + .62 * (x * np.cos(a) + z * np.sin(a))
            else:
                surface = -.52 + lean * (.8 * x + .6 * z) + .05 * np.sin(5 * x + 4 * z + st["stir"])
            surface = -1.4 + (surface + 1.4) * up * (.35 + .65 * stain)
            depth = surface - y
            inked = depth > 0
            edge = (depth > 0) & (depth < .11)
            if scene == 3:  # hung in layers, clear water between, rising
                depth = 1.0 - y
                layer = (y * .95 - st["stir"] / 16) % 1
                inked = layer < .36
                edge = (layer > .29) & inked
        fold = np.sin(4.2 * x + 2.2 * np.sin(2.6 * y + st["stir"] * .4) + 3.1 * z - st["stir"] * .5) > .15
        push = .62 + .25 * ear.rumble + .25 * st["push"]
        on = stain * alive * max(.4, s.storm if s.since < 20 else .9)
        rgb += c["magenta"] * (inked * np.where(fold, 1.0, .38) * push * on)[:, None]
        rgb += c["deep"] * (inked * ~fold * .5 * on)[:, None]
        rgb += c["pink"] * (edge * (.8 + .6 * h.level) * on)[:, None]
        for ring in st["rings"]:  # a bead goes in: a white hole opens in the colour
            hole = np.abs(st["side"] - ring[0] * .55) < .07
            rgb[pool] += c["glass"] * (hole * stain * np.exp(-ring[0] / 1.2) * .9)[:, None]

    rgb *= s.light

    # --- the tap and its bead, the brightest thing there is
    show = alive * s.hero_light
    rgb[st["nozzle"]] += c["glass"] * ((.10 + .35 * st["swell"] ** 3) * show)
    post, py = st["post"], st["py"]
    hang = np.clip(1.5 - np.abs(py - (TOP - .10 * st["swell"])) / (.02 + .07 * st["swell"]), 0, 1) * st["swell"] ** 2
    rgb[post] += c["glass"] * (hang * .9 * show)[:, None]
    for age in st["beads"]:
        part = age / FALL
        there = TOP - (TOP - WATER) * part ** 2
        gap = py - there
        bead = (np.abs(gap) < .13) + .55 * ((gap > 0) & (gap < .13 + .55 * part)) * np.clip(1 - gap / (.14 + .55 * part), 0, 1)
        rgb[post] += c["glass"] * (np.minimum(bead, 1) * 1.35 * show)[:, None]
    if s.since < 1.2:  # the half drop, touched off the tip: one white line all the way down
        gone = (py < TOP - 2.6 * s.since) * np.exp(-s.since / .5)
        rgb[post] += c["glass"] * (gone * 1.2)[:, None]
