"""A pressure cooker with a filthy mouth, for Mylo's talkbox. The four posts are sight glasses:
hard blocks climb them a notch per kick, going from cold teal through amber to red. In the intro
one glass fills, then the next. Every syllable of the talkbox shears a bolt: a white-hot bar
snaps open on a rail and on the one diagonally opposite, as wide as the voice is loud, then cools to a line of cherry rivets.

In the breakdown the kitchen is dark: one glass creeps up alone and wisps of steam leak out.
At the drop the valve goes. The red columns empty in a beat, steam shoots out of the corners and
the lid, a flat brass sheet, tumbles end over end through the frame. Eight bars later the
pressure has built again and something else gives: loose bolts hopping round the frame, a hot
pipe swinging, glasses trading their load. The second drop splits the boiler instead: a shell
of light bursts from a bottom corner and two lids tumble against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, slab, skin, tube, turned

API = 1
SONG = {"title": "Drop the Pressure", "artist": "", "bpm": 129, "seconds": 257}
SWATCHES = {"cold": "#00a88c", "amber": "#ff8a00", "red": "#ff1408", "cherry": "#8c0610",
            "steam": "#9fd8ff", "white": "#fff2d8", "brass": "#ffb01c"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "steam": Knob(0.8, 0, 1.2), "gauge": Knob(0.8, 0, 1.2)}
PADS = {"valve": Pad("fire", "steam"), "lid": Pad("hold", "brass")}
MARKS = 16                                  # blocks up a glass
VALVES = (2, 5, 7, 0, 3, 4, 6, 1)           # corners, each far from the one before
BOLTS = ((1, 1), (0, -1), (3, 1), (2, -1))  # side, top or bottom


def setup(cube):
    g = Place(cube)
    flat = np.abs(np.stack((g.x, g.z), 1))
    glass = (flat > 0.7).all(axis=1)
    mark = np.minimum((g.up * MARKS).astype(int), MARKS - 1)
    rails = []
    for side, top in BOLTS:                 # one rail: where it is, and metres from its middle
        across, along = ((g.z, g.x), (g.x, g.z))[side % 2]
        way = 1 if side < 2 else -1         # and the rail diagonally opposite: a bolt shears into two halves
        one = (across * way > 0.7) & (g.y * top > 0.7)
        other = (across * way < -0.7) & (g.y * top < -0.7)
        rails.append((np.flatnonzero(one | other), along))
    rails = [(i, np.abs(along[i]), np.abs(along[i] * 4 % 1 - 0.5) < 0.17) for i, along in rails]
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "glass": np.flatnonzero(glass), "mark": mark, "slot": g.up * MARKS % 1 < 0.78, "rails": rails,
            "noise": cube.rng.random(256).astype(np.float32), "bolts": Walkers(cube, 7),
            "p": 0.0, "jets": [], "heat": np.zeros(8), "wide": np.zeros(8), "now": 0, "valve": 0, "scene": -1,
            "tum": 0.0, "clock": 0.0, "thump": 0.0, "lid": 0.0, "wisp": 0.0, "seen": 0, "dump": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["jets"].clear()
        st["heat"][:] = 0
        st["p"], st["scene"], st["dump"] = 0.0, -1, 0.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6
    st["clock"] += beats * way
    st["thump"] = 1.0 if ear.beat and s.drive > 0.4 else st["thump"] * np.exp(-beats / 0.35)
    st["lid"] = 1.0 if f.pad["lid"].active else st["lid"] * np.exp(-beats / 0.5)

    def blow(corner, power=1.0, long=1.6):
        st["jets"].append([corner, 0.0, power, long])
        del st["jets"][:-6]

    # --- pressure: a notch per kick, and it always has to go somewhere
    turn = s.scene != st["scene"]
    st["scene"] = s.scene
    if s.drop or storm and turn and s.since > 8:
        st["dump"], st["p"] = max(st["p"], 0.9), 0.0
        for corner in ((3, 7) if s.drops % 2 else (0, 5)):
            blow(corner, 1.0, 3.0 if s.drop else 2.0)
    st["dump"] = max(0.0, st["dump"] - 0.8 * beats)
    if s.togo < 32:
        st["p"] += (1 - s.togo / 32 - st["p"]) * (1 - np.exp(-beats / 0.5))  # full exactly at the drop
    elif ear.beat and s.drive > 0.4:
        st["p"] += 1 / 32
    else:
        st["p"] += beats * alive / 90
    if st["p"] > 1 and s.togo > 32 and not storm:
        st["p"] = 0.3
        blow(VALVES[st["valve"] % 8], 0.7, 2.0)
    p = min(1.0, st["p"])

    # --- the four glasses
    i = st["glass"]
    mark, q = st["mark"][i], g.quarter[i]
    level = np.full(4, p)
    calm = s.drive < 0.4
    scene = s.scene % 4
    if calm:
        level = np.where(np.arange(4) == int(st["clock"] // 32) % 4, p, 0.0)
    elif not s.drops and s.opened < 40 and s.togo > 90 or not s.drops and s.opened < 34:                       # the intro: one glass, then the next
        level = np.clip(s.opened / 8 - np.arange(4)[[0, 2, 1, 3]], 0, 1)
    elif storm and scene == 3:              # they trade their load over each bar
        rock = 0.5 + 0.42 * np.sin(np.pi * st["clock"] / 2)
        level = np.array([rock, 1 - rock, rock, 1 - rock])
    elif storm:                             # two glasses only, the rest of the cube is for the blast
        level = p * (np.arange(4) % 2 == s.scene % 2)
    level = np.maximum(level, st["dump"])
    top = np.ceil(level * MARKS)[q]
    lit = (mark < top) & st["slot"][i]
    head = mark == top - 1
    warm = (mark / (MARKS - 1))[:, None]
    tint = np.where(warm < 0.5, c["cold"], np.where(warm < 0.8, c["amber"], c["red"]))
    glow = lit * (0.38 + 0.4 * st["thump"]) + lit * head * (0.6 + 0.4 * st["thump"])
    rgb[i] += tint * (glow * k["gauge"] * alive * (0.7 if calm else 1.0))[:, None]

    # --- what the blast threw about
    st["tum"] += beats * way * (0.5 + 0.9 * np.exp(-s.since / 4))
    show = max(s.storm if storm else 0.0, st["lid"]) * alive
    if show > 0.05:
        a = st["tum"] * np.pi / 4
        push = 0.7 + 0.3 * st["thump"]
        if scene == 0 or st["lid"] > 0.3:
            lift = 0.7 * np.sin(st["clock"] * np.pi / 8)
            d = np.abs(slab(turned(xyz, a * 0.5, a * 1.6, 0.3, (0, lift, 0)), 0.0))
            rgb += np.outer((d < 0.19) * show * push, c["brass"])
            if s.drops % 2 == 0:
                d = np.abs(slab(turned(xyz, -a * 0.5, -a * 1.6, 1.2, (0, -lift, 0)), 0.0))
                rgb += np.outer((d < 0.14) * show * push, c["red"])
        elif scene == 1:                    # bolts hop on the beat and sit still between
            st["bolts"].move(beats * 1.1 * st["thump"] ** 0.5)
            dots = st["bolts"].light(0.5 + 0.15 * st["thump"])
            rgb += np.outer((dots[:, :4].max(axis=1) > 0.3) * show, c["brass"])
            rgb += np.outer((dots[:, 4:].max(axis=1) > 0.3) * show, c["red"])
        elif scene == 2:                    # a red-hot pipe, swinging
            swing = 0.9 * np.sin(st["clock"] * np.pi / 8)
            d = tube(turned(xyz, st["clock"] * np.pi / 16, 1.1 + 0.4 * swing, 0, (swing, 0, 0)), 0.95)
            rgb += np.outer(np.minimum(1, 2 * skin(d, 0.26)) * show * push, c["red"])
    if s.drops and s.drops % 2 == 0 and s.since < 5:  # the boiler splits from a bottom corner
        d = ball(xyz - f.cube.corner_xyz[0], 4.6 * (1 - np.exp(-s.since / 1.6)))
        rgb += np.outer((np.abs(d) < 0.3) * (1 - s.since / 5), c["amber"])

    # --- steam: a jet runs out along the edges of its corner, its tail chasing the front
    if f.pad["valve"].pressed:
        blow(VALVES[st["valve"] % 8], 1.0, 2.5)
    if ear.beat and s.drive > 0.4:
        st["seen"] += 1
        if storm and st["seen"] % 2 == 0:
            st["valve"] += 1
            blow(VALVES[st["valve"] % 8], 0.75)
    st["wisp"] += beats * alive * calm
    if st["wisp"] > 6:
        st["wisp"] = 0.0
        st["valve"] += 1
        blow(VALVES[st["valve"] % 8], 0.4, 5.0)
    for jet in st["jets"]:
        jet[1] += beats
        corner, age, power, long = jet
        t = age / long
        if t < 1:
            gap = g.gaps[:, corner]
            j = np.flatnonzero((gap < 1.02 * (1 - (1 - t) ** 3)) & (gap > 1.02 * t * t))
            puff = st["noise"][(gap[j] * 26 - age * 7).astype(int) % 256] > 0.12 + 0.6 * t
            rgb[j] += (puff * power * (1 - t) ** 0.6 * k["steam"])[:, None] * c["steam"]
    st["jets"] = [jet for jet in st["jets"] if jet[1] < jet[3]]

    rgb *= s.light * (1 - 0.55 * h.shine)

    # --- the talkbox: each syllable shears a bolt
    st["heat"] *= np.exp(-beats / 0.6)
    if h.note:
        st["now"] = (st["now"] + 1) % len(BOLTS)
        st["heat"][st["now"]], st["wide"][st["now"]] = 1.0, 0.15
    n = st["now"]
    if h.on:
        st["heat"][n] = max(st["heat"][n], 0.9)
        st["wide"][n] += (0.3 + 0.65 * min(1, h.level) - st["wide"][n]) * (1 - np.exp(-f.dt / 0.05))
    for r, (j, far, rivet) in enumerate(st["rails"]):
        heat = float(st["heat"][r])
        if heat < 0.1:
            continue
        hot = r == n and (h.on or h.since < 0.12)
        if hot:
            rgb[j] = np.where((far < st["wide"][r])[:, None], c["white"] * k["voice"] * s.hero_light, rgb[j])
        else:
            light = rivet * (far < st["wide"][r] + 0.1) * heat * k["voice"] * s.hero_light
            rgb[j] += light[:, None] * (c["red"] * heat + c["cherry"])
    np.clip(rgb, 0, 1, out=rgb)
