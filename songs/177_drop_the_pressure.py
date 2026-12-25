"""A pressure cooker with a filthy mouth, for Mylo's talkbox. The four posts are sight glasses:
hard blocks climb them a notch per kick, going from cold teal through amber to red. In the intro
one glass fills, then the next. Every syllable of the talkbox shears a bolt: a white-hot bar
snaps open on a rail and on the one diagonally opposite, as wide as the voice is loud, then cools to a line of cherry rivets.

In the breakdown the kitchen is dark and cold: one solid needle sways up and down two far posts, bolts
cool to teal and wisps of steam leak out. Then all four needles climb to red, and it goes black.
Each drop breaks a different part, in four beats of hard brass: the lid blows up through the frame,
the boiler cracks in two and the halves fly apart, the valve wheel spins loose. What was thrown
keeps flying after it: a tumbling lid, hopping bolts and a swinging pipe; then crossed lids, crossed
pipes and a swashplate that pumps the glasses; last the boiler itself, turning on its corner, cut
by the lid. Brass and red turn to steam wherever they cross. Under it all each chorus keeps its own
wreck standing in solid light: the lid's rim, the split posts, then two bent spokes of the wheel.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, slab, tube, turned

API = 1
SONG = {"title": "Drop the Pressure", "artist": "", "bpm": 129, "seconds": 257}
SWATCHES = {"cold": "#00a88c", "amber": "#ff8a00", "red": "#ff1408", "cherry": "#8c0610",
            "steam": "#9fd8ff", "white": "#fff2d8", "brass": "#ffb01c"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "steam": Knob(0.8, 0, 1.2), "gauge": Knob(0.8, 0, 1.2)}
PADS = {"valve": Pad("fire", "steam"), "lid": Pad("hold", "brass")}
MARKS = 16                                  # blocks up a glass
VALVES = (2, 5, 7, 0, 3, 4, 6, 1)           # corners, each far from the one before
ACTS = (("lid", "bolts", "pipe", "plate"), ("lids", "plate", "pipes", "bolts"),
        ("boiler", "swarm", "shells", "pipes"))        # what flies about, eight bars each, a row per chorus
BOLTS = ((1, 1), (0, -1), (3, 1), (2, -1))  # side, top or bottom


def setup(cube):
    g = Place(cube)
    flat = np.abs(np.stack((g.x, g.z), 1))
    glass = (flat > 0.7).all(axis=1)
    mark = np.minimum((g.up * MARKS).astype(int), MARKS - 1)
    crack = cube.xyz @ np.array([0.62, 0.45, -0.64])           # the boiler's split, corner to corner
    wheel = turned(cube.xyz, 0.5, 0.6, 0.35)
    rails = []
    for side, top in BOLTS:                 # one rail: where it is, and metres from its middle
        across, along = ((g.z, g.x), (g.x, g.z))[side % 2]
        way = 1 if side < 2 else -1         # and the rail diagonally opposite: a bolt shears into two halves
        one = (across * way > 0.7) & (g.y * top > 0.7)
        other = (across * way < -0.7) & (g.y * top < -0.7)
        rails.append((np.flatnonzero(one | other), along))
    rails = [(i, np.abs(along[i]), np.abs(along[i] * 4 % 1 - 0.5) < 0.17) for i, along in rails]
    # what each drop leaves standing: a few whole edges, four ways round
    high, low, wreck = g.y > 0.7, g.y < -0.7, []
    wreck.append([np.flatnonzero(high & (np.abs((g.x, g.z)[n % 2]) > 0.7)) for n in range(4)])
    wreck.append([np.flatnonzero(glass & (g.quarter % 2 == n % 2)) for n in range(4)])
    spokes = []
    for n in range(4):
        out = g.x * (0, -1, 0, 1)[n] + g.z * (1, 0, -1, 0)[n]
        spokes.append(np.flatnonzero(glass & (g.quarter % 2 == n % 2) | high & (out > 0.7) | low & (out < -0.7)))
    wreck.append(spokes)
    return {"wreck": wreck, "hero": Hero("voice", 280, 1300), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32),
            "tilt": (cube.xyz @ np.array([0.30, 0.93, -0.20])).astype(np.float32), "crack": crack.astype(np.float32),
            "wheel": (np.arctan2(wheel[:, 2], wheel[:, 0]) / (2 * np.pi) % 1).astype(np.float32),
            "glass": np.flatnonzero(glass), "mark": mark, "slot": g.up * MARKS % 1 < 0.78, "rails": rails,
            "noise": cube.rng.random(256).astype(np.float32), "bolts": Walkers(cube, 7),
            "p": 0.0, "jets": [], "heat": np.zeros(8), "wide": np.zeros(8), "now": 0, "valve": 0, "scene": -1,
            "tum": 0.0, "clock": 0.0, "thump": 0.0, "lid": 0.0, "wisp": 0.0, "seen": 0, "dump": 0.0,
            "hiss": False}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["jets"].clear()
        st["heat"][:] = 0
        st["p"], st["scene"], st["dump"] = 0.0, -1, 0.0
        st["hiss"] = False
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
        st["hiss"] = True
        if s.drop:
            st["jets"].clear()              # nothing but the break itself for the first beats
    if st["hiss"] and s.since > 2.8:        # and then the steam comes after it
        st["hiss"] = False
        for corner in ((3, 7) if s.drops % 2 else (0, 5)):
            blow(corner, 1.0, 2.0)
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
    act = ACTS[max(0, s.drops - 1) % 3][s.scene % 4]
    phase = st["clock"] * np.pi / 4         # the swashplate goes round once in two bars
    if calm:
        level = np.where((np.arange(4) == int(st["clock"] // 32) % 4) | (s.togo < 32), p, 0.0)
    elif not s.drops and s.opened < 40 and s.togo > 90 or not s.drops and s.opened < 34:  # the intro: one glass, then the next
        level = np.clip(s.opened / 8 - np.arange(4)[[0, 2, 1, 3]], 0, 1)
    elif storm and act == "plate":          # each is filled as far as the tilted plate above it lets it
        level = 0.5 + 0.4 * np.cos(np.pi / 4 + np.arange(4) * np.pi / 2 - phase)
    elif storm:                             # two glasses only, the rest of the cube is for the blast
        level = p * (np.arange(4) % 2 == s.scene % 2)
    level = np.maximum(level, st["dump"])
    top = np.ceil(level * MARKS)[q]
    lit = (mark < top) & st["slot"][i]
    head = mark == top - 1
    warm = (mark / (MARKS - 1))[:, None]
    tint = np.where(warm < 0.5, c["cold"], np.where(warm < 0.8, c["amber"], c["red"]))
    if calm:                                # just the needle, the glass under it is dark
        lit &= mark >= top - 3
        if s.togo >= 32:                    # and in the breakdown it is one solid bar, on two far posts
            pos = 0.5 + 0.36 * np.sin(st["clock"] * np.pi / 8)
            bar = (np.abs(g.up[i] - pos) < 0.13) & (q % 2 == int(st["clock"] // 32) % 2)
            lit = head = np.zeros(len(i), bool)
            hue = c["cold"] if pos < 0.5 else c["amber"] if pos < 0.76 else c["red"]
            tip = np.abs(g.up[i] - pos) < 0.025
            rgb[i[bar]] = hue * (0.95 * alive)
            rgb[i[bar & tip]] = c["white"] * alive
    glow = lit * (0.38 + 0.4 * st["thump"]) + lit * head * (0.6 + 0.4 * st["thump"])
    rgb[i] += tint * (glow * k["gauge"] * alive * (0.7 if calm else 1.0))[:, None]

    # --- what the blast threw about
    st["tum"] += beats * way * (0.5 + 0.9 * np.exp(-s.since / 4))
    show = max(s.storm if storm else 0.0, st["lid"]) * alive
    blast = s.drops > 0 and s.since < 4

    def cut(one, two=None):
        """Brass and red solids with hard sides, and steam where they cross."""
        push = show * (0.72 + 0.28 * st["thump"])
        rgb[one] = c["brass"] * push
        if two is not None:
            rgb[two] = c["red"] * push
            rgb[one & two] = c["steam"] * show

    if blast:                               # four beats that belong to this drop alone
        t = s.since
        rgb *= min(1.0, 0.08 + 0.23 * t)
        kind = (s.drops - 1) % 3
        if kind == 0:                       # the lid goes up through the frame with the brass behind it
            far, front = st["tilt"], -0.3 + 2.4 * (1 - np.exp(-t / 0.9))
            tail = -1.9 + 1.4 * t
            body = (far < front) & (far > tail)
            lip, end = body & (far > front - 0.32), body & (far < tail + 0.5)
        elif kind == 1:                     # it cracks from corner to corner and the halves fly apart
            far = np.abs(st["crack"])
            gap = 0.10 + 0.45 * t
            body = (far > gap) & (far < gap + 1.05 - 0.1 * t)
            lip, end = body & (far < gap + 0.16), body & (st["crack"] < 0)
        else:                               # the valve wheel: three spokes, spinning down as they narrow
            far = (st["wheel"] * 3 - 1.6 * (1 - np.exp(-t / 1.6))) % 1
            wide = 0.66 * (1 - t / 4) ** 0.7
            body = far < wide
            lip, end = body & (far > wide - 0.1), body & (far < wide * 0.3)
        rgb[body] = c["brass"]
        rgb[end] = c["red"]
        rgb[lip] = c["white"]
    if show > 0.05 and (not blast or st["lid"] > 0.3):  # the lid pad cuts through the break too
        a, now = st["tum"] * np.pi / 4, st["clock"]
        if st["lid"] > 0.3:
            act = "lid"
        if act in ("lid", "lids", "shells"):
            lift = 0.6 * np.sin(now * np.pi / 8)
            one = np.abs(turned(xyz, a * 0.5, a * 1.6, 0.3, (0, lift, 0))[:, 1]) < 0.24
            two = None
            if act == "lids":
                two = np.abs(turned(xyz, -a * 0.5, -a * 1.6, 1.2, (0, -lift, 0))[:, 1]) < 0.2
            elif act == "shells":           # the pot boils over from a new corner every two bars
                t = now % 8 / 8
                two = np.abs(ball(xyz - f.cube.corner_xyz[VALVES[int(now // 8) % 8]], 0.2 + 4.2 * t)) < 0.24
            cut(one, two)
        elif act in ("bolts", "swarm"):     # bolts hop on the beat and sit still between
            st["bolts"].move(beats * (1.1 if act == "bolts" else 1.8) * st["thump"] ** 0.5)
            dots = st["bolts"].light(0.5 + 0.15 * st["thump"]) > 0.3
            one, two = dots[:, :4].any(axis=1), dots[:, 4:].any(axis=1)
            if act == "swarm":              # and the last time they fly through a sheet of red heat
                two |= np.abs(turned(xyz, 0.6, 1.1, now * np.pi / 16)[:, 1]) < 0.16
            cut(one, two)
        elif act in ("pipe", "pipes"):      # a red-hot pipe, swinging
            swing = 0.9 * np.sin(now * np.pi / 8)
            red = np.abs(tube(turned(xyz, now * np.pi / 16, 1.1 + 0.4 * swing, 0, (swing, 0, 0)), 0.95)) < 0.17
            one = np.zeros(len(rgb), bool)
            if act == "pipes":
                one = np.abs(tube(turned(xyz, -now * np.pi / 16, 0.3 - 0.5 * swing, 0.5, (0, 0, -swing)), 0.8)) < 0.17
            cut(one, red)
        elif act == "plate":
            tip = 0.8 * (g.x * np.cos(phase) + g.z * np.sin(phase)) / np.sqrt(2)
            cut(np.abs(g.y - tip) < 0.13)
        elif act == "boiler":               # the pot itself, turning on its corner, cut by the lid
            pot = np.abs(box(turned(xyz, a * 0.7, 0.62, 0.78), 0.95, 0.95, 0.95)) < 0.19
            cut(np.abs(turned(xyz, -a * 0.5, 0.5 + a * 0.8, 0.3)[:, 1]) < 0.2, pot)

    if storm and not blast and s.drops:     # the wreck of this drop, whole edges that shift every bar
        kind, n = (s.drops - 1) % 3, int(st["clock"] // 4) % 4
        j = st["wreck"][kind][n]
        if kind == 1:                       # the split: each post is broken in the middle, wider on the kick
            j = j[np.abs(g.y[j]) > 0.14 + 0.16 * st["thump"]]
        hue = np.where((g.y[j] < 0)[:, None], c["red"], c["brass"]) if kind else c["brass"]
        rgb[j] = np.maximum(rgb[j], hue * (s.storm * alive * (0.8 + 0.2 * st["thump"])))

    # --- steam: a jet runs out along the edges of its corner, its tail chasing the front
    if f.pad["valve"].pressed:
        blow(VALVES[st["valve"] % 8], 1.0, 2.5)
    if ear.beat and s.drive > 0.4:
        st["seen"] += 1
        if storm and not blast and st["seen"] % 2 == 0:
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

    rgb *= s.light * (1 - 0.55 * h.shine * min(1.0, s.since / 4))

    # --- the talkbox: each syllable shears a bolt
    st["heat"] *= np.exp(-beats / 0.6)
    if h.note:
        st["now"] = (st["now"] + 1) % len(BOLTS)
        st["heat"][st["now"]], st["wide"][st["now"]] = 1.0, 0.15
    n = st["now"]
    cold = calm and s.togo > 32              # in the breakdown the metal is cold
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
            if storm and s.drops % 3 == 0 and s.drops and heat > 0.4:  # by the last chorus they stay red-hot
                light = np.maximum(light, (far < st["wide"][r]) * heat)
            rgb[j] += light[:, None] * (c["cold"] * (0.35 + 0.65 * heat) if cold else c["red"] * heat + c["cherry"])
    np.clip(rgb, 0, 1, out=rgb)
