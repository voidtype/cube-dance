"""A cathedral of strings. Every edge of the cube is a string, and every light on it that matters
is a bow: a long gold bar that saws back and forth, never a chase.

The melody is the first violin. Each note is a new white-gold bow stroke, on the floor strings when
it's low, the columns in the middle and the vault when it climbs, changing direction every note.
Intro: candles at the feet of the columns, one per kick, and players joining one by one in the dark.
Breakdown: violet keystones overhead grow slowly down the arches while a leaning shaft of window
light passes through, and the players creep back in, trembling faster and faster.
First drop: the building goes black and two giant bows, gold and ruby sheets, saw through the whole
cube against each other. The frame burns white only where they cross. Later the sections answer in
canon, a rose window (a ring, half ruby, half cobalt) tumbles through, and a transept, the cathedral's
cross-shaped plan, turns on its axis. Second drop: strings are plucked, two dots racing from the
middle to the ends, one facing pair of strings per kick, and rose windows spin in four corners, then the other four.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, donut, inside, turned
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Adagio For Strings - Brennan Heart; HI-LO; Project Zeitgeist", "artist": "", "bpm": 150, "seconds": 203}
SWATCHES = {"vault": "#4a10e0", "gold": "#ffa318", "amber": "#ff6a00", "rosin": "#fff0c8",
            "ruby": "#f00a38", "cobalt": "#0a3cff"}
KNOBS = {"melody": Knob(1.0, 0, 1.5), "orchestra": Knob(1.0, 0, 1.5), "glass": Knob(1.0, 0, 1.5)}
PADS = {"pluck": Pad("fire", "rosin"), "rose": Pad("hold", "ruby")}

FLOOR, COLUMN, VAULT = 0, 1, 2


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    axis = np.abs(p).argmin(axis=1)          # the way each string runs
    u = p[np.arange(cube.n), axis]           # -1 to 1 along it
    tier = np.where(axis == 1, COLUMN, np.where(g.y > 0, VAULT, FLOOR))
    side = np.where(axis == 1, g.quarter, np.where(axis == 0, np.where(g.z > 0, 0, 2), np.where(g.x > 0, 1, 3)))
    string = tier * 4 + side                 # twelve strings, four to a section
    # The way up an arch: 0 at a column's foot, 1 at the keystone in the middle of a top rail
    arch = np.where(tier == COLUMN, 0.62 * g.up, np.where(tier == VAULT, 0.62 + 0.38 * (1 - np.abs(u)), -0.4 * (1 - np.abs(u))))
    # Each corner is a rose window: the angle round its own diagonal
    c = cube.corner_xyz[g.near]
    out = c / np.linalg.norm(c, axis=1, keepdims=True)
    off = cube.xyz - c
    flat = off - out * (off * out).sum(1, keepdims=True)
    e1 = np.cross(out, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(out, e1)
    turn = np.where(out.prod(axis=1) > 0, 1, -1)
    rose = np.arctan2((flat * e2).sum(1), (flat * e1).sum(1)) * turn
    for name in ("x", "y", "z", "up"):
        setattr(g, name, getattr(g, name).astype(np.float32))
    arch, rose = arch.astype(np.float32), rose.astype(np.float32)
    # Two bows leaning opposite ways, in metres from the middle
    lean = np.array([0.55, 0.78, 0.30])
    lean /= np.linalg.norm(lean)
    return {"xyz": cube.xyz.astype(np.float32), "down": (cube.xyz @ lean).astype(np.float32),
            "cross": (cube.xyz @ (lean * [-1, 1, -1])).astype(np.float32),
            "odd": out.prod(axis=1) > 0, "plucks": [],
            "desk": ((g.lane - 0.5) * 1.9).astype(np.float32), 
            "hero": Hero("voice", 300, 1200), "score": Score(), "at": g, "u": u.astype(np.float32), "axis": axis,
            "tier": tier, "side": side, "string": string, "arch": arch, "rose": rose,
            "strokes": [], "way": 1, "seat": 0, "mid": 0.4, "climbs": [], "bow": 0.0, "candle": np.zeros(4), "lit": 0,
            "players": np.zeros(12), "pluck": 9.0, "night": 0.0, "shaft": 0.0, "petal": 0.0, "build": 0.0,
            # the order the players come in: a cello, one across from it, then up to the violins
            "enter": np.array([4, 6, 8, 10, 5, 7, 9, 11, 0, 2, 1, 3])}


def bar(u, centre, half, soft=9.0):
    return np.clip((half - np.abs(u - centre)) * soft, 0, 1)


def render(f, rgb):
    st, h, g, c, k = f.state, f.state["hero"], f.state["at"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, u, tier, string = s.ear, st["u"], st["tier"], st["string"]
    if f.discontinuity:
        st["strokes"].clear(), st["climbs"].clear(), st["plucks"].clear()
        st["players"][:], st["candle"][:] = 0, 0
        st["pluck"], st["night"], st["build"] = 9.0, 0.0, 0.0
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    second = s.drops >= 2
    acts = ("roses", "transept", "bows", "window") if second else ("bows", "canon", "window", "transept")
    act = acts[s.scene % 4] if s.drops else "bows"
    storm, calm = s.storm, 1 - s.drive

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # Players tremble faster as the drop comes near
    push = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else ear.lift
    ease("build", push * calm, 2.0)
    # The vault shows once the building is built, brighter as the beat falls away
    ease("night", alive * (1 - storm) * max(calm * (s.calm > 4), 0.6 * (s.opened > 64 or s.drops > 0)), 4.0 if storm < 0.4 else 1.0)
    build = st["build"]
    st["bow"] += way * beats * (0.5 + 0.5 * storm + 1.5 * build**2)
    st["shaft"] += way * beats / 24
    st["petal"] += way * beats * (0.25 + 0.35 * ear.rumble)
    st["pluck"] += beats
    if s.drop or f.pad["pluck"].pressed:
        st["pluck"] = 0.0

    # --- the vault: violet ribs and a leaning shaft of window light ----------------------
    if st["night"] > 0.01:
        # The vault draws itself down from the keystones as the build grows
        edge = 0.86 - 0.34 * build + 0.05 * np.sin(np.pi * st["shaft"] * 6)
        rib = np.clip((st["arch"] - edge) * 22, 0, 1)
        rgb += c["vault"] * (rib * st["night"] * 0.9)[:, None]
        lean = (0.55 * g.x + 0.35 * g.z + 0.5 * g.y)
        place = 1.5 * np.sin(np.pi * st["shaft"] * 1.3)
        ray = np.exp(-np.square((lean - place) / 0.13))
        rgb += (c["ruby"] * 0.55 + c["cobalt"] * 0.45) * (ray * st["night"] * 0.9 * k["glass"])[:, None]

    # --- candles: one foot of the building per kick ----------------------------------------
    bare = s.drive * (1 - storm)
    st["candle"] *= np.exp(-beats / 0.7)
    if ear.beat and s.drive > 0.4:
        st["lit"] += 1
        st["candle"][(0, 2, 1, 3)[st["lit"] % 4]] = 1.0
        if second and storm > 0.3 and act in ("roses", "window"):
            st["plucks"] = st["plucks"][-2:] + [[0.0, (st["lit"] * 5) % 12]]
        elif act != "bows" or storm < 0.4 and s.opened > 32:
            st["climbs"] = st["climbs"][-2:] + [[0.0, st["lit"] % 2]]
    if bare > 0.01:
        flame = np.clip(1 - g.up / (0.10 + 0.22 * st["candle"][g.quarter]), 0, 1) * g.corner
        rgb += (c["amber"] * 0.7 + c["rosin"] * 0.3) * (flame * (0.10 + 0.9 * st["candle"][g.quarter]) * bare)[:, None]

    # --- kicks climb both feet of an arch and meet at the keystone ---------------------------
    rail = st["axis"] == 0
    for one in st["climbs"]:
        one[0] += beats
        if one[0] > 1.5:
            continue
        gap = 1.15 * one[0] ** 0.7 - st["arch"]
        lit = np.clip(gap * 14 + 1, 0, 1) * np.exp(-np.maximum(gap, 0) / 0.13) * (1 - one[0] / 1.5)
        lit = lit * np.where(tier == VAULT, rail == (one[1] == 0), tier == COLUMN)
        tone = c["ruby"] if second else c["vault"]
        rgb += tone * (lit * s.drive * (0.4 + 0.75 * storm))[:, None]

    # --- the orchestra: every string has a player ------------------------------------------
    if storm > 0.3:
        want = np.zeros(12)                  # in the storm most players rest
        if act == "canon":                   # sections answer each other, two beats each
            want[[4 * ((ear.beats // 2) % 3) + i for i in range(4)]] = 1.0
        want = want * storm
    elif s.drive > 0.5:
        want = np.zeros(12)
        want[st["enter"][:min(8, s.opened // 12) if not s.drops else 6]] = 0.4
    else:
        want = np.zeros(12)
        want[st["enter"][:int(12.9 * build)]] = 0.25 + 0.5 * build
    st["players"] += (want * alive - st["players"]) * (1 - np.exp(-beats / 0.35))
    loud = st["players"][string]
    if loud.max() > 0.01:
        # Neighbours a quarter stroke apart and sections at their own pace: real counterpoint
        pace = np.array([0.5, 1.0, 1.0])[tier]
        angle = np.pi * st["bow"] * pace + st["side"] * np.pi / 2 + tier * 0.7 + st["desk"]
        centre = 0.62 * np.cos(angle)
        bow = bar(u, centre, 0.25 + 0.12 * storm, 25)
        speed = np.abs(np.sin(angle))
        shake = 1 - build * 0.6 * (0.5 + 0.5 * np.sin(np.pi * 4 * st["bow"] + st["side"]))
        rgb += (c["amber"] * 0.45 + c["gold"] * 0.55) * (
            bow * (0.35 + 0.65 * speed) * shake * loud * (0.42 + 0.9 * storm + 0.25 * ear.thump) * k["orchestra"])[:, None]

    # --- two giant bows saw through the building, white where they cross ---------------------
    age = st["pluck"]
    big = storm if s.drops else np.clip(storm * 2.5 - 1.5, 0, 1)  # not in the intro
    if big > 0.05 and act == "bows":
        saw = 1.55 * np.cos(np.pi * age / 4)          # a full stroke takes four beats, starting on the drop
        half = 0.24 + 0.09 * ear.thump
        one = inside(np.abs(st["down"] - saw) - half)
        two = inside(np.abs(st["cross"] + saw) - half)
        both = one * two
        rgb += (c["gold"] * (1.3 * (one - both))[:, None] + (c["cobalt"] if second else c["ruby"]) * (1.3 * (two - both))[:, None]
                + c["rosin"] * (1.8 * both)[:, None]) * big * k["orchestra"]
    # --- the transept: the plan of a cathedral, two upright sheets turning on the middle -------
    if storm > 0.05 and act == "transept":
        a = np.pi * age / 16
        x, z = st["xyz"][:, 0], st["xyz"][:, 2]
        nave = inside(np.abs(np.cos(a) * x + np.sin(a) * z) - 0.13)
        aisle = inside(np.abs(np.cos(a) * z - np.sin(a) * x) - 0.13)
        glow = 1.3 * storm * (0.6 + 0.4 * ear.thump)
        rgb += (c["gold"] * nave[:, None] + c["cobalt"] * aisle[:, None]) * glow
    # --- the rose window tumbles through, half ruby, half cobalt -------------------------------
    if storm > 0.05 and act == "window":
        a = np.pi * age / 8
        q = turned(st["xyz"], a, 0.9 + 0.5 * np.sin(a / 2), 0.0)
        ring = inside(donut(q, 1.55, 0.26 + 0.08 * ear.thump))
        pane = np.arctan2(q[:, 2], q[:, 0]) + a * 2
        glass = np.where((np.sin(pane) > 0)[:, None], c["ruby"], c["cobalt"])
        rgb += glass * (ring * (np.abs(np.sin(3 * pane)) > 0.2) * 1.3 * storm * k["glass"])[:, None]
    # --- rose windows in four corners, then the other four ------------------------------------
    glass = max(storm * (act == "roses"), f.pad["rose"].held) * k["glass"]
    if glass > 0.01:
        turn = st["rose"] - st["petal"]
        petal = np.clip(np.sin(3 * turn) * 6, -1, 1)
        pane = np.where((petal > 0)[:, None], c["ruby"], c["cobalt"])
        awake = np.maximum(st["odd"] == ((ear.beats // 4) % 2 == 0), f.pad["rose"].held)
        rgb += pane * (g.corner * awake * np.abs(petal) * glass * (0.8 + 0.6 * ear.thump))[:, None]
    # --- each kick plucks a string and the one facing it: dots race from the middle to the ends
    for one in st["plucks"]:
        one[0] += beats
        if one[0] < 1.4:
            far = min(1.0, one[0] ** 0.7)
            mine = (string == one[1]) | (string == (one[1] // 4 * 4 + (one[1] + 2) % 4))
            dots = mine * bar(np.abs(u), far, 0.22, 25) * (1 - (one[0] / 1.4) ** 2)
            rgb += c["gold"] * (1.8 * dots * storm)[:, None]

    rgb *= (1 - (0.45 + 0.15 * calm - 0.25 * storm) * h.shine) * s.light

    # --- the drop ----------------------------------------------------------------------------
    # First, the two bows start their stroke from opposite corners of a black building. Second (or
    # the pad): every column is plucked at once, then every rail, as hard bars that split and part.
    if age < 3 and (s.drops != 1 or s.since > 4):
        gone = age - np.array([0.75, 0.0, 0.75])[tier]
        far = np.clip(gone, 0, 1.2) ** 0.7
        split = (gone >= 0) * bar(np.abs(u), far, 0.20, 25) * np.exp(-np.maximum(gone - 0.8, 0) / 0.2)
        rgb *= min(1.0, 0.1 + age / 2)
        rgb += (c["gold"] * 0.8 + c["ruby"] * 0.2) * (1.3 * split)[:, None]

    # --- the melody: the first violin -------------------------------------------------------
    if h.note:
        st["way"] *= -1
        st["seat"] += 1
        # High and low are judged against the tune so far
        lift = h.pitch - st["mid"]
        st["mid"] += 0.12 * lift
        where = VAULT if lift > 0.05 else FLOOR if lift < -0.09 else COLUMN
        st["strokes"] = st["strokes"][-3:] + [[0.0, 0.0, where, st["seat"] % 4, st["way"]]]
    for one in st["strokes"]:
        newest = one is st["strokes"][-1]
        one[0] += beats
        one[1] += 0.0 if newest and h.on else beats
        glow = np.exp(-one[1] / 0.45)
        if glow < 0.03:
            continue
        pair = st["side"] % 2 == one[3] % 2 if storm > 0.4 or one[2] == COLUMN else st["side"] == one[3]
        facing = np.where(st["side"] >= 2, -1, 1)  # the desk opposite bows the other way
        centre = -0.5 * one[4] * facing * np.cos(np.pi * min(one[0], 40) / 2)
        mine = (tier == one[2]) & pair
        bow = bar(u, centre, (0.46 - 0.16 * storm) * f.size, 20) * mine
        ringing = mine * 0.4 * np.clip(9 * np.square(np.sin(np.pi * 2.5 * (u + 1))) - 8, 0, 1)  # beads
        tone = c["rosin"] * glow**2 + c["gold"] * (1 - glow**2)
        power = glow * k["melody"] * alive * s.hero_light * (0.55 + 0.6 * h.level if newest else 0.45)
        rgb += tone * (bow * power * 1.25)[:, None] + c["gold"] * (ringing * power)[:, None]
    f.light("pluck", c["rosin"], 0.2 + 0.8 * build)
    f.light("rose", c["ruby"], 0.2 + 0.8 * storm)
