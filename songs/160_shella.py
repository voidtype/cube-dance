"""A dancehall queen and her fan. A fan is flat, so it lives on one side of the cube at a time: from a hinge
at the foot of that side seven magenta ribs snap open and clap shut on the vocal and the snare, leaning
with a slow hip-sway, while the other sides stay dark. Gold bangles, loose tilted hoops on her bare arms
(the posts the fan isn't on), get tossed up by the drums, fall, rattle and settle.

Intro: two shut fans, solid magenta posts on opposite corners, drawn up out of one hand into the next, and one
fan shut to a hard sliver over two stepping heels, flicked open by each sung word. Breakdown: the
heels stop, the fans hang from the ceiling in plum, peeling open slowly, and one big gold bangle tumbles in the
dark. Before a drop everything claps shut. Drop: the fan is slapped open as solid cloth, every other fold bright
and the folds between them black, then it's ribs again and she spins. Each drop has its own: a pair from the
floor, a coral pair from the ceiling, then a great fan as big as the cube, a thick disc cutting through the frame,
and after that two of them, gold where they cross. Each word also lights one rib, low notes left, high notes right.
In a chorus: one fan, two dancers back to back, a fan passed round on every clap, one on the floor
against one on the ceiling, and in the late choruses the great fans come back, thin, wheeling through her.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Shella (Halogenix Remix)", "artist": "Chimpo, Kings Of The Rollers", "bpm": 175, "seconds": 239}
SWATCHES = {"magenta": "#ff0a8c", "gold": "#ffae18", "plum": "#5a0cc8", "coral": "#ff3a28", "blush": "#ffd0e4"}
KNOBS = {"fan": Knob(1.0, 0.4, 1.4), "sway": Knob(1.0, 0.0, 1.8), "bangles": Knob(1.0, 0.0, 1.5)}
PADS = {"snap": Pad("fire", "magenta"), "toss": Pad("fire", "gold"), "open": Pad("hold", "blush")}
RIBS = 3      # each side of the middle one
WIDE = 0.46   # radians between ribs when it's fully open


def _hinge(across, up):
    """The frame as seen from a fan's hinge: angle off straight up, and distance."""
    return np.arctan2(across, up).astype(np.float32), np.hypot(across, up).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    low = y < -0.9
    # Each side as its own two hinges see it, floor and ceiling, so only that side's lights are worked out
    sides = [np.flatnonzero(m) for m in (z > 0.86, x > 0.86, z < -0.86, x < -0.86)]
    views = [[_hinge((v * w)[i], 1.0 + (w * y)[i]) for w in (1, -1)] for i, v in zip(sides, (x, z, x, z))]
    return {
        "hero": Hero("voice", 300, 1000), "bass": Hero("bass"), "score": Score(), "at": at,
        "sides": sides, "views": views, "face": 0, "slaps": 9,
        "post": [np.flatnonzero((x * a > 0.86) & (z * b > 0.86)) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))],
        "tall": np.clip((y + 1.3) / 2.6, 0, 1).astype(np.float32), "beat": 0.0, "thrown": 0.0,
        "heels": [low & (x < -0.9), low & (x > 0.9)],
        "open": np.zeros(2), "speed": np.zeros(2), "snap": 0.0, "glint": 9.0, "way": 1, "phase": 0.0,
        "heel": np.zeros(2), "step": 0, "turn": 0,
        "h": np.array([-0.90, -0.62, -0.34, -0.06]), "v": np.zeros(4), "rattle": np.zeros(4),
        "spin": np.arange(4) * 1.7, "xyz": cube.xyz.astype(np.float32),
        "slap": 0.0, "wheel": 0.0, "rib": 0.0, "struck": 0.0,
    }


def fan(view, middle, opened, glint, way):
    """Ribs, cloth and the glint that runs over them, all with hard sides."""
    angle, r = view
    q = (angle - middle) / (0.022 + WIDE * max(0.0, opened))
    rib = np.clip(np.rint(q), -RIBS, RIBS)
    off = np.abs(q - rib) * (0.022 + WIDE * max(0.0, opened)) * r
    away = r > 0.3
    ribs = np.clip((0.10 - off) / 0.02, 0, 1) * away
    cloth = (np.abs(q) < RIBS) & away
    run = np.clip(1.2 - np.abs(rib * way + RIBS - glint), 0, 1)
    return ribs, cloth, run, rib, np.floor(q) % 2 == 0


def great(xyz, yaw, pitch, roll, twist, half):
    """A fan as big as the cube: a thick disc through the middle, every other fold of it cut away."""
    p = turned(xyz, yaw, pitch, roll)
    light = inside(slab(p, half), 0.015)
    cut = np.flatnonzero(light)
    light[cut] *= np.sin(5 * np.arctan2(p[cut, 0], p[cut, 2]) + twist) > 0
    return light


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g, s = st["hero"], st["at"], st["score"]
    s.follow(f, h)
    ear, span = s.ear, s.span
    bass = st["bass"].hear(f.audio, ear, dt, span)
    beats = dt / span
    if f.discontinuity:
        st["open"][:] = st["speed"][:] = st["v"][:] = st["rattle"][:] = 0
        st["glint"] = 9.0
        st["slap"] = st["struck"] = 0.0
    alive = min(1.0, 3 * f.energy)
    moving = 0 if f.freeze else -1 if f.reverse else 1
    storm, drive = s.storm, s.drive
    calm = float(np.clip(1 - 2 * drive, 0, 1))
    rest = calm > 0.5 and s.drops > 0                   # the breakdown, not the intro
    shut = s.togo < 4                                   # she claps it shut before the drop

    # Hips: hang on one side, then swing over quickly. Four beats there and back, slower at rest.
    st["phase"] += moving * beats * (0.25 if calm < 0.5 else 0.0625)
    hip = float(np.tanh(2.2 * np.sin(2 * np.pi * st["phase"])))
    sway = 0.42 * hip * k["sway"]

    act, late = 0, 0
    if storm > 0.3:
        act = (s.scene + (0 if s.drops < 2 else 1 + s.drops % 2)) % 4
        if s.drops > 2 and (s.since < 8 or s.scene % 2):
            late = 1 if s.drops == 3 else 2             # how many great fans

    # --- what the fan does
    clap = h.note or f.pad["snap"].pressed or (ear.snap and storm > 0.3)
    if clap and st["glint"] > 2:
        st["glint"], st["way"] = 0.0, -st["way"]
        st["snap"] = 1.0
        st["turn"] += 1
        if act == 2 or act != 1 and st["turn"] % 8 == 0:
            st["face"] = (st["face"] + 1) % 4
    if s.drop:
        st["open"][:], st["speed"][:] = 0.0, 26.0
        st["glint"], st["snap"], st["slaps"] = 0.0, 1.0, 0
        st["slap"] = 1.0
    spinning = s.since < 8
    if spinning and int(s.since) > st["slaps"]:         # the drop: a fan slapped open on the next side, every beat
        st["slaps"] = int(s.since)
        st["face"] = (st["face"] + (1 if s.drops % 2 else -1)) % 4
        if st["slaps"] % 2 == 0:
            st["slap"] = 0.8
        st["open"][:], st["speed"][:] = 0.0, 22.0
        st["glint"], st["snap"] = 0.0, 1.0
    st["glint"] += 14 * beats
    st["snap"] *= np.exp(-beats / 0.9)
    st["slap"] = max(0.0, st["slap"] - beats / 1.7)     # the cloth: full, then gone, no haze
    if h.note:
        st["rib"], st["struck"] = float(np.rint((2 * h.pitch - 1) * RIBS)), 1.0
    st["struck"] *= np.exp(-beats / (0.5 + 1.5 * h.level))
    voice = max(h.shine * h.level, 0.0)
    if spinning:
        goal = 1.0
    elif shut:
        goal = 0.0
    elif rest:
        goal = min(0.95, 0.10 + s.calm / 40)            # peels open, slowly
    else:
        goal = 0.05 + 0.20 * storm + max(0.9 * voice * (0.45 + 0.55 * storm), st["snap"] * (0.35 + 0.6 * storm))
    goal = max(goal, float(f.pad["open"].held))
    # In a pair the second fan answers: it's open while the first is shut
    goals = np.array([goal, 0.0 if spinning else goal if rest or shut else storm * (0.95 - 0.85 * goal)])
    stiff, damp = (3.0, 3.4) if rest and not shut else (170.0, 17.0)
    small = min(beats, 0.2) / 4
    for _ in range(4):                                  # a spring, so it overshoots like a wrist
        st["speed"] += (stiff * (goals - st["open"]) - damp * st["speed"]) * small
        st["open"] = np.clip(st["open"] + st["speed"] * small, 0, 1.15)
    one, two = st["open"]

    pearl = c["blush"]
    lead = np.zeros(len(rgb), np.float32)               # the fan's ribs, drawn last
    hot = np.zeros(len(rgb), np.float32)
    struck = np.zeros(len(rgb), np.float32)             # the rib this word landed on
    other = np.tile(c["magenta"].astype(np.float32), (len(rgb), 1))
    cloth_light = (0.10 + 0.08 * storm + 0.30 * storm * st["snap"]) * k["fan"] * alive

    bare = np.ones(len(rgb), bool)                      # her arms: the sides with no fan

    def show(face, middle, opened, tint="magenta", hung=False):
        side = st["sides"][face % 4]
        ribs, cloth, run, rib, fold = fan(st["views"][face % 4][int(hung)], middle, opened, st["glint"], st["way"])
        if st["slap"] > 0:                              # solid folds, black between them
            rgb[side[cloth & fold]] += c[tint] * (1.5 * alive * k["fan"] * min(1.0, 2.5 * st["slap"]))
        else:
            rgb[side[cloth]] += c[tint] * (cloth_light * min(1.0, 2 * opened))
            if storm > 0.3 and not rest:                # in a chorus the fan is cloth, not wire: every other fold solid
                rgb[side[cloth & fold]] += c[tint] * (0.30 * storm * alive * k["fan"])
        lead[side] = np.maximum(lead[side], ribs)
        hot[side] = np.maximum(hot[side], ribs * run)
        struck[side] = np.maximum(struck[side], ribs * (rib == st["rib"]))
        if tint != "magenta":
            other[side] = c[tint]
        bare[side] = False

    face, upside = st["face"], s.drops == 2
    big = spinning and late > 0                         # the late drops belong to the great fans
    if rest:
        show(face, 0.5 * sway, one, "plum", True)
        show(face + 2, -0.5 * sway, two, "plum", True)
    elif big:
        pass
    else:
        show(face, sway, one, "coral" if spinning and upside else "magenta", spinning and upside)
        if spinning:                                    # her partner behind her, so every side of the crowd gets one
            show(face + 2, -sway, one, "magenta" if upside else "coral", upside)
        elif act == 1:                                  # two dancers back to back
            show(face + 2, -sway, two, "coral")
        elif act == 3:                                  # one from the ceiling answers the one on the floor
            show(face + 1, sway, two, "coral", True)
        elif storm > 0.3:                               # a half-shut fan held behind her back
            show(face + 2, -sway, 0.35 * one, "coral")

    # --- the great fans: slapped open on the drop, then thin blades wheeling through the cube
    st["wheel"] += moving * beats * (0.10 + 0.5 * st["snap"]) * (1 if s.drops % 2 else -1)
    if late:
        half = 0.10 + 0.10 * st["snap"] * (not big) + big * (0.18 + 0.48 * min(1.0, 1.6 * st["slap"]))
        w = st["wheel"]
        a = great(st["xyz"], w, 0.75 + 0.2 * hip, 0.3, 2 * w, half)
        shine = alive * k["fan"] * (1.0 if big else 0.75)
        rgb *= (1 - a)[:, None]
        rgb += (a * shine)[:, None] * c["magenta"]
        if late > 1:
            b = great(st["xyz"], -w + 0.8, -0.85 - 0.2 * hip, -0.35, -2 * w, half)
            both = a * b
            rgb += ((b - both) * shine)[:, None] * c["coral"]
            rgb *= (1 - both)[:, None]
            rgb += (both * shine)[:, None] * (c["gold"] * 1.3)

    # --- the intro and quiet verses: a shut fan in each hand, solid posts on opposite corners. They stand for
    # three beats, then are drawn up and out at the top while the next two corners fill from the floor.
    st["beat"] = (st["beat"] + moving * beats / 4) % 4
    quiet = 0.0 if rest or late else max(0.0, 1 - storm / 0.3)
    if quiet > 0:
        at, part = int(st["beat"]) % 4, st["beat"] % 1
        drawn = float(np.clip((part - 0.7) / 0.3, 0, 1))
        for step, on in ((at, True), (at + 1, False)):
            for post in (st["post"][step % 4], st["post"][(step + 2) % 4]):
                tall = st["tall"][post]
                lit = (tall >= drawn) if on else (tall < drawn)
                tip = lit & (np.abs(tall - drawn) < 0.10) & (0 < drawn < 1)
                rgb[post] *= (1 - quiet * lit)[:, None]
                rgb[post] += (lit * (0.75 * alive * quiet * k["fan"]))[:, None] * c["magenta"]
                rgb[post] += (tip * (0.8 * alive * quiet))[:, None] * pearl

    # --- heels: left, right, left, right
    st["heel"] *= np.exp(-beats / 0.45)
    if ear.beat and drive > 0.4:
        st["step"] += 1
        st["heel"][st["step"] % 2] = 1.0
    for heel, lit in zip(st["heels"], st["heel"]):
        rgb[heel] += (c["plum"] * 1.3 + c["coral"] * 0.25) * (lit * alive * (1 - 0.35 * storm))

    # --- bangles: hoops with weight, tossed by the drums, wobbling as they land
    n = 0 if rest or shut else 3 if storm > 0.3 else min(3, s.opened // 24)
    st["thrown"] = 4.0 if f.pad["toss"].pressed else max(0.0, st["thrown"] - beats)
    if st["thrown"] > 0:                                # the pad always throws them, even where she wears none
        n = 3
    toss = s.drop or f.pad["toss"].pressed or (ear.snap and drive > 0.4)
    if toss:
        up = 2.7 if s.drop else 1.5 + 0.6 * storm
        st["v"] = up * np.array([0.62, 0.80, 0.94, 1.08])
        st["rattle"][:] = 1.0
    floor = np.array([-0.90, -0.62, -0.34, -0.06]) + 0.05 * bass.level
    st["v"] -= 1.9 * beats
    st["h"] = st["h"] + st["v"] * beats
    landed = st["h"] < floor
    st["v"] = np.where(landed, np.where(st["v"] < -0.5, -0.35 * st["v"], 0), st["v"])
    st["h"] = np.where(landed, floor, st["h"])
    st["rattle"] *= np.exp(-beats / 2.2)
    st["spin"] = st["spin"] + moving * beats * (0.8 + 2.2 * st["rattle"]) * np.array([1, -1.2, 1.4, -0.9])
    gold = np.zeros(len(rgb), np.float32)
    for i in range(n):
        lean = 0.05 + 0.24 * st["rattle"][i]
        hoop = st["h"][i] + lean * (g.x * np.cos(st["spin"][i]) + g.z * np.sin(st["spin"][i])) + 0.10 * hip * g.x
        np.maximum(gold, np.clip((0.065 - np.abs(g.y - hoop)) / 0.012, 0, 1), out=gold)
    shine = (0.35 + 0.65 * st["rattle"].max()) * alive * k["bangles"] * (1 - 0.4 * calm)
    crossed = gold * np.maximum(lead, 0)                # a bangle on a rib rings white-gold
    gold *= bare
    if rest:                                            # one huge bangle, tumbling slowly in the dark
        w = 0.13 * s.calm
        hoops = gold if n else 0.0
        gold = np.maximum(hoops, skin(slab(turned(st["xyz"], w, 0.7 + 0.25 * np.sin(0.7 * w), 0.4), 0.0), 0.14))
        shine = max(shine, 0.8 * alive * k["bangles"])
    rgb += gold[:, None] * c["gold"] * shine

    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the ribs last, over everything
    hush = s.hero_light ** 2
    power = alive * k["fan"] * hush * (0.55 + 0.45 * storm) * (1.5 if rest else 1.0) * (0.62 + 0.38 * max(st["snap"], voice, storm * 0.5))
    rgb *= (1 - 0.8 * lead * hush)[:, None]
    rgb += (lead * power)[:, None] * other
    rgb += (hot * power * 0.9)[:, None] * pearl
    rgb += (struck * alive * hush * st["struck"])[:, None] * pearl
    rgb += (crossed * power)[:, None] * c["gold"]
    f.light("snap", c["magenta"], 0.2 + 0.8 * st["snap"])
    f.light("toss", c["gold"], 0.2 + 0.8 * float(st["rattle"][0]))
