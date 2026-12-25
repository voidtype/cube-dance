"""A white rabbit's watch factory, where everything runs slightly late.

Hands: a brass hand snaps round one face of the cube on the beat, twelve stops to a lap, and
a red one turns up half a beat behind it. Cogs: whole faces become toothed wheels in brass and
verdigris that mesh and step against each other. Pendulums: a sheet of light hangs from the top
and swings, its own late ghosts following. The rabbit is the lead sound: a white pair of ears
that hops along the frame on every note, with a pink shadow that never quite catches up.

The intro builds the watch part by part, from one hand. A breakdown stops the works: one blue
pendulum in the dark and an hour mark on each edge, lit in turn. If it lasts, a second pendulum
swings across the first. In the choruses a red sheet carries each beat from one cog to the other,
or two great toothed wheels cross in the middle and burn red where they cut through each other.

Every drop lets go of something else. First the mainspring: a white hand whips round the cube.
Second the gears: a brass and a green hand tear past each other on two axes, white where they
meet. Third the lid: the watch glass tumbles through the whole frame, running backwards, and
the latecomers come running along the edges. At the end the watch is taken apart again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, ball, inside, slab, turned

API = 1
SONG = {"title": "Woo2tech - Don't Be Late (Original Mix)", "artist": "", "bpm": 120, "seconds": 407}
SWATCHES = {"brass": "#ff8000", "verdigris": "#00b890", "late": "#ff1230", "rabbit": "#f4f6ff",
            "ear": "#ff4fa0", "moon": "#3c5cff"}
KNOBS = {"rabbit": Knob(1.0, 0, 1.5), "works": Knob(1.0, 0.2, 1.4), "lateness": Knob(0.5, 0.1, 0.9)}
PADS = {"unwind": Pad("fire", "late"), "stop": Pad("hold", "moon")}
TEETH = 12
# Which faces are cogs in each scene, as (axis, side). A pair turns opposite ways, so it meshes.
PAIRS = (((1, 1), (1, -1)), ((0, 1), (0, -1)), ((2, 1), (1, -1)), ((2, 1), (2, -1)))
# What each chorus is made of, eight bars at a time
PLAY = (("pair", "pair", "wheels", "pair", "wheels"), ("boxes", "wheels", "pair"), ("boxes", "wheels", "boxes", "wheels"))
BOXES = (((0, 1), (1, 1), (2, 1)), ((0, -1), (1, -1), (2, -1)), ((0, 1), (1, -1), (2, -1)))


def setup(cube):
    p = cube.xyz
    turn = [np.arctan2(p[:, (a + 2) % 3], p[:, (a + 1) % 3]).astype(np.float32) for a in range(3)]
    at = Place(cube)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "turn": turn,
            "face": {(a, e): (p[:, a] * e > 1.12).astype(np.float32) for a in range(3) for e in (1, -1)},
            "mark": np.clip((at.arm - 0.86) / 0.04, 0, 1).astype(np.float32),
            "rabbit": Walkers(cube, 1), "crowd": Walkers(cube, 7), "went": np.zeros(7), "spring": 0,
            "flip": 99.0, "scene": 0, "hop": 0.0, "shadow": None, "flash": 0.0,
            "tick": 0, "ago": 9.0, "swing": 0.0, "wound": 99.0, "stop": 0.0, "held": 0.0}


def snap(u):
    """A watch hand: it jumps, goes a little too far and shivers back. 0 before, 1 after."""
    return 0.0 if u <= 0 else 1 - np.exp(-9 * u) * np.cos(17 * u)


def hand(turn, angle, half=0.12):
    """A pointer from the middle of a face. The frame only catches its tip, and a stubby tail."""
    off = np.abs((turn - angle + np.pi) % TAU - np.pi)
    return np.clip((half - off) / 0.03 + 0.5, 0, 1) + 0.6 * np.clip((0.4 * half - np.abs(off - np.pi)) / 0.03 + 0.5, 0, 1)


def cog(turn, angle):
    return np.clip(6 * (np.cos(TEETH * (turn - angle)) + 0.15), 0, 1)


def wheel(p, angle, half):
    """A thick toothed disc through the middle of the cube. The frame cuts a notched band out of it."""
    teeth = np.clip(6 * (np.cos(10 * (np.arctan2(p[:, 2], p[:, 0]) - angle)) + 0.45), 0, 1)
    return np.maximum(inside(slab(p, half)) * teeth, inside(slab(p, 0.55 * half)))  # an unbroken rim under the teeth


def lid(xyz, add, angle, way, amount):
    """The watch glass: a thick sheet tumbling over, a brass and a red one late behind it.
    At angle 0 it stands on edge, corner to corner, and two whole posts are solid with it."""
    free = 1.0
    for i, name in enumerate(("rabbit", "brass", "late")):
        sheet = inside(slab(turned(xyz, yaw=np.pi / 4, roll=np.pi / 2 + angle - way * 0.42 * i), 0.36 - 0.03 * i))
        add(sheet * free, name, amount)
        free = free * (1 - sheet)


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    hero, at, xyz = q["hero"], q["at"], f.cube.xyz
    s = q["score"].follow(f, hero)
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        q["shadow"], q["wound"], q["hop"], q["flash"], q["flip"] = None, 99.0, 0.0, 0.0, 99.0
    if f.freeze:
        beats = 0.0
    way = -1 if f.reverse else 1
    if s.drops and s.drops % 3 == 0:
        way = -way  # so late that the time runs backwards

    # --- the movement: one tick a beat, and only while there's a beat ---
    q["ago"] += beats
    if s.ear.beat and s.drive > 0.35 and not f.pad["stop"].held:
        q["tick"] += way
        q["ago"] = 0.0
    if s.drop or f.pad["unwind"].pressed:
        q["wound"], q["flip"] = 0.0, 99.0
        q["spring"] = (s.drops - 1) % 3 if s.drop else (q["spring"] + 1) % 3
    q["wound"] += beats
    q["flip"] += beats
    q["swing"] += beats
    q["swing"] += ((f.audio.beat - q["swing"] + 0.5) % 1 - 0.5) * min(1, 2 * beats)
    late = k["lateness"]
    tick = q["tick"] - way + way * snap(q["ago"])
    slow = q["tick"] - way + way * snap(q["ago"] - late)
    hit = float(np.exp(-2.6 * q["ago"]))
    q["stop"] += (float(s.drive < 0.4 or f.pad["stop"].held) - q["stop"]) * (1 - np.exp(-f.dt / (0.5 * s.span)))
    q["held"] += (float(f.pad["stop"].held) - q["held"]) * (1 - np.exp(-f.dt / (0.12 * s.span)))
    held = q["held"]  # the pad stops everything at once, a drop too
    stop = max(q["stop"], held)
    going = 1 - stop
    act = s.opened // 32
    scene = max(0, int(s.scene))
    big = s.storm > 0.6
    if scene != q["scene"]:
        if big and s.drops >= 2 and s.since > 20:
            q["flip"] = 0.0  # later choruses throw the lid over once more at each change
        q["scene"] = scene

    def add(shape, name, amount):
        if amount > 0.004:
            rgb[:] += shape[:, None] * (c[name] * amount)

    # --- cogs ---
    works = k["works"] * alive * going
    chorus = PLAY[(s.drops - 1) % 3] if s.drops else PLAY[0]
    play = chorus[scene % len(chorus)] if big else "one"
    if works > 0.004 and (big or act >= 2 and not s.drops) and play != "wheels":
        faces = BOXES[(scene // 2 + s.drops) % 3] if play == "boxes" else PAIRS[(scene + s.drops - 1) % 4]
        if not big:
            faces = faces[:1]
        lurch = 1.2 * np.exp(-q["wound"] / 1.2)
        for i, face in enumerate(faces):
            turns = (tick if i != 1 else slow) * TAU / TEETH / 2 * (1 if i % 2 == 0 else -1)
            teeth = cog(q["turn"][face[0]], turns + lurch * way) * q["face"][face]
            # In the gearbox the drive passes from cog to cog, a beat each
            lead = 1.0 if play != "boxes" or q["tick"] % 3 == i else 0.5
            add(teeth, ("brass", "verdigris", "late")[i], works * lead * ((0.55 + 0.7 * hit) if big else (0.10 + 0.38 * hit)))
        if play == "pair":  # a red sheet carries the beat across from one cog to the other
            u = float(np.clip(q["ago"] / 0.9, 0, 1))
            to = (1 if q["tick"] % 2 else -1) * (2 * u * u * (3 - 2 * u) - 1)
            add(inside(np.abs(xyz[:, faces[0][0]] - 1.2 * to) - 0.17), "late", works * (0.55 + 0.45 * hit))
    elif works > 0.004 and play == "wheels":
        fat = 0.28 if s.drops < 3 else 0.36
        one = wheel(turned(xyz, yaw=tick * TAU / 16, roll=0.62), tick * TAU / 20, fat)
        two = wheel(turned(xyz, yaw=-slow * TAU / 16 + 1.0, roll=-1.05), -slow * TAU / 20, fat)
        both = one * two
        add(one - both, "brass", works * (0.6 + 0.6 * hit))
        add(two - both, "verdigris", works * (0.6 + 0.55 * np.exp(-2.6 * abs(q["ago"] - late))))
        add(both, "late", 1.2 * works)

    # --- hands: on the beat in brass, behind it in red ---
    dial = (2, 1) if not s.drops else ((scene + 1) % 3, 1 if scene % 2 else -1)
    if not big or play == "pair" and scene % 2 == 1:
        turn, on = q["turn"][dial[0]], q["face"][dial]
        add(hand(turn, slow * TAU / 12, 0.13) * on, "late", works * (0.35 + 0.65 * np.exp(-2.5 * abs(q["ago"] - late))))
        add(hand(turn, tick * TAU / 12, 0.15) * on, "brass", works * (0.5 + 0.5 * hit))

    # --- pendulums ---
    if stop > 0.02:  # one, blue, in the dark. White is for the rabbit alone.
        long = max(float(np.clip((s.calm - 40) / 8, 0, 1)), held)  # the pad brings it in a breakdown too
        glow = max(alive, held) * stop
        sheets = []
        for i in range(3):
            a = 0.62 * np.cos(np.pi * (q["swing"] - i * 0.3) / 2)
            sheets.append(inside(slab(turned(xyz, roll=a + np.pi / 2, at=(0, 1.3, 0)), 0.18 - 0.04 * i)))
            add(sheets[i], "moon", glow * (1.0, 0.28, 0.12)[i])
        if long > 0:  # the other one swings across it, a beat late
            a = 0.62 * np.cos(np.pi * (q["swing"] - 1) / 2)
            cross = inside(slab(turned(xyz[:, [2, 1, 0]], roll=a + np.pi / 2, at=(0, 1.3, 0)), 0.11))
            add(cross, "ear", 0.4 * glow * long)
            add(cross * sheets[0], "late", glow * long)
        # The hours, one more every bar. The hand is gone, but its beat still goes round them.
        lit = 12.0 if held > 0.5 else max(1.0, min(12.0, s.calm / 4))
        hours = np.clip(lit - at.edge, 0, 1) * (0.07 + 0.75 * (at.edge == int(q["swing"]) % int(lit)) * np.exp(-1.5 * (q["swing"] % 1)))
        add(q["mark"] * hours, "brass", glow)
    if works > 0.004 and not big and (act == 1 and not s.drops or act >= 3):
        for i in range(2):
            a = 0.5 * np.cos(np.pi * (q["swing"] - i * late))
            add(inside(slab(turned(xyz, roll=a + np.pi / 2, at=(0, 1.3, 0)), 0.15 - 0.02 * i)),
                ("verdigris", "late")[i], 0.55 * works * (1.0, 0.6)[i])

    # --- the latecomers: red dots that make a run for it, each a little behind the last ---
    if s.drops % 3 == 0 and s.drops or s.drops % 3 == 2 and scene % 2 == 1:
        count = 7 if s.drops % 3 == 0 else 3
        ran = np.array([snap(q["ago"] - 0.09 * i) for i in range(7)])
        q["crowd"].move(np.maximum(0, np.minimum(ran - q["went"], 1.0)) / 3)
        q["went"] = np.where(ran < 0.02, 0.0, np.maximum(q["went"], ran))
        if big and works > 0.004:
            dots = np.minimum(1, 3 * q["crowd"].light(0.26)[:, :count]).max(axis=1)
            rgb *= 1 - 0.9 * dots[:, None]
            add(dots, "ear", works)

    # --- a drop lets go of one of three things. It hits, holds for a moment, then runs ---
    if q["wound"] < 8:
        w = q["wound"]
        run = 1 - np.exp(-max(0.0, w - 0.4) / 2.2)
        fade = min(1.0, (8 - w) / 3) * (1 - held)
        rgb *= 1 - 0.97 * fade
        if q["spring"] == 0:  # the mainspring
            a = np.pi / 4 + way * TAU * 3 * run
            for i in (3, 2, 1):
                add(hand(q["turn"][1], a - way * 0.55 * i, 0.27), "brass" if i == 1 else "late", fade * (1, 1, 0.8, 0.5)[i])
            white = hand(q["turn"][1], a, 0.4)
            rgb *= 1 - np.minimum(white * fade, 1)[:, None]
            add(white, "rabbit", fade)
        elif q["spring"] == 1:  # the gears
            a = np.pi / 4 + way * TAU * 2 * run
            one = np.minimum(1, 2 * hand(q["turn"][2], a, 0.5))
            two = np.minimum(1, 2 * hand(q["turn"][0], np.pi / 4 - 1.5 * (a - np.pi / 4), 0.5))
            both = one * two
            add(one - both, "brass", 1.1 * fade)
            add(two - both, "verdigris", 1.1 * fade)
            add(hand(q["turn"][2], a - way * 0.9, 0.32) * (1 - one) * (1 - two), "late", fade)
            add(both, "rabbit", fade)
        else:  # the lid
            run = 1 - np.exp(-max(0.0, w - 1) / 2.2)  # it stands a whole beat before it falls
            lid(xyz, add, way * TAU * 1.5 * run, way, fade)
    elif q["flip"] < 2:
        w = q["flip"]
        fade = min(1.0, 2 - w) * (1 - held)
        rgb *= 1 - 0.8 * fade
        lid(xyz, add, way * np.pi * (1 - np.exp(-3 * w)), way, fade)
    rgb *= max(s.light, held)

    # --- the rabbit, and the shadow that's always behind ---
    r = q["rabbit"]
    if hero.note:
        q["hop"] += 0.5
        q["flash"] = 1.0
    q["flash"] *= np.exp(-beats / 0.5)
    go = min(q["hop"], (6 * q["hop"] + 0.6) * beats)
    if go > 0:
        q["hop"] = min(q["hop"] - go, 1.5)
        r.move(go)
    here = r.at[0]
    if q["shadow"] is None:
        q["shadow"] = here.copy()
    q["shadow"] += (here - q["shadow"]) * (1 - np.exp(-beats / (0.7 * late + 0.1)))
    show = float(np.clip(1.3 * hero.shine, 0, 1)) * k["rabbit"] * s.hero_light * alive
    if show > 0.01:
        gap = np.linalg.norm(xyz - here, axis=1)
        ears = inside(np.abs(gap - 0.30) - 0.19)  # two bars with a gap between, three on a corner
        rgb *= 1 - (0.35 * show * q["flash"])
        add(inside(ball(xyz - q["shadow"].astype(np.float32), 0.42)), "ear", 0.8 * show)
        cover = (ears * show)[:, None]
        rgb *= 1 - np.minimum(cover, 1)
        add(ears, "rabbit", show * (0.55 + 0.45 * q["flash"]))
