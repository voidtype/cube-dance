"""A white rabbit's watch factory, where everything runs slightly late.

Hands: a brass hand snaps round one face of the cube on the beat, twelve stops to a lap, and
a red one turns up half a beat behind it. Cogs: whole faces become toothed wheels in brass and
verdigris that mesh and step against each other. Pendulums: a sheet of light hangs from the top
and swings, its own late ghosts following. The rabbit is the lead sound: a white pair of ears
that hops along the frame on every note, with a pink shadow that never quite catches up.

The intro builds the watch part by part, from one hand. A breakdown stops the works and leaves
a moonlit pendulum while twelve hour marks, one on each edge, come on one at a time. On a drop
the mainspring lets go: the hand whips round and round the cube and the cogs lurch into gear.
The first drop is a pair of cogs, the second a gearbox on three axes, the third runs backwards.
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
BOXES = (((0, 1), (1, 1), (2, 1)), ((0, -1), (1, -1), (2, -1)), ((0, 1), (1, -1), (2, -1)))


def setup(cube):
    p = cube.xyz
    turn = [np.arctan2(p[:, (a + 2) % 3], p[:, (a + 1) % 3]).astype(np.float32) for a in range(3)]
    at = Place(cube)
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": at, "turn": turn,
            "face": {(a, e): (p[:, a] * e > 1.12).astype(np.float32) for a in range(3) for e in (1, -1)},
            "mark": np.clip((at.arm - 0.86) / 0.04, 0, 1).astype(np.float32),
            "rabbit": Walkers(cube, 1), "hop": 0.0, "shadow": None, "flash": 0.0,
            "tick": 0, "ago": 9.0, "swing": 0.0, "wound": 99.0, "stop": 0.0}


def snap(u):
    """A watch hand: it jumps, goes a little too far and shivers back. 0 before, 1 after."""
    return 0.0 if u <= 0 else 1 - np.exp(-9 * u) * np.cos(17 * u)


def hand(turn, angle, half=0.12):
    """A pointer from the middle of a face. The frame only catches its tip, and a stubby tail."""
    off = np.abs((turn - angle + np.pi) % TAU - np.pi)
    return np.clip((half - off) / 0.03 + 0.5, 0, 1) + 0.6 * np.clip((0.4 * half - np.abs(off - np.pi)) / 0.03 + 0.5, 0, 1)


def cog(turn, angle):
    return np.clip(6 * (np.cos(TEETH * (turn - angle)) + 0.15), 0, 1)


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    hero, at, xyz = q["hero"], q["at"], f.cube.xyz
    s = q["score"].follow(f, hero)
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        q["shadow"], q["wound"], q["hop"], q["flash"] = None, 99.0, 0.0, 0.0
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
        q["wound"] = 0.0
    q["wound"] += beats
    q["swing"] += beats
    q["swing"] += ((f.audio.beat - q["swing"] + 0.5) % 1 - 0.5) * min(1, 2 * beats)
    late = k["lateness"]
    tick = q["tick"] - way + way * snap(q["ago"])
    slow = q["tick"] - way + way * snap(q["ago"] - late)
    hit = float(np.exp(-2.6 * q["ago"]))
    q["stop"] += (float(s.drive < 0.4 or f.pad["stop"].held) - q["stop"]) * (1 - np.exp(-f.dt / (0.5 * s.span)))
    stop, going = q["stop"], 1 - q["stop"]
    act = s.opened // 32
    scene = max(0, int(s.scene))

    def add(shape, name, amount):
        if amount > 0.004:
            rgb[:] += shape[:, None] * (c[name] * amount)

    # --- cogs ---
    works = k["works"] * alive * going
    big = s.storm > 0.6
    if big or act >= 2 or s.drops:
        boxes = big and s.drops >= 2 and scene % 2 == 0
        faces = BOXES[(scene // 2 + s.drops) % 3] if boxes else PAIRS[(scene + s.drops - 1) % 4]
        if not big:
            faces = faces[:1]
        lurch = 1.2 * np.exp(-q["wound"] / 1.2)
        for i, face in enumerate(faces):
            turns = (tick if i != 1 else slow) * TAU / TEETH / 2 * (1 if i % 2 == 0 else -1)
            teeth = cog(q["turn"][face[0]], turns + lurch * way) * q["face"][face]
            # In the gearbox the drive passes from cog to cog, a beat each
            lead = 1.0 if not boxes or q["tick"] % 3 == i else 0.35
            add(teeth, ("brass", "verdigris", "late")[i], works * lead * ((0.5 + 0.6 * hit) if big else (0.13 + 0.42 * hit)))

    # --- hands: on the beat in brass, behind it in red ---
    dial = (2, 1) if not s.drops else ((scene + 1) % 3, 1 if scene % 2 else -1)
    if not big or scene % 2 == 1:
        turn, on = q["turn"][dial[0]], q["face"][dial]
        add(hand(turn, slow * TAU / 12, 0.13) * on, "late", works * (0.35 + 0.65 * np.exp(-2.5 * abs(q["ago"] - late))))
        add(hand(turn, tick * TAU / 12, 0.15) * on, "brass", works * (0.5 + 0.5 * hit))

    # --- pendulums ---
    if stop > 0.02 or act == 1 and not s.drops or act >= 3 and not big or big and scene % 4 >= 2:
        moon = stop > 0.5
        glow = alive * (0.55 * stop + 0.7 * going * k["works"])
        for i in range(4 if moon else 2):
            lag = i * (0.24 if moon else late)
            a = (0.62 if moon else 0.5) * np.cos(np.pi * (q["swing"] - lag) / (2 if moon else 1))
            p = turned(xyz, roll=a + np.pi / 2, at=(0, 1.3, 0)) if not big else \
                turned(xyz[:, [2, 1, 0]], roll=a + np.pi / 2, at=(0, 1.3, 0))
            name = ("rabbit" if i == 0 else "moon") if moon else ("verdigris" if i == 0 else "late")
            add(inside(slab(p, 0.15 - 0.02 * i)), name, glow * (1.0, 0.6, 0.35, 0.18)[i])
    if stop > 0.02:  # the hours, one more every bar
        hours = np.clip(s.calm / 4 - at.edge, 0, 1)
        add(q["mark"] * hours, "brass", 0.35 * stop * alive * (0.7 + 0.3 * np.cos(np.pi * q["swing"])))

    # --- the mainspring lets go: a hand through the whole cube, spinning down over two bars ---
    if q["wound"] < 8:
        w = q["wound"]
        a = way * TAU * 5 * (1 - np.exp(-w / 2.4))
        fade = min(1.0, (8 - w) / 3)
        rgb *= 1 - 0.75 * fade
        add(hand(q["turn"][1], a, 0.3), "rabbit", 0.95 * fade)
        for i in (1, 2, 3):
            add(hand(q["turn"][1], a - way * 0.42 * i, 0.2), "late" if i > 1 else "brass", fade * (1, 0.8, 0.6, 0.35)[i])
    rgb *= s.light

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
