"""A paparazzi scrum round one gold star. Every talkbox note is a flashbulb: a cold white burst jammed
into the corner nearest the star, held as long as the note, and then burnt on your eye. The burn is the
second idea: a purple disc with a lime rim that slides off the corner in jerks, as your eyes flick on each
snare, and turns to its negative (lime, purple rim) as it fades.

Intro: black, bulbs and burns only. Verses: the star struts one step a kick, behind a twisted crimson
velvet rope with a way in, then inside viewfinder brackets that hunt for focus, then under a strip of film.
First chorus: the camera itself. Six hard aperture blades click round the front and back of the cube, and
bite shut on each kick. Next chorus: the scrum. The blades go, the rope is torn loose, and cameras in the
corners swing hard beams onto the star, a new pair each beat, four at once as it breaks out. After that the two trade places.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Shutterbugg", "artist": "Big Boi Feat. Cutty", "bpm": 98.3, "seconds": 215}
SWATCHES = {"bulb": "#e6f0ff", "purple": "#7a00ff", "lime": "#8cff00", "velvet": "#d00018", "gold": "#ff9a10"}
KNOBS = {"flash": Knob(1.0, 0.2, 1.3), "burn": Knob(1.0, 0.0, 1.5)}
PADS = {"snap": Pad("fire", "bulb"), "scrum": Pad("hold", "lime")}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    # The rope hangs along three sides of the floor, leaving a way in
    low = cube.xyz01[:, 1] < 0.12
    side = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.where(np.abs(x) > np.abs(z), z, x)
    ring = (side + np.where(side == 0, 1, np.where(side == 1, -1, np.where(side == 2, -1, 1))) * along / 2.7 + 0.5)
    return {"hero": Hero("lead", 330, 900), "score": Score(), "at": Place(cube), "p": p,
            "star": Walkers(cube, 1), "corners": np.asarray(cube.corner_xyz, np.float32),
            "rope": low & (side != 3), "ring": ring, "low": low,
            "turnz": np.arctan2(y, x) / (2 * np.pi), "turnx": np.arctan2(y, z) / (2 * np.pi),
            "walk": 0.0, "bulb": None, "last": 0, "ghosts": [], "count": 0, "axis": 0,
            "blade": 0.0, "bite": 0.0, "pair": 0, "swing": 0.0, "whip": 9.0, "focus": 1.0, "film": 0.0, "shows": 0, "in": False}


def paint(out, where, tint, level=1.0):
    """Add a flat colour to only the lights in the shape."""
    i = np.flatnonzero(where)
    out[i] += tint * np.float32(level)


def burst(s, corner, reach):
    """A bulb: a solid corner with three rays, broken up towards their tips."""
    d = s["at"].gaps[:, corner] * 2.6
    core = d < reach * 0.55
    teeth = (d < reach) & (d % 0.16 < 0.09)
    return np.flatnonzero(core | teeth)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    g = st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["ghosts"].clear()
        st["bulb"], st["whip"], st["shows"], st["in"] = None, 9.0, 0, False
    alive = min(1.0, 4 * f.energy)

    # --- the star struts: a step each kick, still between ---
    if ear.beat:
        st["walk"] += 0.5
        st["pair"] += 1
        st["blade"] += 1
        st["bite"], st["focus"] = 1.0, 1.0
    step = st["walk"] * (1 - np.exp(-beats / 0.16))
    st["walk"] -= step
    st["star"].move(step)
    star = st["star"].at[0].astype(np.float32)
    st["bite"] *= np.exp(-beats / 0.4)
    st["focus"] *= np.exp(-beats / 0.35)
    st["swing"] += (st["blade"] - st["swing"]) * (1 - np.exp(-beats / 0.10))
    st["film"] += beats
    st["whip"] += beats

    chorus = s.storm > 0.5 and s.drops > 0
    if s.drop or chorus and not st["in"]:
        st["shows"] += not (st["in"] and s.since > 0)
        st["whip"] = 0.0
    st["in"] = chorus or st["in"] and s.storm > 0.42
    scrum = f.pad["scrum"].held or chorus and st["shows"] % 2 == 0
    lens = chorus and not scrum
    started = min(1.0, s.opened / 16) if s.opened < 16 else 1.0
    world = np.zeros_like(rgb)
    duck = 1 - 0.45 * h.shine

    rush = float(np.exp(-max(0.0, st["whip"] - 1) / 1.5)) if st["whip"] < 4 else 0.0  # the first beats of a chorus
    if lens:
        # six blades, front and back turning against each other, biting shut on the kick
        face = g.z if s.scene % 2 == 0 else g.x
        turn = st["turnz"] if s.scene % 2 == 0 else st["turnx"]
        way = np.where(face > 0, 1, -1)
        ends = np.abs(face) > 0.88
        saw = (turn * 6 + way * st["swing"] / 3) % 1.0
        duty = 0.36 + 0.32 * st["bite"]
        blade = ends & (saw < duty)
        lip = ends & (saw >= duty) & (saw < duty + 0.09 + 0.16 * rush)
        paint(world, blade, c["purple"], 0.45 + 0.55 * st["bite"])
        paint(world, lip, c["lime"])
    elif scrum:
        # it opens with a rush, four fat beams. Then two cameras a beat, on opposite sides, each a hard beam that reaches the star
        a = (st["pair"] * 3) % 8
        fade = max(0.55 + 0.45 * st["bite"], rush)
        eyes = (a, a ^ 7, a ^ 1, a ^ 6) if rush else (a, a ^ 7)
        for k, corner in enumerate(eyes):
            k %= 2
            eye = st["corners"][corner]
            aim = star - eye
            far = float(np.linalg.norm(aim))
            if far < 0.3:
                continue
            v = st["p"] - eye
            t = v @ (aim / far)
            off = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - t * t, 0))
            wide = 0.18 + 0.08 * rush + 0.28 * t
            beam = (t > -0.1) & (off < wide)
            edge = beam & (off > wide - 0.09)
            paint(world, beam & (off <= wide - 0.09), c["lime"] if k else c["purple"], fade * 0.9)
            paint(world, edge, c["purple"] if k else c["lime"], fade)
    elif started > 0.4:
        look = s.scene % 3
        if look == 0:
            twist = (st["ring"] * 9 + g.y * 2 - st["film"] * 0.25) % 1.0
            paint(world, st["rope"] & (twist < 0.68), c["velvet"], 0.6 + 0.4 * st["bite"])
            posts = g.post & (g.y < -0.35 + 0.12 * st["bite"]) & (g.y > -0.52)
            paint(world, posts, c["gold"], 0.8)
        elif look == 1:
            # viewfinder brackets on two facing sides, hunting, locking on the beat
            pull = 0.16 * st["focus"]
            mark = (g.arm > 0.30 + pull) & (g.arm < 0.58 + pull)
            paint(world, mark & (np.abs(g.x if s.scene % 2 else g.z) > 0.88), c["lime"], 0.4 + 0.6 * st["bite"])
            paint(world, (np.abs(g.y) > 0.9) & (g.arm > 0.94), c["velvet"])
        else:
            # film winding on over the top, one frame a beat
            wind = st["swing"] / 2
            cell = (g.around * 12 + wind) % 1.0
            top = g.y > 0.88
            paint(world, top & (cell < 0.5), c["purple"], 0.6)
            back = (g.around * 12 - wind) % 1.0  # and back again along the floor
            paint(world, st["low"] & (back < 0.5), c["purple"], 0.45)
            paint(world, top & (cell > 0.70) & (cell < 0.80), c["lime"])
    # the rope torn loose at a drop: it flies up the cube in pieces
    if st["whip"] < 3:
        lift = -1 + 0.9 * st["whip"] + 0.35 * np.sin(g.around * 4 * np.pi + 3 * st["whip"])
        paint(world, np.abs(g.y - lift) < 0.13, c["velvet"], 1 - st["whip"] / 3)

    if started > 0.2:
        d = np.sqrt(np.einsum("ij,ij->i", st["p"] - star, st["p"] - star))
        size = 0.20 + 0.10 * st["bite"]
        world[d < size + 0.12] = 0  # room round the star
        paint(world, d < size, c["gold"])
    rgb += world * (duck * alive * s.light)

    # --- the hero: a bulb goes off, and burns in ---
    if ear.snap:
        st["axis"] = (st["axis"] + 1) % 3
        for ghost in st["ghosts"]:
            ghost[2] += 0.28
    if h.note or f.pad["snap"].pressed:
        order = np.argsort(np.square(st["corners"] - star).sum(axis=1))
        st["count"] += 1
        pick = int(order[st["count"] % (5 if chorus else 3)])
        if pick == st["last"]:
            pick = int(order[(st["count"] + 1) % 3])
        if st["bulb"]:
            st["ghosts"].append([st["last"], 0.0, 0.0, st["axis"]])
        st["last"], st["bulb"] = pick, [0.0, 1.0]
        del st["ghosts"][:-6]
    for ghost in st["ghosts"]:
        ghost[1] += beats
        where = st["corners"][ghost[0]].copy()
        gone = min(1.0, ghost[2] + 0.05 * ghost[1])
        where[ghost[3]] *= 1 - gone
        v = st["p"] - where
        d = np.sqrt(np.einsum("ij,ij->i", v, v))
        r = 0.52 - 0.04 * ghost[1]
        glow = max(0.0, 1 - ghost[1] / 5) * f.knob["burn"] * s.hero_light
        one, two = ("purple", "lime") if ghost[1] < 2 else ("lime", "purple")
        core, rim = d < r - 0.12, (d >= r - 0.12) & (d < r)
        for shape, tint in ((core, c[one] * 0.6), (rim, c[two] * 0.9)):
            i = np.flatnonzero(shape)
            rgb[i] = np.maximum(rgb[i], tint * np.float32(glow))
    st["ghosts"] = [v for v in st["ghosts"] if v[1] < 5]
    if st["bulb"]:
        b = st["bulb"]
        b[0] += beats
        b[1] = max(b[1] * np.exp(-beats / 0.35), 0.75 * h.level if h.on else 0.0)
        if b[1] < 0.08:
            st["ghosts"].append([st["last"], 0.0, 0.0, st["axis"]])
            st["bulb"] = None
        else:
            shape = burst(st, st["last"], 0.45 + 0.75 * b[1])
            lit = min(1.0, 0.35 + b[1]) * f.knob["flash"] * s.hero_light
            rgb[shape] = c["bulb"] * np.float32(lit)
    np.clip(rgb, 0, 1, out=rgb)
