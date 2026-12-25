"""An old windmill at night, and the tune inside it that winds up the weather.

The tune is the crank. Every note ratchets the sails on by one notch and lights the next sail
lantern gold. Higher notes make that sail deeper, reaching back along the cube. Between notes the
mill is only thin moonlit spars, and the millstone turns on the floor against it, a notch a beat.
Rain runs down the posts on a slant and rings out where it lands. It thickens as the storm winds up.

Alone, the tune has one sail to turn. The beat brings a second, then a third, and the storm all four. In a breakdown the
rain falls upwards and the well fills. The drop is the strike: one jagged bolt from roof to floor in a
black cube, a ring of thunder leaving the place it hit, and then the sails tear loose. The first storm is
lit sails. In the second the sky itself is lit and the sails are shadows chopping through it. Every eight
bars the mill turns its face to a new wind. Lightning is kept for those peaks.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Song of Storms", "artist": "VGR", "bpm": 128, "seconds": 320}
SWATCHES = {"lantern": "#ffb02e", "timber": "#c8431a", "moon": "#9fc4d8", "rain": "#1f6fd0",
            "well": "#00a884", "sky": "#4a22b8", "bolt": "#e6dcff"}
KNOBS = {"rain": Knob(1.0, 0, 1.6), "wind": Knob(1.0, 0.2, 2.0)}
PADS = {"strike": Pad("fire", "bolt"), "flood": Pad("hold", "well")}
NOTCH = np.pi / 12  # six notes bring the next sail to where this one was


def setup(cube):
    at = Place(cube)
    for name in ("x", "y", "z", "up", "around", "lane"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {"hero": Hero("lead", 280, 1000), "score": Score(), "at": at,
            "upright": at.post | at.corner,
            "ground": at.up < 0.07,
            "pace": 0.75 + 0.5 * cube.rng.random(len(cube.runs))[at.run],
            "goal": 0.35, "turn": 0.35, "rush": 0.0, "yaw": 0.0, "face": 0, "scene": 0,
            "glow": np.zeros(4), "deep": np.zeros(4), "next": 0, "stone": 0.0, "stone_to": 0.0, "fall": 0.0,
            "water": 0.0, "wind": 0.0, "splashes": [], "bolts": [], "ripple": 0.0}


def strike(cube, s, size=1.0):
    """A bolt down from the roof, along two rails and a post, with one fork."""
    top = [i for i in range(8) if cube.corner_xyz[i][1] > 0]
    at = int(top[cube.rng.integers(4)])
    first, second = (4, 1) if cube.rng.random() < 0.5 else (1, 4)
    path = [(at, at ^ first, 0), (at ^ first, at ^ first ^ 2, 1), (at ^ first ^ 2, at ^ first ^ 2 ^ second, 2)]
    if size > 0.9:
        path.append((at ^ first ^ 2, at ^ 2, 2))
    hit = cube.corner_xyz[at ^ first ^ 2]
    far = np.linalg.norm(cube.xyz - hit, axis=1) / 2.6
    s["bolts"] = s["bolts"][-1:] + [[0.0, [(*cube.route(a, b), n) for a, b, n in path], far, size]]


def mill(g, yaw, turn, count, side=1):
    """The sails on the face the mill looks out of: cloth, spar, and which sail each light is in."""
    depth = side * (g.x * np.sin(yaw) + g.z * np.cos(yaw))
    u, v = g.x * np.cos(yaw) - g.z * np.sin(yaw), g.y
    ang = (np.arctan2(v, u) - side * turn) % (2 * np.pi)
    which = (ang / (np.pi / 2)).astype(int) % 4
    off = (ang % (np.pi / 2)) * np.hypot(u, v)  # how far behind its spar
    there = (which % 2 == 0) if count == 2 else (which < count)
    return depth, which, off, there


def add(rgb, tone, much):
    """Most of the cube is dark, so only touch the lights that are on."""
    on = np.flatnonzero(much > 0.003)
    rgb[on] += tone * much[on, None]


def render(f, rgb):
    s, c, g, dt = f.state, f.colour, f.state["at"], f.dt
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, beats = q.ear, dt / q.span
    if f.discontinuity:
        s["splashes"], s["bolts"], s["scene"], s["water"] = [], [], 0, 0.0
        s["glow"][:] = 0
    alive = min(1.0, 4 * f.energy)
    storm, calm = q.storm, 1 - min(1.0, q.drive * 1.6)
    way = 0 if f.freeze else -1 if f.reverse else 1

    def ease(name, to, up, down=None):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / (up if to > s[name] else down or up)))

    # The tune winds the weather up. It takes a while to blow out again.
    ease("wind", max(storm, 0.45 * h.held + 0.3 * q.drive, ear.lift * 0.8), 6, 14)
    wind = s["wind"] * f.knob["wind"]
    shadows = storm if q.drops >= 2 and q.drops % 2 == 0 else 0.0  # storms take turns
    if q.drop or f.pad["strike"].pressed:
        strike(f.cube, s)
        s["scene"] = q.scene
        s["rush"] = 1.0
    elif q.scene != s["scene"]:
        s["scene"] = q.scene
        s["face"] += 1
        if storm > 0.6:
            strike(f.cube, s, 0.7)

    # --- the tune turns the sails --------------------------------------------
    if h.note:
        s["goal"] -= NOTCH * way
        s["next"] = (s["next"] + 1) % 4
        s["glow"][s["next"]], s["deep"][s["next"]] = 1.0, h.pitch
    elif h.on:
        s["glow"][s["next"]] = max(s["glow"][s["next"]], 0.85)
    s["glow"] *= np.exp(-beats / 0.55)
    s["rush"] *= np.exp(-beats / 5)
    s["goal"] -= way * beats * wind * (0.03 + 0.17 * storm + 0.55 * s["rush"])
    s["turn"] += (s["goal"] - s["turn"]) * (1 - np.exp(-beats / 0.10))
    s["yaw"] += (s["face"] * np.pi / 2 - s["yaw"]) * (1 - np.exp(-beats / 0.8))

    # --- rain, down the posts. In a breakdown it goes back up -----------------
    s["fall"] += way * beats * (0.55 + 0.6 * wind if calm < 0.6 else -0.22)
    slant = g.up + 0.22 * wind * (g.x * np.cos(s["yaw"]) - g.z * np.sin(s["yaw"]))
    trail = (slant * 1.1 + s["fall"] * s["pace"] + g.lane * 7) % 1.0
    many = np.clip(0.25 + 0.5 * wind + 0.2 * ear.air, 0, 0.8)
    drops = np.clip(1 - trail / (0.16 + 0.20 * wind), 0, 1) * (g.lane * 13 % 1 < many) * s["upright"]
    add(rgb, c["rain"], drops * f.knob["rain"] * alive * (0.75 + 0.25 * ear.air))
    if ear.snap or ear.beat and q.drive > 0.4 and ear.beats % 2 == 0:
        foot = f.cube.corner_xyz[[0, 5, 1, 4][int(f.cube.rng.integers(4))]]
        s["splashes"] = s["splashes"][-3:] + [[0.0, np.hypot(f.cube.xyz[:, 0] - foot[0], f.cube.xyz[:, 2] - foot[2])]]
    for one in s["splashes"]:
        one[0] += beats
        ring = np.clip(1.5 - np.abs(one[1] - 1.5 * one[0]) / 0.06, 0, 1) * s["ground"]
        add(rgb, c["moon"], ring * np.exp(-one[0] / 0.7) * 0.8 * alive)
    s["splashes"] = [one for one in s["splashes"] if one[0] < 2]

    # --- the millstone: two worn slabs on the floor, one heave a beat --------
    if ear.beat:
        s["stone_to"] += way / 16
    s["stone"] += (s["stone_to"] - s["stone"]) * (1 - np.exp(-beats / 0.12))
    slab = np.abs((g.around - s["stone"]) * 2 % 1.0 - 0.5) < 0.13
    add(rgb, c["timber"], slab * s["ground"] * q.drive * (0.35 + 0.9 * ear.thump) * alive)

    # --- the well fills in a breakdown and drains when the wind is back ------
    flood = f.pad["flood"].held or calm > 0.6 and q.calm > 6
    ease("water", 0.62 if flood else 0.0, 14, 1.2)
    if s["water"] > 0.02:
        s["ripple"] += beats
        top = s["water"] * (0.94 + 0.10 * h.level) + 0.035 * np.sin(2.6 * g.x + 0.8 * s["ripple"]) \
            + 0.03 * np.sin(3.1 * g.z - 0.6 * s["ripple"])
        deep = top - g.up
        caustic = np.sin(9 * g.x + 5 * g.up + 0.5 * s["ripple"]) * np.sin(8 * g.z - 6 * g.up - 0.4 * s["ripple"]) > 0.55
        add(rgb, c["well"], alive * ((np.abs(deep) < 0.022) * 1.0 + (deep > 0) * (0.035 + 0.28 * caustic)))

    # --- the mill -------------------------------------------------------------
    count = 4 if storm > 0.4 or f.pad["strike"].active \
        else 1 if q.drive < 0.5 else 4 if q.drops else 2 + (q.opened > 64)
    rgb *= 1 - 0.5 * h.shine
    both = storm > 0.4 and q.scene % 2 == 1  # a second mill at the back, turning against the first
    depth, which, off, there = mill(g, s["yaw"], s["turn"], count)
    parts = [(depth, which, off, there)] + ([mill(g, s["yaw"], s["turn"], count, -1)] if both else [])
    back = 0.86 - (0.86 if both else 1.2) * max(storm, 0.5 * q.drive)  # how deep the sails reach into the cube
    settle = np.clip(q.since / 1.0 - 0.6, 0, 1)
    width = 0.5 + 0.12 * storm
    if shadows > 0.02:  # the sky lights up behind the mill, and the sails are cut out of it
        for depth, which, off, there in parts:
            sky = (depth > back) * (off > 0.62)
            edge = (depth > back) * (np.abs(off - 0.66) < 0.05)
            rgb[np.flatnonzero((depth > back) & (off <= 0.62))] = 0
            add(rgb, c["sky"], sky * shadows * settle * (0.42 + 0.5 * ear.thump) * alive)
            add(rgb, c["bolt"], edge * shadows * settle * 0.7 * alive)
    for depth, which, off, there in parts:
        # In a gale the whole cloth shows, timber red, and heaves with the kick
        sail = (depth > back) * there * (off < width) * ((off / width * 3) % 1.0 < 0.78)
        add(rgb, c["timber"], sail * max(0.0, max(storm, 0.7 * q.drive) - shadows) * settle * (0.42 + 0.5 * ear.thump) * alive)
        spar = (depth > min(back, 0.5)) * there * (off < 0.12)
        add(rgb, c["moon"], spar * (0.75 + 0.25 * ear.thump) * settle * alive * (1 - 0.5 * calm))
    rgb *= q.light

    # --- lightning, only at the peaks -----------------------------------------
    for bolt in s["bolts"]:
        bolt[0] += beats
        age, legs, far, size = bolt
        rgb *= 1 - 0.85 * size * np.exp(-age / 0.5)
        ring = np.clip(1.4 - np.abs(far - 0.75 * age) / 0.07, 0, 1) * np.exp(-age / 1.3)
        add(rgb, c["sky"], ring * 1.5 * size * (age > 0.1))
        for idx, along, n in legs:
            come = np.clip((age * 14 - along - n) * 6, 0, 1)
            jag = 0.35 + 0.65 * (np.sin(23 * along + 5 * n) + np.sin(57 * along) > -0.3)
            rgb[idx] += c["bolt"] * (come * jag * size * (np.exp(-age / 0.35) * 1.3 + 0.35 * np.exp(-age / 1.4)))[:, None]
    s["bolts"] = [b for b in s["bolts"] if b[0] < 5]

    # --- the note, last: one whole sail in lantern light ----------------------
    for depth, which, off, there in parts:
        glow = s["glow"][which] if count == 4 else np.where(there, s["glow"].max(), 0.0)
        reach = 0.86 - 1.5 * (s["deep"][which] if count == 4 else h.pitch) * (0.4 + 0.6 * glow)
        cloth = (off < width) * (depth > (reach if not both else 0.86))
        lattice = np.where((off / width * 3) % 1.0 < 0.78, 1.0, 0.15)  # laths across the sail
        hot = cloth * lattice * glow * alive * q.hero_light
        on = np.flatnonzero(hot > 0.004)
        hot, gold = hot[on, None], np.clip(1.5 * glow[on, None] - 0.2, 0, 1)
        rgb[on] = rgb[on] * (1 - 0.9 * np.minimum(hot, 1)) \
            + (c["timber"] + (c["lantern"] - c["timber"]) * gold) * hot * 1.25
    f.light("strike", c["bolt"], 0.2 + 0.8 * storm)
    f.light("flood", c["well"], 0.2 + 0.8 * s["water"])
