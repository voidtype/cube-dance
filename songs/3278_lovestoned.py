"""Two standing stones on a moor that aren't supposed to move: a tall one in lichen green, a broad one in blue-grey.
A white headlamp sweeps across them, and each time it has gone by they're a shuffle nearer, with a dark socket left in
the turf. At the chorus they touch: a copper seam runs up where they lean and they waltz, two slabs wheeling as one
across the front. In the long slow ending frost comes down, dawn turns them peach, and they're found in the wrong place.

The voice is the hero: every syllable is a copper spark that one stone passes to the other over the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside

API = 1
SONG = {"title": "LoveStoned / I Think She Knows - Radio Edit", "artist": "Justin Timberlake", "bpm": 121.26, "seconds": 325}
SWATCHES = {"lichen": "#7fd018", "slate": "#3f72b8", "lamp": "#ffffff", "copper": "#ff6a1c", "turf": "#0c5a2a",
            "frost": "#bfeaff", "peach": "#ff9a6a"}


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz.T
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": g, "xyz": xyz, "x": x, "y": y, "z": z,
            "floor": (y < -0.95), "roof": (y > 0.95) & (z > 0.8), "sparks": [], "to": 1.0,
            "near": 0.0, "shift": 0.0, "lamp": 0.0, "waltz": 0.0, "roll": 0.0, "seam": 9.0, "socket": 0.0, "coda": False,
            "found": 0.0, "dawn": 0.0, "rings": []}


def fresh(v):
    v["sparks"].clear(), v["rings"].clear()
    v.update(near=0.0, shift=0.0, lamp=0.0, waltz=0.0, roll=0.0, seam=9.0, socket=0.0, coda=False, found=0.0, dawn=0.0)


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    x, y, z, xyz = v["x"], v["y"], v["z"], v["xyz"]
    if f.discontinuity:
        fresh(v)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, time):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / time))

    if s.drop:
        v.update(seam=0.0, coda=False, near=0.0, roll=0.0)
    # Long after the second dance, once it all goes quiet, the night is over
    if s.drops >= 2 and s.since > 120 and s.calm > 6:
        v["coda"] = True
    dance = s.storm > 0.62 and not v["coda"]
    ease("waltz", float(dance), 0.25 if dance else 2.0)
    ease("found", float(v["coda"]), 6.0)
    m, end = v["waltz"], v["found"]
    apart = 1 - min(1.0, m + end)
    v["seam"] += beats
    thump, crack = ear.thump, ear.crack
    beat = 0.35 + 0.65 * s.drive

    # --- the moor, with the stones standing at either side of it ---
    if apart > 0.01:
        was = v["lamp"]
        v["lamp"] = (was + beats / 8) % 1.0
        if v["lamp"] < was and not dance:  # it's gone by: move, quick
            v["near"] = min(1.0, v["near"] + 0.2) if v["near"] < 0.99 else 0.0
            v["socket"] = 1.0
        ease("shift", v["near"], 0.35)
        ease("socket", 0.0, 6.0)
        hold = np.clip((s.togo - 1) / 7, 0.0, 1) if s.togo < 8 else 1.0
        tx, bx = -1.02 + 0.42 * v["shift"], 0.92 - 0.36 * v["shift"]
        hop = 0.10 * thump * s.drive
        tall = inside(box(xyz - np.array([tx, 0.15 + hop, 0], np.float32), 0.40, 1.5, 1.6))
        broad = inside(box(xyz - np.array([bx, -0.75 + hop, 0], np.float32), 0.60, 0.95, 1.6))
        # Veins in the rock crawl with the bass, so the stones look asleep but not dead
        vein = 0.10 + 0.90 * (np.sin(7 * y + 3 * z + 1.1 * x + 0.8 * f.t) > 0.35 - 0.9 * ear.rumble)
        stone = (0.40 + 0.30 * ear.rumble + 0.40 * thump * s.drive) * (0.35 + 0.65 * hold) * alive * apart
        rgb += c["lichen"] * (tall * vein * stone)[:, None]
        rgb += c["slate"] * (broad * vein * stone * 1.25)[:, None]
        hole = (np.abs(x - tx + 0.62) < 0.20) | (np.abs(x - bx - 0.80) < 0.20)
        turf = v["floor"] * (1 - np.maximum(tall, broad)) * (1 - hole * min(1.0, 1.5 * v["socket"]))
        rgb += c["turf"] * (turf * (0.22 + 1.0 * thump * beat) * alive * apart * hold)[:, None]
        # The headlamp: one hard white sheet across the front, with a softer throw behind it
        at = -1.9 + 3.8 * v["lamp"]
        behind = at - (x + 0.25 * y)
        beam = (np.abs(behind) < 0.13) + 0.45 * ((behind > 0.13) & (behind < 0.55 + 0.35 * crack))
        rgb += c["lamp"] * (beam * (0.65 + 0.35 * crack) * alive * apart * hold * (z > -0.6))[:, None]

    # --- the waltz ---
    if m > 0.01:
        lilt = 0.35 + 1.5 * thump  # they step, then glide
        turn = 1 if s.scene % 2 == 0 else -1
        v["roll"] += turn * beats * lilt * (0.24 if s.drops < 2 else 0.34)
        lean = v["roll"] + 0.35 * np.sin(0.6 * v["roll"]) * z / 1.3  # the far side drags behind
        wide = x * np.cos(lean) + y * np.sin(lean)
        size = 0.62 + 0.24 * thump + 0.12 * ear.rumble
        rise = np.clip((v["seam"] * 1.6 - 1.3 - y) * 6, 0, 1) if v["seam"] < 3 else 1.0
        gap = 0.13 + 0.16 * crack
        off = np.abs(wide)
        body = (off < size) & (off > gap)
        glow = (0.5 + 0.5 * thump) * m * alive
        if s.drops >= 2:  # by the second dance they trail their own shadows
            trail = (off > size + 0.14) & (off < size + 0.34)
            rgb += c["slate"] * (trail * glow * 0.45)[:, None]
        rgb += c["lichen"] * (body * (wide < 0) * glow)[:, None]
        rgb += c["slate"] * (body * (wide > 0) * glow * 1.3)[:, None]
        rgb += c["copper"] * ((off <= gap) * rise * m * alive * 1.3)[:, None]
        # and the ground under them jumps
        rgb += c["turf"] * (v["floor"] * (off > size) * (0.12 + 1.2 * thump) * m * alive)[:, None]

    # --- morning ---
    if end > 0.01:
        v["dawn"] = min(1.0, v["dawn"] + beats / 96)
        d = v["dawn"]
        warm = c["frost"] * (1 - d) + c["peach"] * d
        tall = (np.abs(x - 0.12) < 0.30)
        broad = (np.abs(x - 0.90) < 0.42) & (y < 0.5)
        frost = (g.grain < 0.30) & (y > 1.35 - 2.7 * min(1.0, 3 * d))
        twinkle = 0.35 + 0.65 * np.square(np.sin(0.9 * f.t + 40 * g.grain))
        rgb += c["frost"] * (frost * twinkle * (1 - 0.8 * d) * end * alive * 0.7)[:, None]
        # Each strum rolls out from where they're standing, wider and brighter as the sun gets up
        if (ear.beat and ear.beats % 2 == 0) or ear.snap:
            v["rings"] = v["rings"][-3:] + [0.0]
        v["rings"] = [r + beats * 0.75 for r in v["rings"] if r < 3.4]
        far = np.hypot(x - 0.45, y + 0.6)
        for r in v["rings"]:
            wave = (far < r) & (far > r - 0.18 - 0.30 * d * s.drive)
            rgb += c["peach"] * (wave * (0.25 + 0.75 * s.drive) * (1 - r / 3.6) * end * alive)[:, None]
        sun = (y < -1.3 + 1.5 * d) & (np.abs(x) > 0.95)
        rgb += c["peach"] * (sun * (0.18 + 0.35 * thump * s.drive) * end * alive)[:, None]
        solid = np.maximum(tall, broad)
        rgb *= (1 - solid * end)[:, None]
        shine = (0.45 + 0.3 * ear.rumble + 0.25 * thump * s.drive) * end * alive
        rgb += (c["lichen"] * (1 - d) + warm * d) * (tall * shine)[:, None]
        rgb += (c["slate"] * (1 - d) + warm * d) * (broad * ~tall * shine)[:, None]
        rgb += c["copper"] * ((np.abs(x - 0.45) < 0.07) * end * alive * 0.9)[:, None]

    rgb *= (1 - 0.25 * h.shine) * s.light

    # --- what they say to each other ---
    if h.note:
        v["to"] = -v["to"]
        v["sparks"] = v["sparks"][-4:] + [[0.0, v["to"], 0.6 + 0.4 * h.level]]
    v["sparks"] = [[p + beats * 0.9, way, big] for p, way, big in v["sparks"] if p < 1.0]
    for p, way, big in v["sparks"]:
        there = (-1.25 + 2.5 * p) * way
        spark = v["roof"] * (np.abs(x - there) < 0.17 * big * f.size)
        rgb *= (1 - spark)[:, None]
        rgb += c["copper"] * (spark * 1.4 * big * alive * s.hero_light)[:, None]
