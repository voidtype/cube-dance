"""The sweep and the blocked flue. The cube is the inside of a chimney packed with tar: black, with a few jagged cracks
of sour orange that the growl forces open. A round bristle brush, a spiky white ring, is rammed up from the hearth
one rod higher at each shove, twisting, and sinks back with soot falling past it. At the drop it bursts out of the
top, the black plug drops through the floor, and clean brick walls stand there with cold blue sky pouring down them.
After that the bricks jump on the kick, the brush whips through on the snare, then crosses from wall to wall."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cleansing", "artist": "Noisia & Former", "bpm": 150.02, "seconds": 270}
SWATCHES = {"crack": "#ff6a00", "tar": "#ff2600", "bristle": "#ffffff", "sky": "#0078ff", "ice": "#8fe0ff"}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    rng = cube.rng
    ang = (np.arctan2(z, x) / (2 * np.pi)) % 1.0
    wide = np.where(np.abs(z) > .96, x, z)                      # along the wall this light is on
    course = np.floor((y + 1.4) / 0.23).astype(int)
    shift = wide / 0.52 + 0.5 * (course % 2)
    brick = np.floor(shift).astype(int)
    joint = np.minimum((y + 1.4) / 0.23 % 1.0 * 0.23, np.minimum(shift % 1.0, 1 - shift % 1.0) * 0.52)
    wall = np.where(np.abs(z) > .96, z > 0, 2 + (x > 0)).astype(int)
    # cracks: thin wandering lines through the tar
    bend = 0.16 * np.sin(5.1 * y + 2 * wall) + 0.09 * np.sin(13 * y + 1.7 * wide) + 0.10 * np.sin(6.3 * wide + wall)
    crack = np.abs((y * 0.62 + wide * 0.85 + bend) % 0.62 - 0.31)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z, "ang": ang.astype(np.float32),
            "wide": wide, "front": z > .96, "course": course, "brick": brick, "wall": wall, "solid": (joint > 0.028).astype(np.float32),
            "tone": rng.random((4, 14, 9))[wall, course % 14, brick % 9].astype(np.float32),
            "crack": crack.astype(np.float32), "lane": rng.random(64), "teeth": rng.random(96).astype(np.float32),
            "twist": 0.0, "high": -1.2, "rod": 0, "shove": 0.0, "pour": 0.0, "soot": 0.0, "whip": 9.0, "way": 1, "kick": 0.0,
            "odd": 0, "open": 0.0}


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h, sc = s["hero"], s["score"].follow(f, s["hero"])
    ear, span = sc.ear, sc.span
    beats = dt / span
    alive, storm, drive = min(1.0, 3 * f.energy), sc.storm, sc.drive
    x, y, front = s["x"], s["y"], s["front"]
    if f.discontinuity:
        s["high"], s["rod"], s["whip"] = -1.2, 0, 9.0
    face = np.where(front, 1.0, 0.6)
    scene = sc.scene % 3
    clean = float(np.clip(storm * 1.6 - 0.3, 0, 1))              # how much of the flue has been swept

    def add(v, colour, much):
        if much > 0.004:
            v = np.asarray(v, np.float32)
            for k in range(3):
                if colour[k] > 0.01:
                    rgb[:, k] += v * float(much * colour[k])

    def bristles(along, at, size, reach):
        """A disc of wire seen from its edge: a hard core with teeth of every length."""
        tooth = s["teeth"][((s["ang"] * 3 + s["twist"]) * 96).astype(int) % 96]
        gap = np.abs(along - at)
        return np.clip((size + reach * tooth * tooth - gap) / 0.02, 0, 1) * np.where(gap < size, 1.0, 0.7)

    growl = h.level * alive
    s["twist"] += beats * (0.04 + 0.45 * growl)
    s["kick"] = 1.0 if ear.kick else s["kick"] * np.exp(-beats / 0.45)
    if ear.kick:
        s["odd"] ^= 1

    # --- tar, and the light behind it
    s["open"] += (growl - s["open"]) * (1 - np.exp(-dt / 0.05))
    dirty = 1 - 0.9 * clean
    gape = 0.024 + (0.065 * s["open"] + 0.030 * s["kick"]) * (0.5 + 0.5 * drive)
    glow = np.clip((gape - s["crack"]) / 0.012, 0, 1)
    hot = np.where(s["tone"] > 0.35, 1.0, 0.35) * face
    add(glow * hot, c["crack"], alive * dirty * (0.35 + 0.65 * s["open"]))
    hot = hot * (s["tone"] > 0.45)
    halo = np.clip(1 - s["crack"] / (0.05 + 0.16 * s["kick"]), 0, 1)
    add(halo * hot, c["tar"], alive * dirty * drive * 0.45 * s["kick"])

    # --- clean brick, with the sky running down it
    s["pour"] += beats * (0.55 + 0.35 * drive)
    if clean > 0.01:
        fall = (s["pour"] + y * 0.42 + 0.28 * np.abs(s["wide"]) + 0.30 * s["tone"]) % 1.0      # sheets of sky coming down, one brick at a time
        sheet = np.clip((fall - 0.56) * 6, 0, 1)
        if scene == 1:                                             # running bond: every other brick jumps out
            jump = ((s["course"] + s["brick"]) % 2 == s["odd"])
            sheet = np.where(jump, 0.25 + 0.75 * s["kick"], 0.0) + 0.35 * sheet * ~jump
        elif scene == 2:                                           # one wall at a time gets the whole sky
            turn = np.array([1, 0, 1, 0])[s["wall"]] == s["odd"]
            sheet = sheet * np.where(turn | front, 1.0, 0.15)
        show = s["solid"] * sheet * np.maximum(0, 1.3 * s["tone"] - 0.3) * face
        add(show, c["sky"], alive * clean * (0.85 + 0.3 * ear.rumble))
        # the kick knocks a course of ice-blue bricks out, from the hearth and the pot towards the middle
        band = np.abs(np.abs(y) - (1.3 - 1.25 * (1 - s["kick"]))) < 0.17
        add(band * s["solid"] * face, c["ice"], alive * clean * max(drive, 0.3) * s["kick"] * 0.95)
        # the growl still finds a bit of fire between the bricks
        add((1 - s["solid"]) * (s["tone"] > 0.7) * face, c["crack"], alive * clean * max(0.0, s["open"] - 0.35))

    # --- soot falling, only where nothing has been swept yet
    s["soot"] += beats * 0.5
    lane = s["lane"][((s["ang"] * 64).astype(int)) % 64]
    drop = (y * 0.35 + s["soot"] * (0.7 + 0.6 * lane) + lane * 7) % 1.0
    add((drop < 0.05) * (lane < 0.7) * face, c["tar"], alive * (1 - clean) * 0.75)

    # --- the plug: everything black falls out through the floor, and the sky follows it down
    if sc.since < 4:
        edge = 1.45 - 1.45 * sc.since ** 1.5
        rgb[y < edge] = 0
        lip = (y < edge) & (y > edge - 0.10 - 0.25 * s["tone"])
        add(lip, c["crack"], 1.0)
    rgb *= (1 - 0.3 * h.shine * (1 - clean)) * sc.light

    # --- the brush, last
    if ear.beat and storm < 0.4 and ear.beats % 2 == 0:            # a shove, one rod higher than the last
        s["rod"] = s["rod"] % 8 + 1
        s["shove"] = 1.0
    s["shove"] = max(0.0, s["shove"] - beats / 2.0)
    if ear.snap and s["whip"] > 0.9:
        s["whip"], s["way"] = 0.0, -s["way"]
    s["whip"] += beats
    body = face * alive * sc.hero_light
    out = np.zeros_like(x)
    if sc.since < 4:                                               # out of the pot, spinning
        s["twist"] += beats * 1.6
        out = bristles(y, min(1.15, -1.3 + 5 * sc.since), 0.12, 0.75 * np.exp(-0.5 * sc.since))
    elif storm > 0.4:
        t = s["whip"]
        if t < 1.5:
            go = 1 - np.exp(-4.0 * t)
            along = x if scene == 2 else y
            out = bristles(along, s["way"] * (-1.3 + 2.45 * go), 0.09, 0.42) * min(1.0, (1.5 - t) * 2)
            if sc.drops >= 2:                                      # a second sweep works from the other end
                out = np.maximum(out, bristles(along, -s["way"] * (-1.3 + 2.45 * go), 0.09, 0.42) * min(1.0, (1.5 - t) * 2))
    else:
        aim = -1.15 + 2.2 * (s["rod"] / 8) * np.sin(np.pi * min(1.0, 1.25 * s["shove"])) ** 0.6 if s["shove"] > 0 else -1.15
        s["high"] += (aim - s["high"]) * (1 - np.exp(-beats / 0.10))
        out = bristles(y, s["high"], 0.09, 0.34 + 0.34 * growl)
        rgb[np.abs(y - s["high"]) < 0.5] *= 0.35
        rod = front & (np.abs(np.abs(x) - 1.15) < 0.05) & (y < s["high"])
        add(rod, c["ice"], alive * sc.hero_light * 0.35)
    rgb[:] *= (1 - 0.85 * out)[:, None]
    rgb[:] += (out * body)[:, None] * c["bristle"]
