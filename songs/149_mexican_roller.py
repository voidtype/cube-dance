"""Lucha libre against a steamroller, fought in the red, white and green of the title.

The cube is the ring. In the dark intro only a mask looks out: two laced eyes that open with the
bass and a seam stitching itself between them. The drop is a body slam: a tilted red and green body
hits the mat on the beat, the mat goes white, and it bounces twice more, lower each time.

The growling bass is the hero and it is the ROLLER, a striped drum that shoves forward on every note
and lays a striped road behind it. Between its passes come a bout (a red and a green fighter circling
the corners, white only where they collide), a run off the ropes, and the mask again, glaring.
The breakdown is the referee's ten-count: one edge struck at a time, ten of the twelve, and the last
two never come, because he gets up. The second drop squeezes the ring between two bodies, floor and
ceiling, and then between two drums turning against each other like a mangle.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Mexican Roller Eb", "artist": "", "bpm": 174, "seconds": 226}
SWATCHES = {"rojo": "#ff0612", "verde": "#00c21c", "blanco": "#fff0d8"}
KNOBS = {"roller": Knob(1.0, 0.3, 1.5), "corner men": Knob(0.7, 0, 1.2)}
PADS = {"slam": Pad("fire", "blanco"), "mask": Pad("hold", "rojo")}
HALF = 1.3
FIRST = ("roller", "bout", "ropes", "mask")
SECOND = ("mangle", "ropes", "bout", "mangle", "mask", "roller")


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    y01 = (g.y + 1) / 2
    tarmac = (np.abs(g.y + 1) < 0.12) & (np.abs(g.x) > 0.9)
    # The mask, worn on two opposite faces: slanted eyes in the upper corners, a stitched seam
    # along the brow and a mouth along the floor.
    face = np.abs(g.z) > 0.9
    slant = np.abs(g.x) * 0.75 + g.y * 0.65
    eye = face & (np.abs(g.x) > 0.45) & (g.y > 0.45)
    brow = face & (g.y > 0.9)
    mouth = face & (g.y < -0.9) & (np.abs(g.x) < 0.62)
    lace = np.zeros(cube.n, bool)
    lace[np.flatnonzero(cube.diagonals)] = True
    return {"hero": Hero("bass"), "score": Score(), "at": g, "xyz": np.array(cube.xyz, np.float32),
            "mat": (np.abs(g.y + 1) < 0.12), "lid": np.abs(g.y - 1) < 0.12, "tarmac": tarmac,
            "face": face, "eye": eye, "slant": slant, "brow": brow, "mouth": mouth, "lace": lace,
            "y01": y01, "clock": 0.0, "way": 0.0, "shove": 0.0, "hit": 0.0, "clash": 0.0, "turn": 0,
            "spin": 0.0, "slam": 99.0, "down": 0.0, "count": 0, "struck": 0.0,
            "fall": 0, "rested": False, "scene": 0, "seen": 0,
            "order": np.array([0, 7, 2, 9, 4, 11, 6, 1, 8, 3])}


def stripes(angle, c, count=6):
    """Red, white, green sectors with a black gap between them, so the turning reads."""
    k = angle / (2 * np.pi) * count
    paint = np.stack((c["rojo"], c["blanco"], c["verde"]))
    return paint[np.floor(k).astype(int) % 3] * ((k % 1) > 0.12)[:, None]


def drum(m, c, z, y, r, turn, across=False):
    """A solid drum lying on its side: paint on the lights it covers, and a hot rim."""
    p = m["xyz"]
    u, v = (p[:, 0] if across else p[:, 2]) - z, p[:, 1] - y
    d = np.hypot(u, v) - r
    body = stripes(np.arctan2(v, u) - turn, c) * inside(d)[:, None]
    return body, skin(d, 0.09), d


def body(m, c, height, tilt, yaw):
    """The wrestler in the air: a thick tilted plank, red on one side and green on the other."""
    p = turned(m["xyz"], yaw=yaw, roll=tilt, at=(0, height, 0))
    lit = inside(slab(p, 0.34))
    return np.where(p[:, :1] > 0, c["rojo"], c["verde"]) * lit[:, None]


def bounce(b):
    """Height of a body b beats after it lands (0-1): bounces of 4, 2 and 2 beats."""
    for start, long, top in ((0, 4, 1.0), (4, 2, 0.5), (6, 2, 0.3)):
        if b < start + long:
            q = (b - start) / long
            return top * 4 * q * (1 - q), b - start
    return 0.0, 9.0


def mask(m, c, opened, seam, flip):
    out = np.zeros((len(m["y01"]), 3), np.float32)
    g = m["at"]
    lid = np.abs(m["slant"] - 0.98) < 0.08 + 0.4 * opened
    side = (g.x > 0) ^ flip
    paint = np.where(side[:, None], c["rojo"], c["verde"])
    out += (m["eye"] & lid)[:, None] * (paint + m["lace"][:, None] * c["blanco"] * 0.55)
    # The stitches: short dashes creeping in from the eyes to the middle of the brow
    dash = m["brow"] & ((np.abs(g.x) * 9) % 1 > 0.5) & (np.abs(g.x) > 1 - seam)
    return out + dash[:, None] * c["blanco"] * 0.35


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, xyz = s.ear, m["xyz"]
    beats = f.dt / s.span
    fade = lambda n: float(np.exp(-beats / n))
    if f.discontinuity:
        m.update(clock=0.0, shove=0.0, hit=0.0, clash=0.0, slam=99.0, down=0.0, struck=0.0, count=0,
                 fall=0, rested=False, scene=0, seen=0)
    m["clock"] += beats
    m["slam"] += beats
    m["shove"] *= fade(0.5)
    m["hit"] *= fade(0.35)
    m["clash"] *= fade(0.45)
    m["struck"] *= fade(1.1)
    if h.note:
        m["shove"] = 1.0
    if ear.kick:
        m["hit"] = 1.0
        m["turn"] += 1
    if ear.snap:
        m["clash"] = 1.0
    if s.drop or f.pad["slam"].pressed:
        m["slam"] = 0.0
    move = beats * (0.35 + 1.3 * m["shove"] + 0.4 * h.level)
    m["way"] += move
    low = s.storm < 0.4
    m["rested"] |= m["down"] > 24
    if s.drop:  # a fall is a drop out of a real breakdown. Later ones in the same half don't count.
        if m["rested"] or not m["fall"]:
            m["fall"], m["scene"] = m["fall"] + 1, -1
        m["rested"], m["seen"] = False, -1
    if s.scene != m["seen"]:
        m["scene"], m["seen"] = m["scene"] + 1, s.scene
    second = m["fall"] > 0 and m["fall"] % 2 == 0
    m["down"] = m["down"] + beats if low and s.drops else 0.0
    growl = min(1.0, 0.6 + 0.6 * h.level) * f.knob["roller"]

    act = "wait" if not s.drops else "count"
    if not low:
        plan = SECOND if second else FIRST
        act = plan[m["scene"] % len(plan)] if s.drops else "roller"
    if f.pad["mask"].active:
        act = "mask"
    if m["slam"] < 8:
        act = "slam"

    if act == "slam":
        b = m["slam"]
        up, landed = bounce(b)
        flash = np.exp(-landed / 0.8)
        if second:  # two of them, meeting in the middle and thrown apart to floor and ceiling
            tilt = 0.5 * up
            for way in (-1, 1):
                rgb += body(m, c, way * (0.12 + 1.15 * up), way * tilt, b * 0.35)
            waist = inside(np.abs(xyz[:, 1]) - (0.1 + 0.35 * flash))
            rgb += (waist * flash)[:, None] * c["blanco"]
            rgb += ((m["mat"] | m["lid"]) & (up > 0.93))[:, None] * c["blanco"] * 0.5
        else:
            rgb += body(m, c, -1.15 + 2.1 * up, 0.55 * np.sin(b * np.pi / 4) , 0.6 + b * 0.3)
            rgb += (m["mat"] * flash)[:, None] * c["blanco"]
            # The ring posts jolt: a short white bar thrown up each one by the landing
            jolt = np.abs(m["y01"] - landed * 0.55) < 0.09
            rgb += (jolt & g.post)[:, None] * c["blanco"] * 0.8 * max(0.0, 1 - landed / 2)

    elif act in ("roller", "mangle"):
        reach = 1.55
        lap = (m["way"] / 7) % 2
        going = 1 if lap < 1 else -1
        z = going * (-reach + 2 * reach * (lap % 1))
        turn = -m["way"] * 0.9 * going
        across = int(m["way"] / 14) % 2 == 1
        if act == "roller":
            paint, rim, _ = drum(m, c, z, -0.42, 0.98, turn, across)
            rgb += paint * growl + rim[:, None] * c["blanco"] * (0.25 + 0.75 * m["shove"])
            # The road it has laid: hard bars on the two floor edges it has already flattened
            u, o = (xyz[:, 0], g.z) if across else (xyz[:, 2], g.x)
            done = m["mat"] & (np.abs(o) > 0.9) & ((z - u) * going > 0.45)
            road = done & ((u * 3.1) % 1 > 0.3)
            rgb += road[:, None] * np.where(o[:, None] > 0, c["rojo"], c["verde"]) * 0.85
        else:
            one, rim1, d1 = drum(m, c, z, -0.72, 0.82, turn, across)
            two, rim2, d2 = drum(m, c, -z, 0.72, 0.82, turn, across)
            rgb += (one + two) * growl
            rgb += np.maximum(rim1, rim2)[:, None] * c["blanco"] * (0.15 + 0.75 * m["shove"])
            nip = inside(np.abs(xyz[:, 1]) - 0.07) * max(0.0, 1 - abs(z) / 0.9)  # the squeeze
            rgb += nip[:, None] * c["blanco"] * h.level

    elif act == "bout":
        # They circle, half a ring apart. A snare throws them together at one corner.
        m["spin"] += beats * (0.16 + 0.35 * m["shove"])
        lunge = m["clash"] ** 0.7
        blows = []
        for way in (0, np.pi):
            a = m["spin"] + way * (1 - 0.82 * lunge)
            high = (0.55 if way else -0.55) * (1 - lunge) * np.cos(m["spin"] * 0.7)
            big = 0.95 + 0.35 * h.level
            blows.append(inside(ball(xyz - np.array([1.5 * np.cos(a), high, 1.5 * np.sin(a)], np.float32), big)))
        red, green = blows
        both = np.minimum(red, green)
        rgb += (red - both)[:, None] * c["rojo"] * growl + (green - both)[:, None] * c["verde"] * growl
        rgb += both[:, None] * c["blanco"]

    elif act == "ropes":
        # Two upright sheets run wall to wall and spring off the ropes, crossing at the middle
        q = m["way"] / 4
        for k, (axis, paint) in enumerate(((g.x, c["rojo"]), (g.z, c["verde"]))):
            there = 1.0 - 2 * abs((q + 0.5 * k) % 2 - 1)
            lean = 0.45 * np.cos(np.pi * (q + 0.5 * k)) * g.y
            on = np.abs(axis - there - lean) < 0.2 + 0.16 * h.level
            rgb += on[:, None] * paint * growl
            # The rope he hits: that wall's top edge stretches from the middle outwards
            near = max(0.0, abs(there) - 0.72) / 0.28
            other = g.z if k == 0 else g.x
            rope = (axis * np.sign(there) > 0.9) & (np.abs(g.y) > 0.9) & (np.abs(other) < near)
            rgb += rope[:, None] * c["blanco"] * 0.65

    elif act == "mask":
        flip = bool(int(m["clock"] / 8) % 2)
        rgb += mask(m, c, 0.25 + 0.75 * h.level, 0.0, flip) * growl * 1.2
        teeth = m["mouth"] & ((g.x * 5 + 0.5 * (m["turn"] % 2)) % 1 > 0.5)
        rgb += teeth[:, None] * c["blanco"] * (0.2 + 0.8 * m["shove"])

    elif act == "wait":
        seam = min(1.0, m["clock"] / 48)
        blink = 0.0 if m["clock"] % 16 > 15.6 else 1.0
        awake = 0.12 + 0.88 * h.level
        rgb += mask(m, c, awake * blink, seam, False) * (0.55 + 0.45 * h.level)

    if not low and act not in ("slam", "mask"):
        # Corner men: one corner's laces per snare, walking to the opposite corner each time
        who = (0, 7, 3, 4, 6, 1, 5, 2)[m["turn"] % 8]
        rgb += ((g.near == who) & m["lace"])[:, None] * c["blanco"] * m["clash"] * f.knob["corner men"]

    rgb *= s.light

    if act == "count":
        if s.togo < 90:
            n = int(np.clip((48 - s.togo) // 4 + 1, 0, 10))
        else:
            n = int(m["down"] / 4) % 11
        if n != m["count"]:
            m["count"], m["struck"] = n, 1.0 if n else 0.0
        far = np.abs(np.where(np.abs(g.x) < 0.9, g.x, np.where(np.abs(g.y) < 0.9, g.y, g.z)))
        for i in range(n):
            on = g.edge == m["order"][i]
            if i == n - 1:  # the referee's hand: strikes the middle of the edge and runs to its ends
                hand = on & (far < 1.4 * (1 - m["struck"]) + 0.12)
                rgb += hand[:, None] * c["blanco"] * (0.3 + 0.7 * m["struck"]) * s.hero_light
            else:       # the ones already counted stay as a chalk mark in the middle
                chalk = on & (far < 0.16)
                rgb += chalk[:, None] * (c["rojo"] if i % 2 else c["verde"]) * 0.8 * s.hero_light
        # Two spent fighters drift past each other on opposite sides, breathing with the bass
        a = m["clock"] * 0.05
        for way, paint in ((0, c["rojo"]), (np.pi, c["verde"])):
            at = np.array([1.35 * np.cos(a + way), 0.9 * np.sin(a * 1.7 + way), 1.35 * np.sin(a + way)], np.float32)
            rgb += skin(ball(xyz - at, 0.6 + 0.15 * h.level), 0.12)[:, None] * paint * 0.8 * s.light
    np.clip(rgb, 0, 1, out=rgb)
