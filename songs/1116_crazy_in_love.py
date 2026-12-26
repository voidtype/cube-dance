"""She walks down a street of men reading the paper. Five grey newsprint sheets stand in a row across the
front (dimmer ones line the other sides), dull, level, printed in hard lines, and one crimson upright with a
gold outline struts past them on the beat, posing on each front post. Every page dips as she passes and her
heel sends a gold ring out along the floor. The horns drop every sheet flat at once and throw a gold bell
open from her feet; in the chorus a crimson carpet is down, a double of her comes the other way and the
uh-oh-uh-ohs bob the readers odd against even. Later choruses send another down each side. For
the rap the papers are lowered, rolled up and thrown like bouquets over the front, post to post.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Beyoncé, JAY-Z - Crazy In Love (feat. Jay-Z)", "artist": "", "bpm": 99.27, "seconds": 236}
SWATCHES = {"newsprint": "#8f9094", "page": "#fff1d6", "crimson": "#f00024", "gold": "#ffa800"}
KNOBS = {"papers": Knob(1.0, 0.2, 1.6), "stride": Knob(1.0, 0.6, 1.6)}
PADS = {"horns": Pad("fire", "gold"), "throw": Pad("fire", "page")}

WALK = np.array([-1.15, -0.45, 0.45, 1.15, 1.15, 0.45, -0.45, -1.15])  # one step a beat, a pose on each post
SLOT = 0.54  # one reader, five to a side
MIDDLE = (np.arange(5) - 2) * SLOT


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front, back = z > 0.95, z < -0.95
    along = np.where(front | back, x, z)
    seat = np.clip(((along + 1.35) / SLOT).astype(int), 0, 4)
    margin = np.abs(along - MIDDLE[seat]) < 0.225
    # Lines of print across a page, and a solid masthead
    ink = ((y + 1.35) % 0.27 < 0.19) | (y > 1.0) | (y < -1.0)
    # The way a paper flies: up the left front post, over the top rail, down the right one
    left, right, top = x < -0.95, x > 0.95, y > 0.95
    rise = (y + 1.35) / 2.7
    flight = np.where(left & ~top, rise, np.where(right & ~top, 3 - rise, 1 + (x + 1.35) / 2.7)) / 3
    flight = np.where((front | back) & (left | right | top), flight, 9.0).astype(np.float32)
    return {"hero": Hero("stab", 350, 1900), "score": Score(), "at": Place(cube),
            "x": x, "y": y, "z": z, "front": front, "seat": seat, "flight": flight,
            "page": (margin & ink).astype(np.float32) * np.where(front, 1.0, 0.17),
            "near": np.where(front, 1.0, np.where(back, 0.3, 0.55)).astype(np.float32),
            "stage": np.where(front, 1.0, np.where(back, 0.11, 0.0)).astype(np.float32),  # her part of the street
            "floor": y < -0.95, "tall": np.full(5, 1.4), "walk": -1.15, "side": -1.15, "step": 0,
            "heels": [], "bells": [], "rolls": [], "flat": 9.0, "hand": 0}


def upright(x, y, at):
    """How much of each light is her crimson, and how much her gold outline."""
    d = np.abs(x - at)
    body = (d < 0.26).astype(np.float32)
    line = body * ((d > 0.17) | (np.abs(y) > 1.25))
    return body - line, line


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, x, y, z = s.ear, q["x"], q["y"], q["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        q["heels"].clear(), q["bells"].clear(), q["rolls"].clear()
    alive = min(1.0, 4 * f.energy)
    chorus = s.storm > 0.5
    rap = s.drops >= 2 and not chorus and s.drive > 0.3

    # Her step: quick to the next place, then held with a hard stop
    if ear.beat:
        q["step"] += 1
        q["heels"].append([0.0, q["walk"]])
    glide = 1 - np.exp(-beats * 7 * k["stride"])
    q["walk"] += (WALK[q["step"] % 8] - q["walk"]) * glide
    q["side"] += (WALK[(q["step"] + 4) % 8] - q["side"]) * glide
    her = q["walk"]

    q["flat"] += beats
    if (h.note and q["flat"] > 0.7 and (chorus or h.level > 0.8)) or f.pad["horns"].pressed or s.drop:
        q["flat"] = 0.0
        q["bells"].append([0.0, her])
    if rap and ear.snap or f.pad["throw"].pressed:
        q["rolls"].append([0.0, q["hand"] % 2])
        q["hand"] += 1

    # The readers. A page is up until she passes, the horns hit, or the chorus is about to come.
    goal = np.full(5, 1.4)
    if chorus:
        half = int(s.ear.beats * 2 + (f.audio.beat > 0.5)) % 2
        goal[(np.arange(5) + half) % 2 == 0] = 0.25
    elif rap:
        goal[:] = -0.1
    goal[np.abs(MIDDLE - her) < 0.42] = -0.95
    if s.togo < 4:
        goal[:] = -1.35 + 0.6 * max(0.0, s.togo - 1)
    down = q["flat"] < 0.45
    if down:
        goal[:] = -1.0
    q["tall"] += (goal - q["tall"]) * (1 - np.exp(-beats * (22 if down else 9)))
    top = q["tall"][q["seat"]]
    shown = q["page"] * np.clip((top - y) / 0.04, 0, 1)
    edge = shown * (top - y < 0.2)
    paper = 0.24 + 0.34 * ear.crack + 0.10 * s.storm
    tint = c["newsprint"] + (c["page"] - c["newsprint"]) * max(0.75 * s.storm, 0.6 * ear.crack)
    rgb += (shown * paper * alive * k["papers"])[:, None] * tint
    rgb += (edge * (0.2 + 0.5 * s.storm) * alive)[:, None] * c["page"]

    # The carpet, unrolled from her feet by the drop
    laid = np.clip((s.storm - 0.6) * 4, 0, 1)
    if laid > 0:
        reach = 4.0 if s.since > 8 else 3.0 * s.since
        carpet = q["floor"] & (z > -0.2) & (np.hypot(x - her, z - 1.15) < reach)
        rgb += (carpet * q["near"] * (0.32 + 0.45 * ear.thump) * laid)[:, None] * c["crimson"]

    # Heels: gold rings running out along the floor
    for w in q["heels"]:
        w[0] += beats
        ring = np.abs(np.hypot(x - w[1], z - 1.15) - 1.7 * w[0]) < 0.17
        rgb += (ring * q["floor"] * q["near"] * 0.85 * max(0.0, 1 - w[0] / 1.6) * alive)[:, None] * c["gold"]
    q["heels"][:] = [w for w in q["heels"][-4:] if w[0] < 1.6]

    # Papers rolled up and thrown, a crimson ribbon round the middle
    for r in q["rolls"]:
        r[0] += beats / 2.6
        t = r[0] + 0.09 * np.sin(2 * np.pi * r[0])  # hangs at the top of the throw
        d = np.abs(q["flight"] - (t if r[1] == 0 else 1 - t))
        roll = (d < 0.085) * q["near"]
        ribbon = d < 0.022
        rgb *= (1 - roll)[:, None]
        rgb += (roll * ~ribbon)[:, None] * c["page"] * 0.95 + (roll * ribbon)[:, None] * c["crimson"]
    q["rolls"][:] = [r for r in q["rolls"][-5:] if r[0] < 1.1]
    rgb *= s.light

    # The horns: a gold bell flung open from her feet, across the front and echoed on the back
    bright = s.hero_light * alive
    for b in q["bells"]:
        b[0] += beats
        spread = 0.12 + 1.5 * (1 - np.exp(-2.2 * b[0]))
        gap = np.abs(x - b[1]) - spread * (y + 1.35) * 0.9
        horn = (np.abs(gap) < (0.36 if chorus else 0.2)) * (np.abs(z) > 0.95) * q["near"]
        rgb += (horn * max(0.0, 1 - b[0] / 1.5) * (0.6 + 0.6 * s.storm) * bright)[:, None] * c["gold"]
    q["bells"][:] = [b for b in q["bells"][-3:] if b[0] < 1.5]

    # Her, always on top. Later choruses send company.
    who = [(x, her, q["stage"])]
    if chorus:
        who.append((x, -her, q["stage"] * 0.9))
    if chorus and s.drops >= 2:
        who.append((z, q["side"], np.where(np.abs(x) > 0.95, 0.8, 0.0) * (np.abs(z) < 0.95)))
    for line, at, near in who:
        body, trim = upright(line, y, at)
        rgb *= (1 - (body + trim) * (near > 0))[:, None]
        rgb += (body * near * (0.75 + 0.25 * ear.thump) * bright)[:, None] * c["crimson"]
        rgb += (trim * near * bright)[:, None] * c["gold"]
    np.clip(rgb, 0, 1, out=rgb)
