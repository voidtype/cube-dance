"""A long coat full of stolen watches. It opens from the middle of the front, held by its back seam, and
shows rows of ticking gold and silver watches on an oxblood lining. The voice holds one watch up at a time,
bigger and whiter than the rest. Every eighth bar a blue light goes by and the coat snaps shut until it has
gone. The drop flings the coat wide and the watches leg it down every rail, first each for itself, then as a
convoy round the front with the blue light after them, then the coat itself flaps on the beat.

Kick: every watch ticks over and swells. Snare: the silver ones flash. Bass: the coat sways and its hem glows.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "HUSTLER (CLUB MIX)", "artist": "Simian Mobile Disco", "bpm": 127.0, "seconds": 396}
SWATCHES = {"gold": "#ff9d0a", "silver": "#b9d6ff", "lining": "#6a0714", "hem": "#ff2a3c", "police": "#0a3cff",
            "glint": "#fff6dc"}
GAP = 0.87  # metres from one watch to the next, three to a rail


def setup(cube):
    p, at = cube.xyz.astype(np.float32), Place(cube)
    axis = np.abs(p).argmin(axis=1)
    x, y, z = p.T
    edge = at.edge
    rng = cube.rng
    # which way along each rail is clockwise as the crowd sees it: right on top, down the right, left below
    clock = np.where(axis == 0, np.sign(y), np.where(axis == 1, -np.sign(x), np.sign(x)))
    pace = rng.uniform(0.7, 1.4, 12) * np.where(rng.permutation(12) % 2, 1, -1)
    # places on the front where the voice holds one up, well apart from one to the next
    ring = [(-.55, 1.15), (1.15, -.4), (-1.15, .4), (.55, -1.15), (1.15, .75), (-.55, -1.15),
            (.1, 1.15), (-1.15, -.6), (.75, 1.15), (0, -1.15), (-1.15, 1.0), (1.15, .2)]
    held = np.stack([np.sqrt((x - a) ** 2 + (y - b) ** 2 + (0.8 * (z - 1.2)) ** 2) for a, b in ring]).astype(np.float32)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "x": x, "y": y, "z": z,
            "u": p[np.arange(cube.n), axis], "edge": edge, "clock": clock.astype(np.float32),
            "pace": pace, "open": (np.arctan2(np.abs(x), z + 1.32) / (np.pi / 2)).astype(np.float32),
            "held": held, "off": np.zeros(12), "round": 0.0, "coat": 0.3, "count": 0, "flip": 0, "blue": 0.0,
            "shown": [], "next": 0, "stride": 0.0, "clear": 0.0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear = q.ear
    beats = f.dt / q.span
    if f.discontinuity:
        s["shown"].clear()
        s["count"] = 0
    if q.drop:
        s["count"] = 0
    elif ear.beat:
        s["count"] += 1
        s["flip"] ^= 1
    n = s["count"]
    busy = q.drive > 0.5
    chorus = q.since < 64 or q.storm > 0.75 and q.drops > 0
    act = (n // 32) % 3
    if q.drops:
        act = (act + q.drops - 1) % 3
    police = busy and n % 32 >= 28 and q.since > 24 and q.togo > 8
    s["blue"] = s["blue"] + beats if police else 0.0

    # how far the coat is open: 0 shut, 0.3 the whole front, 1 right round to the back seam
    if q.togo < 8:
        goal = 0.06 + 0.24 * q.togo / 8
    elif police:
        goal = 0.03
    elif chorus:
        goal = 1.1 if act < 2 or n % 2 == 0 else 0.36
    elif busy:
        goal = (0.38, 0.62, 0.85, 0.5)[(n // 32) % 4] + 0.16 * (n % 8 >= 4)
    else:
        goal = 0.34
    s["coat"] += (goal - s["coat"]) * (1 - np.exp(-beats / 0.22))
    coat = s["coat"] + 0.05 * ear.rumble * np.sin(np.pi * n)  * busy + 0.03 * ear.rumble

    # the watches: each rail carries a row of three
    lunge = 0.25 + 1.5 * ear.thump
    if chorus and act != 2:
        if act == 0:
            s["off"] += s["pace"] * lunge * beats
        else:
            s["round"] += lunge * beats * 1.1
        s["stride"] += beats
    else:
        s["off"] += 0.02 * beats * np.sign(s["pace"])
    place = s["u"] / GAP - s["off"][s["edge"]] - s["clock"] * s["round"] + 0.5
    which = np.floor(place)
    part = place - which - 0.5
    silver = (which + s["edge"]) % 2 > 0.5
    away = np.abs(part) * GAP
    size = 0.145 + 0.05 * ear.thump + 0.04 * chorus
    lens = np.clip((size - away) / 0.025, 0, 1)
    rim = skin(away - size + 0.025, 0.05)
    hand = (part > 0) == bool(s["flip"])  # the tick: the light half changes sides on each beat
    glow = lens * (0.05 + 0.75 * hand) + 0.45 * rim
    if not busy:  # early on half the pockets are empty
        glow = glow * np.where((which + s["edge"]) % 3 < 1.5, 1.0, 0.08)
    glow *= 0.62 + 0.38 * chorus + 0.15 * ear.thump
    shown = np.clip((coat - s["open"]) / 0.03, 0, 1)
    glow = glow * shown
    rgb += (glow * ~silver * (1.0 - 0.35 * ear.crack))[:, None] * c["gold"]
    rgb += (glow * silver * (0.6 + 0.9 * ear.crack))[:, None] * c["silver"]
    rgb += (shown * (0.15 + 0.06 * ear.rumble))[:, None] * c["lining"]
    # the hem of the coat, the hard side between open and dark
    hem = skin(s["open"] - coat, 0.035 + 0.03 * ear.rumble)
    rgb += (hem * (0.35 + 0.65 * ear.rumble))[:, None] * c["hem"]

    # a blue light goes by, left to right, and its lamp turns
    if police or chorus and act == 1:
        if police:
            here = -1.6 + 3.2 * (s["blue"] / 4 % 1)
        else:
            here = -1.6 + 3.2 * ((n % 8 + min(1.0, f.audio.beat)) / 8)
        band = np.clip((0.34 - np.abs(s["x"] - here)) / 0.05, 0, 1) * (0.35 + 0.65 * (s["z"] > 0))
        if chorus:
            rgb *= (1 - 0.9 * band)[:, None]
        rgb += band[:, None] * c["police"]
        if police:  # its light flips from post to post on the shut coat
            side = (s["x"] > 0) == bool(n % 2)
            rgb += (side * (np.abs(s["x"]) > 0.95) * (0.12 + 0.5 * ear.thump))[:, None] * c["police"]
    rgb *= q.light

    # the voice holds one up: big, white, with a ring of light opening from it
    if h.note:
        s["shown"].insert(0, [s["next"] % 12, 0.0])
        s["next"] += 1
        del s["shown"][2:]
    for i, (spot, age) in enumerate(s["shown"]):
        s["shown"][i][1] += beats
        force = (max(h.level, 0.4) if i == 0 and h.on else 1.0) * np.exp(-age / 0.55)
        if force < 0.04:
            continue
        d = s["held"][spot]
        big = np.clip((0.36 - d) / 0.04, 0, 1)
        rgb *= (1 - 0.8 * big * min(1, force))[:, None]
        rgb += ((big + 0.5 * skin(d - 0.38 - 0.8 * age, 0.08)) * force * q.hero_light)[:, None] * c["glint"]
