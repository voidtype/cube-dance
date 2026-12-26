"""A speech scrambler from a locked ministry room. The voice is written along the frame as a line of hard olive-white
dashes, but every side of the cube is chopped into five blocks and they're dealt out in the wrong order, some of them
upside down on the bottom rail. Kicks stamp one block solid, snares flash the cuts between them, and the posts carry the
voice as a jagged bar round the middle. Every phrase the order changes behind a falling black shutter.
Before a drop the shutter closes in from both sides to one slit in the middle. The drop has the right key for one bar:
the blocks snap into a single clean white line round the top of the cube, the voice pumping on the posts, then the shutter falls and it's nonsense again, in
acid green, re-dealt every bar, with twice the blocks being stamped from the second drop on.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cryptic Speech - Original Mix", "artist": "UMEK", "bpm": 131.0, "seconds": 354}
SWATCHES = {"olive": "#8f8a24", "drab": "#3a3d0c", "speech": "#f6f8dc", "acid": "#86ff00", "cut": "#d8ffe0"}
N, FINE = 256, 32  # how much of the sentence is kept, and steps in a beat


def setup(cube):
    g = Place(cube)
    face = np.where(g.z > 0.86, 0, np.where(g.z < -0.86, 2, np.where(g.x > 0, 1, 3)))
    # along each side, read from left to right by somebody standing in front of it
    u = np.choose(face, (g.x, -g.z, -g.x, g.z)) * 0.5 + 0.5
    u = np.clip(u, 0, 0.9999)
    block = (u * 5).astype(int)
    local = u * 5 - block
    return {"hero": Hero("voice", 280, 1500), "score": Score(), "at": g, "face": face, "u": u, "block": block,
            "local": local, "cell": face * 5 + block, "join": np.minimum(local, 1 - local),
            "top": g.y > 0, "wide": np.minimum((np.clip(g.x, -1, 0.9999) * 0.5 + 0.5) * 5, 4.999).astype(int),
            "tape": np.zeros(N), "pos": 0.0, "mean": 0.35, "said": 0.0, "order": np.arange(20) % 5, "flip": np.zeros(20, bool),
            "rng": cube.rng, "key": None, "shut": 9.0, "stamp": np.zeros(5), "turn": 0, "bass": 0.0, "cuts": 0.0, "slit": 1.0}


def deal(m):
    """New order and new upside-down blocks. No side ever comes out right."""
    for side in range(4):
        o = m["rng"].permutation(5)
        while (o == np.arange(5)).sum() > 1:
            o = m["rng"].permutation(5)
        m["order"][side * 5:side * 5 + 5] = o
        m["flip"][side * 5:side * 5 + 5] = m["rng"].permutation([True, True, False, False, m["rng"].random() < 0.5])


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["tape"][:] = 0
        m["stamp"][:] = 0
        m["shut"], m["slit"] = 9.0, 1.0
    alive = min(1.0, 3 * f.energy)

    # --- the tape: what was just said, 32 steps a beat
    say = max(h.level, 0.75 * ear.crack, 0.5 * ear.voice) * alive
    m["said"] = say = m["said"] + (say - m["said"]) * (1 - np.exp(-beats / (0.03 if say > m["said"] else 0.14)))
    old = int(m["pos"] * FINE)
    m["pos"] += beats * (1.0 if s.drive > 0.4 else 0.5)
    now = int(m["pos"] * FINE)
    m["tape"][np.arange(old, now + 1) % N] = say
    m["mean"] += (say - m["mean"]) * (1 - np.exp(-beats / 6))

    # --- the key: a bar of sense at the drop, then a new deal every phrase, or every bar in the chorus
    clean = s.since < 4
    act = (s.drops, clean, ear.beats // (4 if s.storm > 0.6 else 16))
    if act != m["key"]:
        if not clean:
            deal(m)
            if m["key"] is None or m["key"][1] or act[2] % 4 == 0:
                m["shut"] = 0.0
        m["key"] = act
    m["shut"] += beats
    order = np.arange(20) % 5 if clean else m["order"]
    flip = m["flip"] & (not clean)
    slot = order[m["cell"]]
    ago = (4 - slot) * 0.5 + (1 - m["local"]) * 0.5
    word = m["tape"][(now - (ago * FINE).astype(int)) % N]

    storm = s.storm
    green = storm if not clean else 0.0
    voice = c["speech"] * (1 - green) + c["acid"] * green
    ink = c["olive"] * (1 - 0.6 * green) + c["acid"] * 0.6 * green

    # --- the sentence: dashes on whichever rail this block landed on, a jagged bar round the posts
    gap = 0.0 if clean else 0.07 + 0.05 * (1 - s.drive)
    solid = m["join"] >= gap
    side = m["top"] ^ flip[m["cell"]]
    loud = word > max(0.12, 1.14 * m["mean"])
    jag = np.clip((word - 0.7 * m["mean"]) / (1.05 - 0.7 * min(0.9, m["mean"])), 0, 1)
    rail = np.where(clean, g.y > 0.86, loud & side) & ~g.post
    bar = g.post & (np.abs(g.y) < 0.12 + (0.8 if clean else 0.62) * jag * np.where(g.z < 0, 0.6, 1))
    fresh = np.clip(1.15 - ago / 2.2, 0.35, 1)  # the newest words are the whitest
    line = (rail | bar) & solid

    # --- kick: one block stamped solid right through the cube. Bass: drab feet that swell on every post and low rail
    if ear.beat and s.drive > 0.35:
        m["turn"] += 1
        k = (0, 3, 1, 4, 2)[m["turn"] % 5]
        m["stamp"][k] = 1.0
        if storm > 0.6 and s.drops > 1:
            m["stamp"][4 - k] = 1.0
    m["stamp"] *= np.exp(-beats / 0.6)
    m["bass"] += (ear.rumble - m["bass"]) * (1 - np.exp(-beats / 0.1))
    feet = (g.y < -1 + 0.6 * m["bass"] * s.drive) & g.post & (g.z > 0) | (g.y < -0.86) & (np.abs(m["local"] - 0.5) < 0.22 * m["bass"] * s.drive)
    base = feet * 0.5 * (1 - 0.4 * clean)
    rgb += base[:, None] * (c["drab"] * (1.3 - 0.3 * green) + c["acid"] * 0.12 * green)
    held = np.clip(m["stamp"] * 1.18 - 0.18, 0, 1)
    blow = held[m["wide"]] * (0.55 + 0.25 * storm) * (not clean)
    front = np.where(g.z > 0.86, 1.0, 0.6 * (storm > 0.6))
    rgb += (blow * front * solid)[:, None] * ink

    # --- snare: the scissors. Every cut between two blocks flashes
    m["cuts"] = 1.0 if ear.snap else m["cuts"] * np.exp(-beats / 0.3)
    edge = m["join"] < gap + 0.02
    rgb += (edge * max(0, 1.2 * m["cuts"] - 0.2) * (g.z > 0.86) * s.drive * 0.7 * (not clean))[:, None] * c["cut"]

    if clean:  # one hard line, all the way round, that nobody chopped
        rgb += ((np.abs(g.y) < 0.2) & g.post | (g.y > 0.93))[:, None] * c["speech"] * 0.9

    # --- the shutter: down after each deal, in from the sides before a drop
    close = np.clip(s.togo / 12, 0.24, 1) if s.togo < 12 else 1.0
    m["slit"] = 1.0 if s.since < 2 else m["slit"] + (close - m["slit"]) * (1 - np.exp(-beats / 0.5))
    shade = (np.abs(g.x) <= m["slit"] + 0.02).astype(np.float32)
    if m["shut"] < 1.5:
        y = 1.3 - 2.6 * m["shut"] / 1.5
        shade *= np.abs(g.y - y) > 0.42
        lip = (np.abs(g.y - y + 0.45) < 0.05) * 0.8
    else:
        lip = 0.0
    rgb *= (shade * s.light)[:, None]
    lit = line * (0.35 + 0.65 * fresh) * np.where(g.z > 0.86, 1.0, 0.7)
    rgb += (lit * shade * s.hero_light * alive)[:, None] * voice
    rgb += np.multiply.outer(lip * s.light * alive * np.ones(g.n), c["olive"])
    np.clip(rgb, 0, 1, out=rgb)
