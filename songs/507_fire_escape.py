"""Fire escapes on a hot Harlem block. Salmon brick light runs down the walls in a zigzag with a black
staircase cut out of its middle, dropping one flight a beat. Sharp-suited cream blocks come down the two
front posts a landing at a time, one side then the other, on every horn stab. The kick lights the street,
the snare lights the cornice in cool teal. For the dare the wall narrows and everybody freezes. Then the
ladder drops down the posts, rung by rung, clangs, and the gang is out on a gold street.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Uptown Funk (feat. Bruno Mars)", "artist": "Mark Ronson, Bruno Mars", "bpm": 115, "seconds": 269}
SWATCHES = {"brick": "#ff5a45", "rust": "#c22a2a", "suit": "#fff1d2", "gold": "#ffae12", "teal": "#19b6b0"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)  # which way this edge runs
    flat = np.where(axis == 2, z, x)  # sideways on whichever wall it is
    front = (z > 0.75) & (axis != 2)
    along = np.where(axis == 0, x, np.where(axis == 1, y, z))
    course = along * 2.6 + 0.5 * (axis == 1)
    tone = cube.rng.random(64).astype(np.float32)[(np.floor(course).astype(int) * 7 + at.edge * 5) % 64]
    # Down the fire escape: half the roof, four landings of a post, half the street
    way = np.where(axis == 1, 1 + 2 * (1 - y), np.where(y > 0, np.abs(x), 6 - np.abs(x)))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "y": y, "flat": flat, "front": front, "axis": axis,
            "left": x < 0, "way": way.astype(np.float32), "tone": tone, "ax": np.abs(x), "z": z,
            "brick": (course % 1.0 > 0.08).astype(np.float32), "post": axis == 1,
            "stairs": 0.0, "to": 0.0, "gang": np.array([0.0, 1.0]), "goal": np.array([0.0, 1.0]),
            "turn": 0, "moved": 9.0, "kick": 0.0, "snap": 0.0, "rung": 0.0, "rung_to": 0.0, "hit": 0.0}


def zigzag(v):
    return 1 - 4 * np.abs(v % 1.0 - 0.5)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, y = s.ear, q["y"]
    beats = f.dt / s.span
    if f.discontinuity:
        q["goal"] = np.round(q["gang"])
    alive = min(1.0, 3 * f.energy)
    dare = s.togo < 8                    # the build: the wall closes up
    frozen = s.togo < 4 or s.drive < 0.15 and s.drops > 0
    squeeze = float(np.clip(s.togo / 8, 0.12, 1)) if dare else 1.0
    party = max(s.storm, 0.75 * s.drive * (s.drops > 0)) * squeeze
    scene = s.scene % 4 if s.drops else 0

    # What each drum does
    if ear.kick and s.drive > 0.1:
        q["kick"] = 1.0
    if ear.snap and s.drive > 0.1 and q["snap"] < 0.35:
        q["snap"] = 1.0
    q["kick"] *= np.exp(-beats / 0.45)
    q["snap"] *= np.exp(-beats / 0.40)
    if ear.beat and not frozen:
        q["to"] += 0.125                 # one flight is half a zigzag
        q["rung_to"] += 0.5
    q["stairs"] += (q["to"] - q["stairs"]) * (1 - np.exp(-beats / 0.16))
    q["rung"] += (q["rung_to"] - q["rung"]) * (1 - np.exp(-beats / 0.10))

    # The wall: brick light with a black staircase through it
    fall = y * 0.72 + q["stairs"]
    gap = np.abs(q["flat"] - zigzag(fall))
    if scene == 1 or scene == 3:         # two staircases crossing
        gap = np.minimum(gap, np.abs(q["flat"] + zigzag(fall)) + 0.06)
    wide = (0.44 - 0.16 * party + 0.08 * ear.rumble) * (0.35 + 0.65 * squeeze)
    wall = (gap < wide) & (gap > 0.13)
    if party > 0.5:                      # the ladders take over the posts and the back goes dark
        wall &= ~q["post"] & (q["z"] > -0.7)
    elif s.drive > 0.5:
        wall &= q["z"] > -0.7
    bright = (0.58 + 0.22 * ear.rumble + 0.20 * q["kick"]) * alive * squeeze
    tone = q["tone"][:, None]
    rgb += (c["rust"] * (1 - tone) + c["brick"] * tone) * (wall * q["brick"] * bright * (0.6 + 0.4 * q["tone"]))[:, None]

    # Kick: the street, and light splashing up the feet of the posts. Snare: the cornice.
    on = min(1.0, 0.45 + 0.55 * s.drive) * alive * squeeze
    street = (y < -0.8) | (q["post"] & (y < -0.95 + 0.75 * q["kick"]))
    rgb += c["gold"] * (street * (q["kick"] > 0.3) * q["kick"] * on * (0.55 + 0.35 * party))[:, None]
    roof = (y > 0.8) & (q["ax"] > 1 - 1.1 * q["snap"] ** 0.5)
    rgb += c["teal"] * (roof * (q["snap"] > 0.3) * q["snap"] * on * 0.95)[:, None]

    # The drop: ladders on the posts, then the street in gold
    if s.drops and party > 0.05:
        end = 1.15 - 2.3 * min(1.0, s.since / 0.9) ** 2
        rungs = (y * 3.0 + q["rung"]) % 1.0 < 0.42
        if scene in (0, 2):
            ladder = q["post"] & rungs & (y > end)
            if scene == 2:               # one pair of posts, then the other, a bar each
                pair = q["left"] == (q["z"] > 0)
                ladder &= pair == (ear.beats // 4 % 2 == 0)
        else:                            # it's lying in the street now, and its rungs run outwards
            ladder = (q["axis"] != 1) & ((np.abs(q["flat"]) * 3 - q["rung"]) % 1.0 < 0.45) & (y < 0)
        rgb += c["gold"] * (ladder * party * (0.55 + 0.45 * q["kick"]))[:, None]
        if s.since < 1.2:
            rgb += c["suit"] * ((np.abs(y - end) < 0.12) * 1.0)[:, None]
        clang = np.exp(-max(0.0, s.since - 0.9) / 5) * (s.since > 0.85)
        rgb += c["gold"] * ((y < -0.8) * clang * 0.9 * s.storm)[:, None]
    rgb *= s.light

    # The gang: a landing on each stab, left and right in turn
    q["moved"] += beats
    if h.note and q["moved"] > 0.42 and not frozen:
        q["moved"] = 0.0
        q["goal"][q["turn"] % 2] += 1
        q["turn"] += 1
        q["hit"] = 1.0
    q["hit"] *= np.exp(-beats / 0.5)
    q["gang"] += (q["goal"] - q["gang"]) * (1 - np.exp(-beats / 0.11))
    apart = 3.0
    where = np.where(q["left"], q["gang"][0], q["gang"][1])
    off = np.abs((q["way"] - where + apart / 2) % apart - apart / 2)
    walls = q["front"]
    size = 0.27 + 0.08 * q["hit"]
    rgb *= (1 - 0.92 * (walls & (off < size + 0.17)))[:, None]
    rgb += c["suit"] * (walls * (off < size) * (0.62 + 0.38 * max(h.level, q["hit"])) * alive * s.hero_light)[:, None]
