"""A sun patch on a floorboard. The room is cool lilac and its shutters are closed: thin slats up the posts.
One butter-yellow square slides slowly along the floor in front, and a small ginger cat, a dot with a dark tabby
stripe, keeps shuffling after it to stay warm. The singer makes the cat longer. As the beat fills in, the slats
clap on the snare, left shutter then right. At the drop the shutters fly back: the lilac runs off to the
sides, the sun fills the whole floor and climbs the posts in slanting bars that jump with every kick, and
the cat rolls over, stretches along an edge and strolls right round the front of the room, tail last. The
second time the sun comes in from the other side, low and peach, and there are two cats.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Good to Me", "artist": "Brookes Brothers/Majesty", "bpm": 174, "seconds": 179}
SWATCHES = {"butter": "#ffc928", "ginger": "#ff4a00", "lilac": "#7a48ff", "peach": "#ff8a5c", "stripe": "#3a0a00"}


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.72
    # How far round the front of the room each light is, 0 to 4: floor, right post, roof, left post
    low, high = y < -np.abs(x), y > np.abs(x)
    walk = np.where(low, (x + 1) / 2, np.where(high, 2 + (1 - x) / 2, np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)))
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "x": x, "y": y, "z": z, "front": front,
            "walk": (np.clip(walk, 0, 4) % 4).astype(np.float32), "cat": 0.3, "sun": 0.0, "long": 0.12, "jump": 0.0,
            "clap": np.zeros(2), "side": 0, "slant": 0.0, "open": 0.0, "paw": 0.0, "bounce": 0.0,
            "floor": y < -0.72, "post": np.abs(x) > 0.72, "plank": np.floor((z + 1) * 3.5).astype(int) % 2}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["open"], st["jump"], st["bounce"] = 0.0, 0.0, 0.0
        st["clap"][:] = 0
    x, y, z = st["x"], st["y"], st["z"]
    alive = min(1.0, 3 * f.energy)
    second = s.drops >= 2
    day = c["peach"] * 0.5 + c["butter"] * 0.5 if second else c["butter"]
    way = -1.0 if second else 1.0

    # --- timing ------------------------------------------------------------------------
    playing = s.drops > 0 and s.drive > 0.45 and s.togo > 8
    st["open"] += (float(playing) - st["open"]) * (1 - np.exp(-beats / (0.35 if playing else 2.0)))
    if s.drop:
        st["open"], st["jump"] = 0.75, 1.0
    wide = st["open"]
    tense = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    if ear.beat and s.drive > 0.4:
        st["jump"] = 1.0
        st["bounce"] = 1.0 - st["bounce"] if st["bounce"] in (0.0, 1.0) else 0.0
    if ear.snap and s.drive > 0.4:
        st["side"] ^= 1
        st["clap"][st["side"]] = 1.0
    st["jump"] *= np.exp(-beats / 0.55)
    st["clap"] *= np.exp(-beats / 0.8)
    st["sun"] += beats / 32
    st["slant"] += beats * (0.05 + 0.10 * wide)

    # --- the shutters: lilac slats, closed ------------------------------------------------
    closed = 1 - wide
    hit = np.where(x > 0, st["clap"][1], st["clap"][0]).astype(np.float32)
    slat = ((y + 1) * 5.5) % 1.0 < 0.22 + 0.55 * hit * (0.4 + 0.6 * s.drive)
    wall = st["post"] & (y > -0.72)
    away = np.clip((-z + 1.15 - 2.3 * wide) * 6, 0, 1)  # open, they fold round to the back
    rgb += c["lilac"] * (slat * wall * np.maximum(away * (0.28 + 0.55 * hit), wide * hit * 0.9) * tense)[:, None]
    # The roof beam is the pelmet: the snare runs out along it from the middle
    clap = float(st["clap"].max())
    if s.drive > 0.3:
        shut = np.clip((clap * 1.15 - 0.1 - np.abs(x)) * 14, 0, 1) * (y > 0.72) * (z > 0.5)
        rgb += c["lilac"] * (shut * 0.75 * tense)[:, None]

    # --- the sun --------------------------------------------------------------------------
    middle = 0.62 * np.sin(2 * np.pi * st["sun"])
    half = 0.30 + 0.14 * st["jump"] * s.drive
    patch = np.maximum(np.abs(x - middle), np.abs(z - 0.75) * 0.8)
    square = np.clip((half * tense - patch) * 16, 0, 1) * st["floor"]
    rgb += day * (square * (0.75 + 0.25 * st["jump"]) * closed)[:, None]
    if wide > 0.02:
        # Boards of light on the floor. The bass takes them turn about.
        board = 0.40 + 0.30 * (st["plank"] == int(ear.beats % 2)) * ear.rumble + 0.25 * st["jump"]
        reach = np.clip((2.4 * wide - np.abs(x - middle)) * 6, 0, 1)
        rgb += day * (st["floor"] * board * reach * wide)[:, None]
        # Slanting bars climb the posts and jump on the kick
        climb = -0.75 + (0.45 + 1.30 * st["jump"]) * wide
        bars = (y * 2.6 + way * x * 0.8 - 0.9 * z - st["slant"] * 4) % 1.0 < 0.52
        up = np.clip((climb - y) * 12, 0, 1) * wall
        rgb += day * (bars * up * (0.6 + 0.4 * st["jump"]) * (0.45 + 0.55 * (z > 0)))[:, None]

    rgb *= s.light

    # --- the cat, on top. It always goes where it's warm ---------------------------------------
    st["long"] += ((0.13 + 0.10 * h.level + wide * (0.42 + 0.55 * h.level)) - st["long"]) * (1 - np.exp(-beats / 0.6))
    warm = (middle + 1) / 2
    if ear.beat:
        st["paw"] = 1.0  # it goes in shuffles, one a beat
    st["paw"] *= np.exp(-beats / 0.35)
    if wide > 0.3:
        st["cat"] += way * beats * (0.05 + 0.32 * st["paw"])
    else:
        gap = (warm - st["cat"] + 2) % 4 - 2
        st["cat"] += float(np.clip(gap, -0.3, 0.3)) * beats * (0.15 + 0.9 * st["paw"])
    st["cat"] %= 4
    fur = np.zeros(g.n, np.float32)
    stripes = np.zeros(g.n, np.float32)
    for k in range(2 if second and wide > 0.3 else 1):
        off = ((st["walk"] - st["cat"] - 2 * k + 2) % 4 - 2) * way
        size = st["long"]
        lit = np.clip((size / 2 - np.abs(off)) * 30, 0, 1) * st["front"]
        fur = np.maximum(fur, lit)
        head = off > size / 2 - 0.13
        stripes = np.maximum(stripes, lit * ((off * 9 - 0.6 * h.level) % 1.0 < 0.30) * ~head)
    rgb *= (1 - fur)[:, None]
    show = max(s.hero_light, 0.0) * (0.75 + 0.35 * h.level)
    rgb += c["ginger"] * (fur * (1 - stripes) * show)[:, None] + c["stripe"] * (stripes * 0.5 * show)[:, None]
    rgb *= alive
