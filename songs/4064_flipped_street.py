"""A West Philly street sprayed on a wall that gets flipped, turned upside down. A lime spray can goes round the
front of the cube and lays a fat grape or orange stroke with every syllable: wet and bright, then it dries, and
drips run off it. The kick bounces the wall and the snare is a burst from the can. A scratch jogs the whole
picture sideways. On the chorus the street rolls right over and lands on its head: the drips run up, and what
were rooftops hang down as gold gates and palms. The next chorus brings the old street back round.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Fresh Prince of Bel-Air", "artist": "DJ Jazzy Jeff & The Fresh Prince", "bpm": 101.16, "seconds": 175}
SWATCHES = {"lime": "#6cff00", "grape": "#8a10ff", "orange": "#ff5a00", "gold": "#ff9a00", "palm": "#00c860",
            "pink": "#ff1478"}
WALL = 256  # the wall goes round the front: up the left post, along the top, down the right, back along the floor


def stroke_plan():
    """Where each stroke goes and how long it is: fat ones with bare brick between them."""
    lengths = (20, 12, 26, 10, 16, 24, 11, 18)
    plan, at, i = [], 2, 0
    while at + lengths[i % 8] < WALL - 1:
        plan.append((at, lengths[i % 8]))
        at += lengths[i % 8] + 11
        i += 1
    return plan


def add(rgb, tone, much):
    """Add a colour, touching only the lights that are on."""
    on = np.flatnonzero(much)
    rgb[on] += np.asarray(tone, np.float32) * much[on].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (at.x, at.y, at.z))
    sides = np.stack((-x, y, x, -y))  # left, top, right, bottom
    side = sides.argmax(axis=0)
    along = np.choose(side, ((y + 1) / 2, (x + 1) / 2, (1 - y) / 2, (1 - x) / 2))
    q = ((side + np.clip(along, 0, 0.9999)) * WALL / 4).astype(np.float32)
    axis = np.abs(np.stack((x, y, z))).argmin(axis=0)
    front = np.where(z > 0.75, 1.0, np.where(axis == 2, 0.20, 0.12)).astype(np.float32)
    plan = stroke_plan()
    paint = np.zeros((WALL, 3), np.float32)
    return {"hero": Hero("voice", 250, 1400), "score": Score(fade=False), "q": q, "y": y, "x": x, "z": z, "front": front,
            "post": np.abs(x) > 0.8, "grain": at.grain, "plan": plan, "paint": paint, "wet": np.zeros(WALL, np.float32),
            "even": np.zeros(WALL, bool), "next": 0, "can": 0.0, "roll": 0.0, "goal": 0.0, "jog": 0.0, "kick": 0.0,
            "snare": 9.0, "beat": 0, "drip": 0.0, "head": 0.0, "scene": 0, "fresh": True, "jogs": 1, "gap": 9.0}


def lay(s, c, flipped):
    """One stroke on the wall, in the next colour."""
    start, long = s["plan"][s["next"] % len(s["plan"])]
    street, mansion = ("grape", "orange", "grape", "pink", "orange"), ("gold", "palm", "gold", "gold", "pink")
    n = s["next"]
    part = slice(start, start + long)
    s["paint"][part] = c[(mansion if flipped else street)[n % 5]]
    s["wet"][part] = 1.0
    s["even"][part] = n % 2 == 0
    s["next"] = n + 1
    return start + long


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, dt = m.ear, f.dt
    beats = float(dt / m.span)
    alive = min(1.0, 3 * f.energy)
    busy = float(m.drive)
    if f.discontinuity:
        s["fresh"] = True
    if s["fresh"]:  # a street that's already there, dry
        s["fresh"] = False
        for _ in s["plan"]:
            lay(s, c, m.drops % 2 == 1)
        s["wet"][:] = 0
    # The chorus turns the wall over, and each eight bars after that tips it a quarter
    if m.drop:
        s["goal"] = (np.floor(s["goal"] / 128) + 1) * 128
        s["scene"], s["snare"] = 0, 0.0
        s["wet"][s["paint"].any(axis=1)] = 1.0  # it all runs again as it goes over
    elif m.scene != s["scene"]:
        s["scene"] = m.scene
        s["goal"] += 64
    left = s["goal"] - s["roll"]
    s["roll"] += min(left, max(left * (1 - np.exp(-beats / 0.9)), 14 * beats)) if left > 0 else 0.0
    flipped = m.drops % 2 == 1
    s["head"] += ((1.0 if flipped else 0.0) - s["head"]) * (1 - np.exp(-beats / 1.0))

    s["gap"] += beats
    s["snare"] += beats
    if ear.beat or ear.kick and s["kick"] < 0.3:
        s["beat"] += 1
        s["kick"] = 1.0
    if ear.snap and s["snare"] > 0.8:
        s["snare"] = 0.0
        s["jogs"] = -s["jogs"]
        s["jog"] = s["jogs"] * (9.0 + 9.0 * busy)  # the scratch
    s["kick"] *= np.exp(-beats / 0.45)
    s["jog"] *= np.exp(-beats / 0.28)
    bounce = s["kick"] * 3.0 * (1 if s["beat"] % 2 else -1)

    # The can lays one with every syllable, or on the beat if nobody's talking
    if (h.note or ear.beat and s["gap"] > 1.5) and s["gap"] > 0.22 and alive > 0.15:
        s["gap"] = 0.0
        s["to"] = lay(s, c, flipped)
    to = s.get("to", 0.0)
    ahead = (to - s["can"]) % WALL
    s["can"] = (s["can"] + min(ahead, ahead * (1 - np.exp(-beats / 0.12)))) % WALL
    s["wet"] *= np.exp(-beats / 1.8)

    for name in ("roll", "jog", "kick", "can", "head", "drip"):
        s[name] = float(s[name])
    bounce = float(bounce)

    # The wall as it stands now
    q = (s["q"] - s["roll"] - s["jog"] - bounce) % WALL
    i = q.astype(int) % WALL
    paint, wet, even = s["paint"][i], s["wet"][i], s["even"][i]
    dry = 0.22 + 0.10 * ear.voice
    hit = s["kick"] * busy * (even == (s["beat"] % 2 == 0))
    glow = dry + 0.95 * wet + 0.75 * hit
    # On its head it's a mansion: the strokes are cut into the bars of a gate
    bars = np.where(q % 6.4 < 3.7, 1.0, 0.12)
    glow = glow * (1 + (bars - 1) * s["head"])
    rgb += paint * (glow * s["front"] * alive).astype(np.float32)[:, None]

    # Drips off the top edge, down the posts, or up them when the world's the other way up
    s["drip"] += beats * (0.16 + 0.34 * ear.rumble)
    lift = (1 - s["y"]) / 2 if s["head"] < 0.5 else (1 + s["y"]) / 2
    lane = np.where(s["x"] > 0, 0.45, 0.0) + np.where(s["z"] > 0, 0.0, 0.25)
    behind = (s["drip"] + lane - lift) % 1.0
    drip = s["post"] * np.where(behind < 0.05, 1.0, np.clip(0.55 - behind * 1.6, 0, 1))
    tone = c["orange"] + (c["gold"] - c["orange"]) * s["head"]
    add(rgb, tone, drip * (0.25 + 0.75 * ear.rumble) * (0.4 + 0.6 * busy) * s["front"] * alive)

    # Palm fronds hang at the two corners the bass shakes
    if s["head"] > 0.05:
        corner = np.maximum(1 - np.abs(s["x"]), 0) + np.maximum(1 - np.abs(s["y"]), 0)
        reach = 0.22 + 0.30 * ear.rumble
        frond = (corner < reach) & (s["y"] < 0) & ((corner * 14).astype(int) % 2 == 0)
        add(rgb, c["palm"], frond * s["head"] * s["front"] * alive * 0.9)

    # The can itself: a hard lime head in a hiss of loose paint
    where = (q - s["can"] + WALL / 2) % WALL - WALL / 2
    close = np.abs(where)
    talk = max(h.level, 0.35)
    puff = np.exp(-s["snare"] / 0.45)
    wide = 12 + 34 * puff * max(busy, 0.4)
    mist = (close < wide) & ((s["grain"] * 7 + 5.1 * s["drip"] * 3) % 1.0 < 0.30 + 0.25 * puff)
    rgb[close < 6] *= 0.1
    add(rgb, c["lime"], ((close < 4.5) * (0.7 + 0.6 * talk) + mist * (0.25 + 0.75 * puff)) * s["front"] * alive)
