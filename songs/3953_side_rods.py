"""A cheeky little tank engine, seen only by its side rods. A cherry bar lies along the left and the right
floor edge and wheels round, down on the rail and up the posts, the right one always a quarter turn behind.
Every skank on the offbeat kicks a fat puff of cream steam up one post. In a build the track tips into a hill
and the rods labour, one heave a beat. The drop is greasy rail: the rods whirl on the spot in a blur, then
they bite and the whole blue engine, tall cab and low boiler, lurches out through the front face with its
coaches behind. The second drop sends it across the cube instead, with rods on all four sides."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "thomas the skank engine", "artist": "", "bpm": 99, "seconds": 169}
SWATCHES = {"cherry": "#f0102a", "blue": "#0a48ff", "steam": "#ffe9c0", "coal": "#ff5a10"}
POSTS = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], np.float32) * 1.3


def setup(cube):
    x, y, z = np.ascontiguousarray(np.asarray(cube.xyz, np.float32).T)

    def face(mask, along):
        i = np.flatnonzero(mask)
        return i, along[i], y[i], np.where(np.abs(along[i]) > 1.12, 1.8, 0.92).astype(np.float32)

    stacks = []
    for a, b in POSTS:  # the lights near each post, for the steam
        gap = np.hypot(x - a, z - b)
        i = np.flatnonzero(gap < 0.62)
        stacks.append((i, gap[i], y[i]))
    side = np.abs(x) > 1.12
    ends = np.abs(z) > 1.12
    return {"hero": Hero("stab", 330, 1600), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "stacks": stacks, "sides": [face(side & (x > 0), z), face(side & (x < 0), z)],
            "ends": [face(ends & (z > 0), x), face(ends & (z < 0), x)],
            "low": np.flatnonzero(y < -1.1), "board": np.flatnonzero(side & (y < -1.1)),
            "clock": 0.0, "turn": -np.pi / 2, "ghost": 0.0, "hill": 0.0, "puffs": [], "chimney": 0,
            "half": False, "storm_side": 0}


def rod(part, turn, hill):
    """One bar: whole on the floor rail, two blocks when it's up the posts."""
    _, along, up, reach = part
    height = -0.52 + 0.72 * np.sin(turn) + hill * along
    slide = 0.40 * np.cos(turn)
    return block(up, height - 0.22, height + 0.22) * np.clip((reach - np.abs(along - slide)) / 0.03, 0, 1)


def put(rgb, colour, amount):
    """Add light only where there is some."""
    i = np.flatnonzero(amount > 0.004)
    rgb[i] += amount[i, None] * colour


def block(v, a, b):
    """1 between a and b, with hard ends."""
    return np.clip((v - a) / 0.03, 0, 1) * np.clip((b - v) / 0.03, 0, 1)


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    h = s["hero"]
    m = s["score"].follow(f, h)
    ear, a = m.ear, f.audio
    if f.discontinuity:
        s["puffs"].clear()
    alive = min(1.0, 4 * f.energy)
    beats = dt / m.span
    s["clock"] += beats
    if a.bpm:
        s["clock"] += ((a.beat - s["clock"] + 0.5) % 1 - 0.5) * min(1.0, 10 * dt)
    now = s["clock"]
    x, y, z = s["x"], s["y"], s["z"]
    crossing = m.drops > 0 and m.drops % 2 == 0  # the second drop goes from side to side
    since = m.since

    # The hill, and how the wheels turn
    climb = max(ear.lift, np.clip(1 - m.togo / 16, 0, 1)) if since > 16 else 0.0
    s["hill"] += (0.42 * climb - s["hill"]) * (1 - np.exp(-beats / 1.5))
    hill = s["hill"]
    slipping = since < 5
    labour = np.clip(hill / 0.3, 0, 1)
    even = -np.pi / 2 + np.pi * now
    heave = 2.6 * np.exp(-3.0 * (now % 1))  # all of the effort just after the beat
    pace = np.pi * (0.35 + 0.65 * min(1.0, m.drive + m.storm)) * (1 - labour) + 0.75 * np.pi * heave * labour
    s["turn"] += pace * beats
    if labour < 0.1 and m.drive > 0.5 and not slipping:  # down on the rail right on the beat
        s["turn"] += np.sin(even - s["turn"]) * (1 - np.exp(-beats / 0.7))
    turn = s["turn"]

    # Running boards: the dark blue floor edges the rods lie on
    rgb[s["board"]] += c["blue"] * ((0.16 + 0.14 * ear.rumble) * alive)

    # The engine and its coaches: solids that slide along the track
    track, wide = (x, z) if crossing else (z, x)
    cycle = since if since < 32 else (since - 32) % 32
    if since < 900 and m.storm > 0.3 and (since < 32 or m.scene % 2 == 0):
        roll = max(0.0, cycle - 5)
        nose = 0.35 + 0.05 * np.sin(now * 40) * (cycle < 5) + 0.16 * roll**2 if roll < 4 else 2.91 + 1.28 * (roll - 4)
        if since >= 32:
            nose = -1.5 + 1.05 * cycle
        cab, tail = nose - 1.35, nose - 1.95
        low = y < -0.10
        engine = np.maximum(block(track, cab, nose) * low, block(track, tail, cab + 0.03))
        bright = m.storm * (0.62 + 0.25 * ear.thump)
        put(rgb, c["blue"], engine * bright)
        put(rgb, c["cherry"], block(track, nose - 0.13, nose + 0.05) * (y < -0.05) * m.storm)
        coach = np.zeros_like(y)
        for k in range(4):
            end = tail - 0.35 - 1.55 * k
            if -3 < end < 3:
                coach += block(track, end - 1.2, end)
        put(rgb, c["steam"], coach * block(y, -0.72, -0.45) * 0.6 * m.storm)  # lit windows
        put(rgb, c["coal"], coach * (y < -0.85) * 0.42 * m.storm)
    rgb *= 1 - 0.25 * h.shine

    # The rods
    glow = alive * (0.75 + 0.25 * max(m.drive, m.storm))
    sides = [(s["sides"][0], 0.0), (s["sides"][1], -np.pi / 2)]
    if crossing and m.storm > 0.3:
        sides += [(s["ends"][0], -np.pi), (s["ends"][1], -1.5 * np.pi)]
    elif m.opened < 16 and not m.drops:
        sides = sides[:1]  # it sets off with one
    if slipping:
        # Too fast to see: a blur, with two pale ghosts that seem to creep backwards
        s["ghost"] -= 0.9 * beats
        for part, late in sides:
            lit = c["cherry"] * (0.60 * block(part[2], -1.36, 0.33))[:, None]
            for k in range(2):
                lit += (c["cherry"] + 0.35 * c["steam"]) * (0.7 * rod(part, s["ghost"] * np.pi + late + k * np.pi, 0))[:, None]
            rgb[part[0]] += lit
        low, grain = s["low"], s["at"].grain[s["low"]]
        put_in = low[(grain > 0.80) & (np.sin(60 * grain + 9 * now) > 0.2)]
        rgb[put_in] += c["coal"] * 0.9
    else:
        for part, late in sides:
            bar = rod(part, turn + late, hill)
            rgb[part[0]] = np.maximum(rgb[part[0]], c["cherry"] * (bar * glow)[:, None])
    rgb *= m.light

    # The skank: a fat puff on every offbeat it's heard on
    half = now % 1 >= 0.5
    chuff = half and not s["half"] and h.level > 0.30 and f.energy > 0.1
    s["half"] = half
    if m.drop:
        s["puffs"] = [[0.0, k, 1.25] for k in range(4)]
    elif chuff:
        s["puffs"] = s["puffs"][-4:] + [[0.0, s["chimney"] % 4, 1.0]]
        s["chimney"] += 1 if m.storm < 0.5 else 3
    elif h.note and not (0.35 < now % 1 < 0.75) and m.storm > 0.5:
        s["puffs"] = s["puffs"][-4:] + [[0.0, (s["chimney"] + 1) % 4, 0.55]]
    for p in s["puffs"]:
        p[0] += beats
        age, k, size = p
        rise = -1.0 + 2.5 * (1 - np.exp(-1.25 * age))
        fat = size * (0.20 + 0.20 * min(age, 1.6))
        i, gap, up = s["stacks"][k]
        d = np.minimum(np.hypot(gap, up - rise) - fat, np.hypot(gap, up - rise + 1.25 * fat) - 0.62 * fat)
        body = np.clip(0.5 - d / 0.05, 0, 1) * min(1.0, 2.6 * np.exp(-1.3 * age))
        rgb[i] = rgb[i] * (1 - 0.8 * body)[:, None] + c["steam"] * (body * m.hero_light)[:, None]
    s["puffs"] = [p for p in s["puffs"] if p[0] < 3]
