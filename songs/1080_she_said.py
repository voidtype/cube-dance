"""The voice in the car that knows a better way. One violet car drives the front of the cube at night, headlights
ahead of it and a long tail behind, past lamps that give out one by one. Each time she speaks, a big soft white
chevron slides across the front, the corner ahead lights up, and the car obeys: left, right, or straight back.

At the drop she sends it round and round the same black block. Every kick floors it, and every snare stabs a giant
chevron through the whole cube from another side. Later there are two cars, then chevrons that collide in the
middle, then holes in the road that the cars have to jump. When the drums stop, so does the road: red tail lights,
and arrows that no longer agree with each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "She Said", "artist": "Emperor", "bpm": 174, "seconds": 397}
SWATCHES = {"car": "#8a1cff", "voice": "#efeaff", "lamp": "#4a35c8", "brake": "#ff1230"}
WAYS = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # right, up, left, down


def setup(cube):
    x, y, z = cube.xyz.T / 1.35
    # Once round each square face, a side for each whole number: up the left, along the top, down, and back
    lap = np.where(np.abs(x) >= np.abs(y), np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                   np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)) % 4
    arrows = [(a * x + b * y + 0.8 * np.abs(b * x - a * y)).astype(np.float32) for a, b in WAYS]
    front = z > 0.75
    corners = np.zeros((4, cube.n), bool)  # numbered as the car meets them: top left, top right, bottom right, bottom left
    for i, (a, b) in enumerate([(-1, 1), (1, 1), (1, -1), (-1, -1)]):
        corners[i] = front & (a * x > 0.74) & (b * y > 0.74)
    lamp = np.where(np.abs(z) < 0.75, (z + 1) * 6, lap * 6)
    return {
        "hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube),
        "lap": lap, "front": front, "far": ~front & (z < -0.75), "deep": (1 - z) / 2, "arrows": arrows, "corners": corners,
        "lamp": lamp % 1, "works": cube.rng.random(60)[np.floor(lamp).astype(int) + 24 * (z < -0.75) + 24 * (np.abs(z) < 0.75)],
        "hole": np.floor(lap * 4).astype(int), "place": 0.0, "way": 1, "turn": False,
        "kick": 9.0, "snare": 9.0, "kicks": 0, "snares": 0, "stabs": [], "arrived": 999.0, "word": 0, "driven": 0.0,
        "open": 0.0, "stop": 0.0, "held": 0.0,
    }


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        q.update(kick=9.0, snare=9.0, arrived=999.0, stabs=[], driven=0.0, stop=0.0, held=0.0)
    for name in ("kick", "snare", "arrived"):
        q[name] += beats
    if s.drop:
        q["arrived"], q["way"] = 0.0, 1
        q["stabs"] = [[0.0, 0, 1.0, 1.6], [0.0, 2, 1.0, 1.6]]  # from both sides at once
    alive = min(1.0, 3 * f.energy)
    # After a stop she keeps it in the side streets until the next drop, or until the drums have run a while
    if q["stop"] > 8:
        q["held"] = 96.0
    q["held"] = 0.0 if s.drop else max(0.0, q["held"] - beats * (drive > 0.8))
    full = drive if s.drops and not q["held"] else 0.0  # the block
    q["open"] += (full - q["open"]) * (1 - np.exp(-beats / (0.3 if full > q["open"] else 3)))
    block = q["open"]
    scene = int(q["arrived"] // 32) % 4
    hold = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    q["driven"] = min(1.0, q["driven"] + beats / 240)
    q["stop"] = q["stop"] + beats if s.drops and drive < 0.4 else 0.0

    kick = snare = False
    if drive > 0.3:
        if ear.kick and q["kick"] > 0.8 or ear.beat and q["kick"] > 2.4:
            kick, q["kick"], q["kicks"] = True, 0.0, q["kicks"] + 1
        elif (ear.snap and q["snare"] > 1.4 or ear.beat and q["snare"] > 2.4) and q["kick"] > 0.4:
            snare, q["snare"], q["snares"] = True, 0.0, q["snares"] + 1
    thump, crack = np.exp(-q["kick"] / 0.5) * drive, np.exp(-q["snare"] / 0.45) * drive

    # --- she speaks, and it does as it's told at the next corner
    if h.note and (block < 0.5 or q["snare"] > 0.6) and (not q["stabs"] or q["stabs"][-1][0] > 0.7):
        q["word"] += 1
        q["turn"] = q["word"] % 3 == 0
        way = (q["word"] * 3 + q["word"] // 4) % 4
        q["stabs"] = q["stabs"][-3:] + [[0.0, way, 0.75, 3.0 if block < 0.5 else 1.6]]
    if snare and block > 0.3:
        n = q["snares"]
        new = [[0.0, n % 4, 1.0, 1.25]]
        if scene >= 2 or s.drops >= 2:  # two that meet head on
            new.append([0.0, (n + 2) % 4, 1.0, 1.25])
        q["stabs"] = q["stabs"][-2:] + new
    elif snare and not q["held"]:
        q["stabs"] = q["stabs"][-2:] + [[0.0, q["snares"] % 2 * 2, 0.7, 2.0]]

    # --- the car
    speed = 0.22 + 0.25 * q["driven"] + 0.10 * drive
    speed = speed * (1 - block) + block * (0.45 + 1.5 * thump)
    if q["stop"] > 2:
        speed *= max(0.12, 1 - q["stop"] / 12)
    before = q["place"]
    q["place"] = (before + q["way"] * speed * beats * (0.4 + 0.6 * alive)) % 4
    if int(before) != int(q["place"]) and q["turn"] and block < 0.5:
        q["way"], q["turn"] = -q["way"], False
    if kick and block > 0.5 and q["kicks"] % 16 == 0:
        q["way"] = -q["way"]
    cars = (1 if scene == 0 and s.drops < 2 else 2) if block > 0.3 else 1
    gap = 4 / cars
    behind = (q["way"] * (q["place"] - q["lap"])) % gap  # sides of the square since a car went by
    ahead = gap - behind
    length = 0.40 + 0.15 * block + 0.35 * block * thump
    body = (behind < length) * 1.0
    tail = np.clip(1 - (behind - length) / (0.7 + 0.5 * block), 0, 1) ** 1.5 * (behind >= length) * 0.55
    beam = np.clip(1 - ahead / (0.28 + 0.15 * thump), 0, 1) * (ahead < behind + 9)

    # --- the road: lamps, a few less each bar, and in the third scene the road has holes in it
    lit = 0.95 - 0.55 * q["driven"] * (1 - block) - 0.6 * (1 - hold)
    duty = 0.25 - 0.08 * q["driven"] * (1 - block)
    road = (q["lamp"] < duty) * (q["works"] < lit)
    shine = (0.30 + 0.75 * thump * (q["snares"] % 2 == (q["works"] > 0.5))) * (1 - 0.35 * block * q["front"])
    if block > 0.3 and scene == 2:
        hole = (q["hole"] + q["kicks"]) % 4 == 0
        road = road * ~hole
        body, tail = body * ~hole, tail * ~hole
    fading = 1.0 if q["stop"] < 2 else max(0.45, 1 - q["stop"] / 16)
    rgb += c["lamp"] * (road * shine * alive * fading * (0.4 + 0.6 * hold))[:, None]
    # the bass shakes the walls of the block, behind the car
    if block > 0.02:
        wall = ((q["lap"] * 2 + 0.5 * q["place"]) % 1 < 0.38) * q["far"] * ear.rumble * block * hold
        rgb += c["car"] * (wall * 0.7)[:, None]

    # --- her chevrons, sliding across the front, or through the whole cube when the drums play
    for one in q["stabs"]:
        one[0] += beats / one[3]
    q["stabs"] = [one for one in q["stabs"] if one[0] < 1.25]
    chevrons, ghost = np.zeros(len(road), np.float32), np.zeros(len(road), np.float32)
    for age, way, strong, _ in q["stabs"]:
        lag = 0.0 if block < 0.3 else 0.5 * q["deep"]
        at = q["arrows"][way] - (-1.1 + 3.1 * age) + lag
        wide = 0.11 + 0.05 * block
        mark = np.clip((wide - np.abs(at)) * 25, 0, 1)
        reach = q["front"] if block < 0.3 else 0.35 + 0.65 * q["front"]
        ghost = np.maximum(ghost, np.clip((wide - np.abs(at + 0.5)) * 25, 0, 1) * strong * (reach if s.drops >= 2 else q["front"]))
        chevrons = np.maximum(chevrons, mark * reach * strong * min(1.0, 4 * (1.25 - age)))
    if q["stop"] > 4:  # lost: small arrows that disagree
        n = int(q["stop"] // 4)
        mark = (np.abs(q["arrows"][n * 3 % 4] - 0.55) < 0.12) | (np.abs(q["arrows"][(n * 3 + 2) % 4] - 0.55) < 0.12)
        chevrons = np.maximum(chevrons, mark * q["front"] * 0.35 * (1 - q["stop"] % 4 / 5))
    chevrons *= hold
    rgb += c["car"] * (ghost * hold * alive * 0.55)[:, None]  # each one drags a violet echo

    # the corner ahead of the car lights up before it gets there
    near = q["place"] % 1 if q["way"] > 0 else 1 - q["place"] % 1
    corner = q["corners"][int(q["place"]) % 4 if q["way"] > 0 else (int(q["place"]) - 1) % 4]
    sign = corner * np.clip(near * 2 - 0.9, 0, 1) * (0.7 * (1 - block) + 0.35) * hold

    drives = np.minimum(1.2, body * (0.85 + 0.35 * thump) * (0.65 if q["held"] else 1.0) + tail) * q["front"] * alive
    room = 1 - np.clip(1.1 * chevrons, 0, 0.9)
    rgb *= (room * (1 - 0.7 * q["front"] * np.clip(body + tail, 0, 1)))[:, None]
    red = min(1.0, q["stop"] / 3) * (0.6 + 0.4 * np.cos(np.pi * q["stop"])) if q["stop"] else 0.0
    rgb += (c["car"] * (1 - red) + c["brake"] * red) * (drives * room)[:, None]
    rgb += c["voice"] * (beam * q["front"] * 0.6 * alive * hold * (1 - red))[:, None]
    if s.drops >= 2 and block > 0.3 and scene % 2:
        ink = c["voice"] * (1 - 0.85 * crack) + c["brake"] * 0.85 * crack
    else:
        ink = c["voice"]
    rgb *= s.light
    rgb += ink * (np.maximum(chevrons, sign) * alive * (s.hero_light if s.togo < 8 else 1.0))[:, None]
