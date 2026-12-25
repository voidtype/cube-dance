"""A bank heist in black and white stripes.

Casing the joint: one torch beam feels its way round a dark frame, then a red laser shoots along a
single edge, at first once a bar, by the end on every beat. Every syllable of the voice, the hero, grabs a gold
bar: a solid block that jumps to another edge. The first drop slams down a pair of solid white dice in opposite
corners; a beat later convict stripes are cut into them and they tumble once a beat, with as many corners red as
they show. Then the dice are shadows cut out of the laser grid. When the beat thins it's the laser maze: tilted
red sheets sweep the dark, white where they cross, and two striped burglars tiptoe a step a beat between them.
The breakdown is the vault: two steel hands click round like a combination lock, against each other, and each
number that's found stays lit. The second drop blows the door off: a white sheet tumbles through the cube from
front to back, and out come two striped cars, one on the top rail with a red and a blue light on its tail, its twin
fleeing the other way along the floor. Later a blue searchlight from above hunts for a red roadblock, white
where it finds it. In the outro one car is left, and an alarm nobody answers.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, cone, inside, skin, slab, turned

API = 1
SONG = {"title": "Bandit - Club Mix", "artist": "Don Toliver/ACRAZE", "bpm": 130.0, "seconds": 167}
SWATCHES = {"bone": "#fff4e2", "laser": "#ff0a12", "gold": "#ffa000", "steel": "#5fb4c8", "blue": "#0a35ff"}
KNOBS = {"gold": Knob(1.0, 0, 1.4), "lasers": Knob(1.0, 0, 1.4)}
PADS = {"alarm": Pad("fire", "laser")}
DIE, REACH = 0.80, 1.46                       # half a side, and how far out it sits: its skin wraps the frame
FACES = (5, 3, 6, 1, 4, 2)                    # what it shows, roll by roll
TURN = (0, 2, 1, 0, 1, 2, 0, 1)               # which way it goes: 0 x, 1 y, 2 z
BEAMS = (3, 10, 6, 1, 8, 4, 11, 7, 0, 5, 9, 2)


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Distance round the top rail, 0 to 1, with square corners
    side = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [z, -x, -z, x])
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    return {"run": np.take_along_axis(np.asarray(cube.xyz, np.float32), axis[:, None], 1)[:, 0],
            "axis": axis, "hero": Hero("voice", 280, 1100), "score": Score(), "at": at,
            "xyz": np.asarray(cube.xyz, np.float32), "lap": (side + (along + 1) / 2) / 4 % 1,
            "rail": (at.y > 0.74) & ~at.post, "road": (at.y < -0.74) & ~at.post, "angle": np.arctan2(at.y, at.x) / (2 * np.pi) % 1,
            "beats": 0.0, "bars": [], "edge": 2, "beams": [], "nbeam": 0,
            "cell": np.array([-1, 1, -1]), "way": np.array([0, -1, 0]), "roll": 9.0, "rolls": 0,
            "car": 0.0, "dial": 0.0, "dial_to": 0.0, "clicks": 0, "shock": 9.0, "rung": False, "act": 0.0, "vault": 0.0,
            "party": False, "heard": 0, "numbers": [], "tick": 0.0, "maze": 0.0, "crew": Walkers(cube, 2), "step": 0.0}


def smooth(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


def tumble(st, sign=1):
    """Metres to a die, and its own coordinates, part way through a roll. Its twin is opposite, sign -1."""
    cell, way = sign * st["cell"], sign * st["way"]
    p = smooth(st["roll"] / 0.5)
    k = int(np.flatnonzero(way)[0])
    m = (k + 1) % 3 if k != 0 else 1          # the other axis of the turn
    centre = cell * (REACH - DIE) - way * (2 * (REACH - DIE)) * (1 - p)
    centre = centre - np.eye(3)[m] * cell[m] * 0.25 * np.sin(np.pi * p)
    turn = -(1 - p) * np.pi / 2 * way[k]
    q = st["xyz"] - centre.astype(np.float32)
    a, b = np.float32(np.cos(turn)), np.float32(np.sin(turn))
    out = q.copy()
    out[:, k], out[:, m] = a * q[:, k] + b * q[:, m], a * q[:, m] - b * q[:, k]
    return box(out, DIE, DIE, DIE), out


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st["bars"].clear(), st["beams"].clear(), st["numbers"].clear()
        st.update(roll=9.0, shock=9.0, act=0.0, vault=0.0, maze=0.0, heard=0, party=False)
    alive = min(1.0, 4 * f.energy)
    st["beats"] += db
    st["roll"] += db
    st["shock"] += db
    now = st["beats"]
    if s.drop:
        st["shock"], st["rung"] = 0.0, False
    if f.pad["alarm"].pressed:                # by hand it answers at once, whatever is playing
        st["shock"], st["rung"] = 1.0, True
    st["heard"] += ear.beat
    st["party"] = party = s.since < 24 or s.storm > (0.45 if st["party"] else 0.7)
    getaway = s.drops > 0 and s.drops % 2 == 0
    calm = s.calm > (24 if getaway else 5) and ear.drive < 0.2   # the beat has really gone, not just thinned
    maze = s.drops > 0 and not (party or calm or getaway)
    for name, on, slow in (("act", party, 0.4), ("vault", calm, 1.5 if calm else 0.2), ("maze", maze, 0.5)):
        st[name] += (on - st[name]) * (1 - np.exp(-db / slow))
    act, vault = st["act"], st["vault"]
    duck = 1 - 0.45 * h.shine
    grid = party and (s.scene % 2 == 1)

    def add(mask, colour, power):
        if power > 0.004:
            on = np.flatnonzero(mask)             # most lights are off, so only touch the lit ones
            rgb[on] += np.float32(power) * colour if mask.dtype == bool else (mask[on] * power)[:, None] * colour

    # --- casing the joint: a torch, then a laser along one edge for each kick
    quiet = (1 - act) * (1 - vault) * (1 - st["maze"]) * alive
    if quiet > 0.01 and not getaway:
        look = turned(xyz, yaw=now * 0.23, pitch=1.35 + 0.65 * np.sin(now * 0.31))
        add(inside(cone(look, 0.30), 0.03), c["bone"], 0.8 * quiet * duck)
    every = 4 if st["heard"] < 24 else 2 if st["heard"] < 44 else 1   # the alarm gets nervous
    if getaway:
        every = 2                             # still ringing behind the last car
    if ear.beat and (s.drops == 0 or getaway) and s.calm < 5 and not party and st["heard"] % every == 0:
        st["nbeam"] += 1
        st["beams"].append([BEAMS[st["nbeam"] % 12], 0.0, st["nbeam"] % 2 * 2 - 1])
        del st["beams"][:-4]
    for b in st["beams"]:
        b[1] += db
        run = st["run"] * b[2]
        # shoots out in a third of a beat, holds, then lets go from the tail
        head, tail = -1.35 + 2.7 * b[1] / 0.33, -1.35 + 2.7 * (b[1] - 2.6) / 0.4
        add((g.edge == b[0]) & (run < head) & (run > tail), c["laser"],
            0.95 * f.knob["lasers"] * alive * (1 - vault) * (1 - act) * duck)
    st["beams"] = [b for b in st["beams"] if b[1] < 3.1]

    # --- the laser maze: tilted sheets sweep the dark, white where they cross. Two burglars tiptoe through
    if ear.beat:
        st["step"] = 0.5
    move = st["step"] * (1 - np.exp(-db / 0.12))
    st["step"] -= move
    if st["maze"] > 0.01:
        st["crew"].move(move)
        power, thick = st["maze"] * alive, 0.10 + 0.05 * ear.thump
        sheets = [slab(turned(xyz, now * 0.06, 0.35, 1.15, (1.25 * np.sin(now * np.pi / 8), 0, 0)), thick),
                  slab(turned(xyz, 1.0 - now * 0.05, 0.75, 0.0, (0, 1.1 * np.sin(now * np.pi / 12), 0)), thick)]
        if s.scene >= 3:                      # one more to dodge
            sheets.append(slab(turned(xyz, 0.4, 1.2, 0.3, (0, 0, 1.25 * np.cos(now * np.pi / 6))), thick))
        hits = sum((d < 0).astype(np.float32) for d in sheets)
        add(hits == 1, c["laser"], power * f.knob["lasers"] * (0.4 + 0.6 * duck))
        add(hits > 1, c["bone"], power)
        crew = st["crew"].light(0.42).max(axis=1) > 0.35
        add(crew & (hits == 0) & ((np.abs(st["run"]) / 0.17 % 1) < 0.6), c["bone"], power * 0.9)

    # --- the vault: two hands of a combination lock click round against each other, front and back
    st["tick"] = 0.0 if ear.beat else st["tick"] + db
    half = calm and s.calm > 36 and st["tick"] - db < 0.5 <= st["tick"]   # twice as fast once it's warm
    if ear.beat or half or calm and st["tick"] > 1.2:
        st["tick"] = 0.0 if st["tick"] > 1.2 else st["tick"]
        st["clicks"] += 1
        turn = 1 if st["clicks"] % 11 < 7 else -1    # seven on, four back
        if calm and st["clicks"] % 11 in (0, 7):    # that number's right: it stays lit
            st["numbers"].append(st["dial_to"] % 1)
            del st["numbers"][:-5]
        st["dial_to"] += turn / 12
    st["dial"] += (st["dial_to"] - st["dial"]) * (1 - np.exp(-db / 0.09))
    if vault > 0.01:
        front = g.z > 0
        hand = np.where(front, st["dial"], 0.5 - st["dial"])
        off = np.abs((st["angle"] - hand + 0.5) % 1 - 0.5)
        add(off < 0.05, c["steel"], 1.1 * vault * (0.5 + 0.5 * duck) * max(alive, 0.3))
        for number in st["numbers"]:
            off = np.abs((st["angle"] - number + 0.5) % 1 - 0.5)
            add((off < 0.012) & front, c["bone"], 0.8 * vault * max(alive, 0.3))
    elif not calm:
        st["numbers"].clear()

    # --- the die
    if ear.beat and act > 0.3 and st["roll"] > 0.7 and s.since > 0.6:
        k = TURN[st["rolls"] % 8]
        st["rolls"] += 1
        way = np.zeros(3, int)
        way[k] = -st["cell"][k]
        st["cell"] = st["cell"] + 2 * way
        st["way"], st["roll"] = way, 0.0
    if act > 0.01 and not getaway:
        d, q = tumble(st)
        d2, q2 = tumble(st, -1)
        if grid:                              # its shadow, cut out of the laser grid
            slide = 0.45 * np.sin(now * np.pi / 8)
            lines = np.abs((xyz + slide) / 0.87 % 1 - 0.5).astype(np.float32)
            own = np.take_along_axis(lines, st["axis"][:, None], 1)[:, 0] > 0.34
            add(own & (d > 0) & (d2 > 0) & ~g.corner, c["laser"], 0.8 * act * f.knob["lasers"] * alive * duck)
            add(np.minimum(np.abs(d), np.abs(d2)) < 0.11, c["bone"], act * alive)
        else:
            slam = 0.25 if s.since < 0.95 else 0.0    # bigger as they hit the table
            for far, own in ((d, q), (d2, q2)):
                stripes = (s.since < 0.95) | ((own.sum(axis=1) / 0.56 % 1) < 0.6)
                add(inside(far - slam) * stripes, c["bone"], (1.0 if s.since < 2 else act) * alive * (0.6 + 0.4 * duck))
        landed = st["roll"] - 0.45
        if landed > 0 and s.since > 0.95:                        # as many corners as the die shows
            n = FACES[st["rolls"] % 6]
            order = (g.near * 3 + st["rolls"]) % 8
            add((order < n) & (g.gaps.min(axis=1) < 0.20), c["laser"], 1.3 * np.exp(-landed / 0.6) * act * alive * duck)

    # --- the getaway
    if getaway and s.since < 2:               # the door is blown off and tumbles through to the back
        p = min(max((s.since - 0.8) / 1.0, 0.0), 1.0)
        door = turned(xyz, pitch=np.pi / 2 + np.pi * p, at=(0, 0, 1.12 * (1 - 2 * p)))
        add(slab(door, 0.24) < 0, c["bone"], 1.0)
    elif getaway and vault < 0.9:
        pace = 0.25 if party else 0.0625
        st["car"] += db * pace * (1 + 0.5 * np.cos(np.pi * min(f.audio.beat, 1.0))) if not f.freeze else 0
        go = (1 - vault) * alive * (0.6 + 0.4 * duck)
        behind = (st["car"] - st["lap"]) % 1  # 0 at the bumper, growing back along the rail
        rail = st["rail"]
        alone = s.calm > 5 and ear.drive < 0.2    # lights out: only the tail is left to see
        car = behind < (0.30 if party else 0.0 if alone else 0.22)
        add(rail & car & ((behind / 0.045 % 1) < 0.58), c["bone"], go)
        if party or alone:
            blink = int(now * 2) % 2
            add(rail & (behind > 0.30) & (behind < 0.37), c["laser"], go * (1.0 if blink else 0.45))
            add(rail & (behind > 0.40) & (behind < 0.47), c["blue"], go * (0.45 if blink else 1.0))
        if party:
            # headlights sweep down each post as the car takes the corner
            corner = ((np.round(st["lap"] * 4)) / 4) % 1
            gone = (st["car"] - corner) % 1 / 0.25
            fall = 1 - 1.5 * gone
            band = g.post & (gone < 1) & (g.up > fall) & (g.up < fall + 0.5)
            add(band, c["bone"], 0.9 * go)
            # the other half of the crew goes the opposite way along the floor
            other = (st["lap"] + st["car"] + 0.75) % 1   # in front when the first is behind
            add(st["road"] & (other < 0.30) & ((other / 0.045 % 1) < 0.58), c["bone"], go)
            if grid:                          # a searchlight hunts for the red roadblock, white where it finds it
                d, _ = tumble(st)
                block = (np.abs(d) < 0.12) & ~rail
                beam = cone(turned(xyz, now * np.pi / 8, np.pi - 0.62, 0.0, (0, 1.9, 0)), 0.36) < 0
                add(block & ~beam, c["laser"], go)
                add(beam & ~block & ~rail & ~st["road"], c["blue"], go)
                add(beam & block, c["bone"], go)

    # --- the alarm: one hard red shell bursts out from where the die lands
    if 1 <= st["shock"] < 3 and (st["rung"] or not getaway):
        d = ball(xyz - (st["cell"] * 1.3).astype(np.float32), 1.7 * st["shock"] - 1.0)
        add(np.abs(d) < 0.16, c["laser"], 1.1 * (1 - st["shock"] / 3))

    rgb *= s.light

    # --- the hero: each syllable grabs a gold bar from another edge
    if h.note:
        st["edge"] = (st["edge"] + 5 + int(h.pitch * 3)) % 12
        st["bars"].append([st["edge"], 0.0])
        del st["bars"][:-2]
    for i, b in enumerate(st["bars"]):
        b[1] += db
        last = i == len(st["bars"]) - 1
        glow = max(np.exp(-b[1] / 0.7), h.level * 0.9 if last and h.on else 0.0) * (1.0 if last else 0.4)
        size = 0.42 + 0.35 * min(1.0, b[1] / 1.5)   # the bar shrinks as it's carried off
        hit = (g.edge == b[0]) & (g.arm > size)
        if glow > 0.02:
            rgb[hit] = rgb[hit] * (1 - min(1.0, glow)) + c["gold"] * (1.15 * glow * f.knob["gold"] * s.hero_light)
    st["bars"] = [b for b in st["bars"] if b[1] < 5]
    np.clip(rgb, 0, 1, out=rgb)
