"""A mass walkout. One corner is a burning red city, the corner furthest from it is the way out, and
every torch on the frame is a person taking the shortest road between the two.

1. The torches: gold points with tails that only ever walk towards the exit, turning at each corner they
   reach. One at first, then a file, then hundreds. Every bass note shoves the whole crowd forward.
2. The city: hard red blocks, windows and all, stacked out from its corner. The growl is the fire: it
   throws the blocks out along the three streets and the louder it is the further the city burns.
3. The sea: at a drop a red wall stands on the line from city to exit, splits, and its halves are
   shoved apart. The crowd pours through the black road left between them.
4. The pillar of fire: later, and first of all at the second drop, a burning column walks the frame ahead of the crowd with the
   dark blue sea closing behind it.
Every eight bars the way out moves to another corner, and the crowd turns round and goes there instead.
In a breakdown the city is ash, a few people drift, and the exit is a lamp that glows with the voice.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Exodus - Spor Remix", "artist": "Noisia/Mayhem/KRS-One/Spor", "bpm": 174, "seconds": 231}
SWATCHES = {"city": "#ff1200", "ash": "#5a0610", "torch": "#ff9a1f", "gate": "#ffe9b8", "sea": "#0a2cff"}
KNOBS = {"crowd": Knob(1.0, 0.2, 1.6), "city": Knob(1.0, 0.0, 1.5)}
PADS = {"part": Pad("fire", "city"), "turn": Pad("fire", "gate")}
PEOPLE, STEPS = 130, 110
BITS = np.array([4, 2, 1])
EXITS = (7, 2, 5, 3, 6, 1, 4, 0)   # where the way out goes next


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    axis = np.abs(xyz).argmin(axis=1)
    side = (xyz > 0).astype(int) @ BITS
    street = axis * 8 + (side & ~BITS[axis])
    along = cube.xyz01[np.arange(cube.n), axis]
    # steps along the frame from each corner, 1 is one edge
    road = np.stack([np.abs(xyz - c).sum(axis=1) / 2.6 for c in cube.corner_xyz]).astype(np.float32)
    rng = cube.rng
    return {"hero": Hero("bass", 60, 260), "voice": Hero("voice"), "score": Score(), "at": Place(cube),
            "xyz": xyz, "corner": np.asarray(cube.corner_xyz, np.float32), "road": road,
            "cell": street * STEPS + np.minimum((along * STEPS).astype(int), STEPS - 1),
            "block": rng.random((24, 64)), "street": street, "rng": rng,
            "from": np.zeros(PEOPLE, int), "way": rng.integers(0, 3, PEOPLE), "gone": rng.random(PEOPLE),
            "pace": (0.85 + 0.3 * rng.random(PEOPLE)), "out": 7, "scene": 0, "turns": 0,
            "shove": 0.0, "lamp": 0.0, "fire": 0.0, "clock": 0.0, "part": 99.0, "crowd": 1.0, "act": 0}


def walk(m, step, count):
    """Everybody goes on. At a corner take any road that leads out, and out there start again."""
    m["gone"] += step * m["pace"]
    there = np.flatnonzero(m["gone"] >= 1)
    if not len(there):
        return 0
    m["gone"][there] %= 1.0
    m["from"][there] ^= BITS[m["way"][there]]
    done = m["from"][there] == m["out"]
    m["from"][there[done]] = m["out"] ^ 7
    left = (m["from"][there] ^ m["out"])[:, None] & BITS
    m["way"][there] = np.where(left > 0, m["rng"].random((len(there), 3)), -1).argmax(axis=1)
    return int((there[done] < count).sum())


def torches(m, count, tail):
    """Points with a short tail, as brightness for every light."""
    who, way = m["from"][:count], m["way"][:count]
    bit = BITS[way]
    up = (who & bit) == 0
    row = (way * 8 + (who & ~bit)) * STEPS
    line = np.zeros(24 * STEPS)
    for k in range(-1, tail):
        g = m["gone"][:count] - k / STEPS
        ok = (g >= 0) & (g < 1)
        spot = np.minimum((np.where(up, g, 1 - g) * STEPS).astype(int), STEPS - 1)
        line += np.bincount((row + spot)[ok], minlength=len(line)) * (1.0 if k < 2 else 0.55 * (1 - k / tail) ** 1.5)
    return np.minimum(line, 1.3)[m["cell"]].astype(np.float32)


def render(f, rgb):
    m, c = f.state, f.colour
    h, g, road = m["hero"], m["at"], m["road"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    m["voice"].hear(f.audio, ear, f.dt, s.span)
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m.update(part=99.0, shove=0.0, lamp=0.0, fire=0.0, scene=s.scene, crowd=1.0)
        m["from"][:] = m["out"] ^ 7
    m["clock"] += beats * alive

    # The way out moves every eight bars, and at a drop
    if s.scene != m["scene"] or s.drop or f.pad["turn"].pressed:
        m["scene"], m["turns"] = s.scene, m["turns"] + 1
        m["out"] = EXITS[m["turns"] % 8]
    if s.drop or f.pad["part"].pressed:
        m["part"] = 0.0
        m["from"][:], m["gone"][:] = m["out"] ^ 7, m["rng"].random(PEOPLE) * 0.16   # one packed mob at the city gate
    m["part"] += beats
    out, city = m["out"], m["out"] ^ 7
    # What the storm is made of: the road through the sea, the city alone, the pillar, the road again.
    # Even drops start with the pillar.
    second = s.drops > 0 and s.drops % 2 == 0
    act = m["act"] = (s.scene + 2 * second) % 4
    quiet = 1 - s.drive

    # --- the city, burning as far as the growl throws it
    growl = h.level * alive
    m["fire"] += (growl - m["fire"]) * (1 - np.exp(-beats / (0.08 if growl > m["fire"] else 0.5)))
    far = road[city]
    floor = np.minimum((far * 14).astype(int), 63)               # one storey is about 19 cm
    awake = m["block"][m["street"], (floor + 7 * int(m["clock"] // 4)) % 64]
    lull = float(np.clip(s.togo / 12, 0.3, 1))   # the fires sink while everyone waits for the sea
    reach = 0.25 + lull * (0.85 + (1.3 if act == 1 else -0.35) * s.storm) * m["fire"] * (0.25 + 0.75 * s.drive)
    grout = (far * 14 % 1) > 0.2
    lit = (far < reach) & grout & (awake < 0.95 - 0.28 * far)
    heat = lull * (0.2 + 0.8 * m["fire"]) * (0.3 + 0.7 * s.drive) * f.knob["city"] * alive
    rgb += np.outer(lit * heat, c["city"])
    # the storey at the fire's edge is the hottest
    edge = lit & (floor == int(reach * 14) - 1)
    rgb += np.outer(edge * heat * m["fire"], c["torch"])

    if quiet > 0.5:   # in the ash one hard ember line creeps down every street towards the exit
        creep = skin(far - 3 * (m["clock"] / 32 % 1), 0.09)
        rgb += np.outer(creep * (2 * quiet - 1) * 0.7 * alive, c["city"])

    # --- the sea
    if m["part"] < 32 or s.storm > 0.3 and act != 1:
        line = m["corner"][out] / np.linalg.norm(m["corner"][out])
        across = np.cross(line, (0, 1, 0))
        across /= np.linalg.norm(across)
        off = np.abs(m["xyz"] @ across.astype(np.float32))
        land = float(np.exp(-max(0.0, m["part"] - 0.5) / 0.9))   # the moment it stands up, solid and gold
        glare = 0.35 * c["gate"] * land + c["torch"] * (1 - 0.35 * land)
        if act == 2 or second and m["part"] < 32:
            # A column goes round the frame, one side in four beats, and the water follows it
            p = m["clock"] / 4 % 4
            i, q = int(p), p % 1
            ring = np.array([(-1.2, -1.2), (1.2, -1.2), (1.2, 1.2), (-1.2, 1.2)])
            spot = ring[i] + (ring[(i + 1) % 4] - ring[i]) * q
            gap = np.hypot(m["xyz"][:, 0] - spot[0], m["xyz"][:, 2] - spot[1])
            size = 0.30 + 0.22 * m["fire"] + 1.2 * land
            flame = inside(gap - size) * ((g.up * 7 - 2 * m["clock"] + 2 * g.around) % 1 > 0.35 * (1 - land))
            behind = (np.arctan2(spot[1], spot[0]) - np.arctan2(m["xyz"][:, 2], m["xyz"][:, 0])) % (2 * np.pi)
            tide = 0.18 + 0.16 * np.sin(6 * behind - 1.5 * m["clock"]) + 0.8 * np.exp(-m["part"] / 3)   # it rears up first
            water = ((behind > 0.45) & (behind < 2.0) & (g.up < tide)) * (1 - behind / 2.6)
            rgb[water > 0] *= 0.05   # it drowns whatever it covers, the city included
            rgb += np.outer(water * 0.9 * s.storm, c["sea"])
            rgb += np.outer(flame * s.storm, (0.45 + 0.55 * land) * glare + 0.55 * (1 - land) * c["city"])
        else:
            wide = 1.25 * (1 - np.exp(-m["part"] / 1.6)) + 0.10 * np.exp(-m["part"])
            if m["part"] >= 32:   # later it leans in with each shove
                wide = 1.32 - 0.35 * m["shove"]
            wall = (off > wide) & (off < wide + 0.3 + 0.8 * land)   # one thick wall, then two thin ones
            crest = skin(off - wide, 0.09)
            power = s.storm * (0.35 + 0.65 * np.exp(-m["part"] / 6) + 0.25 * m["fire"])
            rgb += np.outer(wall * power * (0.35 + 0.65 * np.maximum(land, g.grain > 0.45)), glare * land + c["city"] * (1 - land))
            rgb += np.outer(crest * power, 0.6 * c["torch"])
    rgb *= s.light

    # --- the people, last, so they stay on top
    if h.note:
        m["shove"] = 1.0
    m["shove"] *= np.exp(-beats / 0.45)
    want = min(20, 1 + s.opened // 5) if not s.drops else 9 + 13 * s.drive
    want = want + (PEOPLE - want) * s.storm * ((0.4 if second else 0.9) if m["part"] < 32 else (0.3, 0.4, 0.2, 0.3)[m["act"]])
    m["crowd"] += (want - m["crowd"]) * (1 - np.exp(-beats / (0.5 if want > m["crowd"] else 6)))
    count = int(np.clip(m["crowd"] * f.knob["crowd"], 1, PEOPLE))
    step = beats * alive * (0.07 + 0.10 * s.drive + 0.55 * m["shove"] * s.drive)
    m["lamp"] = min(1.0, m["lamp"] + 0.10 * walk(m, step, count) + 0.0)
    m["lamp"] *= np.exp(-beats / 0.8)
    people = torches(m, count, 5 + int(9 * m["shove"]))
    people *= (0.65 + 0.35 * max(m["shove"], quiet)) * s.hero_light * (0.3 + 0.7 * alive)
    rgb *= (1 - 0.85 * np.minimum(people, 1))[:, None]
    rgb += np.outer(people, c["torch"] * (1 - 0.4 * m["shove"]) + c["gate"] * 0.4 * m["shove"])

    # --- the way out: a doorway with hard jambs, lit by whoever just left, or by the voice
    door = road[out]
    call = m["voice"].level * m["voice"].shine * alive * quiet
    glow = max(0.75 * m["lamp"], call) * s.hero_light
    rgb += np.outer((door < 0.10 + 0.14 * glow) * glow, c["gate"])
    rgb += np.outer((np.abs(door - 0.34 - 0.5 * call) < 0.012) * (0.15 + 0.85 * glow) * alive * s.hero_light, c["gate"])
