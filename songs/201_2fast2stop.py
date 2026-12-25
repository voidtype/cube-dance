"""A grand prix told on a wireframe.

Lights: before a drop everything goes dark except the start gantry, five hard red lamps on each top rail
that come on one by one. The drop is those lamps going OUT. The first race launches two solid shock waves
from the two grids, white where they pass through each other. The second swings two crossed flags, one
chequered, one plain, yellow where they cross.
Cars: comets on a closed circuit that climbs and dives over eight edges. They brake into every corner and
stretch down every straight, and striped kerbs light where the leader turns in. The growling bass is its
engine: every note is a gear change that kicks it forward and leaves a block of flame burning on the track
at that spot, redder for a closed growl and yellower for an open one. Snares scrape gold sparks.
Story: the intro is a lone car weaving to warm its tyres while marshals wave a yellow bar up opposite posts, then a
rival half a lap away. The first race is the
pack, the slipstream (gates whipping past a duel), traffic both ways, then a giant rolling tyre, then gates
from both ends. In the breakdown one thin sheet of blue searches the dark track. The second race takes another
circuit, with the chequered flag snapping from side to side. Cars go white wherever they cut through a solid.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, slab, turned

API = 1
SONG = {"title": "2Fast2Stop", "artist": "Flux Pavilion", "bpm": 175, "seconds": 202}
SWATCHES = {"leader": "#00F0D0", "papaya": "#FF6A00", "blue": "#1540FF", "yellow": "#FFD000", "pink": "#FF1478",
            "lamp": "#FF0600", "spark": "#FFB030", "flag": "#F4F6FF", "gate": "#2038C0"}
KNOBS = {"speed": Knob(1.0, 0.5, 1.6), "streak": Knob(1.0, 0.4, 1.8)}
PADS = {"sparks": Pad("fire"), "flag": Pad("hold")}

CIRCUITS = ((0, 1, 3, 2, 6, 7, 5, 4), (0, 2, 3, 7, 6, 4, 5, 1))
PACK = ("leader", "papaya", "blue", "yellow", "pink")
PACE = np.array([1.0, 0.94, 0.89, 0.83, 0.77])
PACK_OF, DUEL, TRAFFIC, TYRE, HEAD_ON = range(5)
FIRST, SECOND = (PACK_OF, DUEL, TRAFFIC, TYRE, HEAD_ON), (PACK_OF, HEAD_ON, TYRE, TRAFFIC)


def setup(cube):
    at = Place(cube)
    laps = []
    for path in CIRCUITS:
        u, best = np.full(cube.n, -1.0, np.float32), np.full(cube.n, 9.0)
        for leg in range(8):
            a, b = path[leg], path[(leg + 1) % 8]
            idx, far = cube.route(a, b)
            p, q = cube.corner_xyz[a], cube.corner_xyz[b]
            way = (q - p) / np.linalg.norm(q - p)
            gap = cube.xyz[idx] - p
            off = np.linalg.norm(gap - (gap @ way)[:, None] * way, axis=1)
            ok = off < best[idx]
            u[idx[ok]], best[idx[ok]] = leg + far[ok], off[ok]
        laps.append((u, u >= 0))
    # The gantry: five lamps along each top rail, and their reflection on the wet track
    along = np.where(np.abs(at.x) > np.abs(at.z), at.z, at.x)
    slot = (along + 0.8) / 0.32
    block = ~at.post & (slot >= 0) & (slot < 5) & (np.abs(slot % 1 - 0.5) < 0.34) & (np.abs(at.y) > 0.8)
    lamp = np.where(block, slot.astype(int), 99)
    kerb = (np.floor(cube.xyz.sum(axis=1) / 0.13) % 2).astype(np.float32)
    faces = [axis * sign > 0.84 for axis, sign in ((at.x, 1), (at.z, 1), (at.x, -1), (at.z, -1))]
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "laps": laps, "lamp": lamp,
            "glow": np.where(at.y > 0, 1.0, 0.12).astype(np.float32), "kerb": kerb, "faces": faces,
            "cars": np.zeros(5), "turn": np.zeros(8), "revs": 0.0, "spray": 9.0, "from": np.zeros(3),
            "race": 0, "gap": 999.0, "armed": False, "clock": 0.0, "leg": 0,
            "burn": np.zeros((6, 3)) + (0, 9, 0), "next": 0}  # flames: where, how old, how yellow


def driven(p):
    """Brake into the corners, fly down the straights: where a car is, and how fast."""
    return p - 0.7 * np.sin(2 * np.pi * p) / (2 * np.pi), 1 - 0.7 * np.cos(2 * np.pi * p)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["turn"][:] = 0
        st["spray"], st["revs"] = 9.0, 0.0
        st["burn"][:, 1] = 9.0
        st["race"], st["gap"], st["armed"] = 0, 999.0, False
    st["clock"] += beats
    racing = s.storm > 0.3 and s.drops > 0
    # A new race needs the lamps before it, or a long gap. A smaller drop is only a restart.
    st["gap"] += beats
    if s.drop and (st["armed"] or st["gap"] > 200):
        st["race"] += 1
        st["gap"] = 0.0
    second = st["race"] > 1 and st["race"] % 2 == 0
    if s.drop:
        st["cars"] = -np.arange(5) * 0.16 + 2.2   # nose to tail on the grid
        st["revs"] = 1.5
        st["burn"][:, 1] = 9.0

    # How many lamps are lit, and the dark that falls behind them
    if s.togo < 90:
        lamps = int(np.clip(np.ceil((16 - s.togo) / 3), 0, 5))
        dark = float(np.clip((s.togo - 2) / 10, 0, 1))
    else:
        lamps, dark = (int(np.clip((s.calm - 8) / 6, 0, 5)), 1.0) if f.energy > 0.05 else (0, 1.0)
    if s.since < 4:
        lamps = 0
    st["armed"] = lamps > 0

    # Drive
    if h.note:
        st["revs"] = min(1.5, st["revs"] + 0.7)
    st["revs"] *= np.exp(-beats / 0.8)
    pace = (0.62 if racing else 0.25 if s.drive > 0.5 else 0.12) * f.knob["speed"]
    st["cars"] = st["cars"] + beats * pace * PACE
    st["cars"] += beats * 0.8 * np.clip(1 - s.since / 6, 0, 1)
    st["cars"][0] += beats * 0.45 * st["revs"] * (1.0 if racing else 0.3)
    pos, speed = driven(st["cars"])
    if not racing:
        pos[1], speed[1] = pos[0] + 4, speed[0]   # the rival, half a lap away
    st["burn"][:, 1] += beats
    if h.note:
        st["burn"][st["next"]] = pos[0], 0.0, h.pitch
        st["next"] = (st["next"] + 1) % len(st["burn"])
    lap, on = st["laps"][1 if second else 0]
    acts = SECOND if second else FIRST
    scene = acts[s.scene % len(acts)] if racing else PACK_OF
    solid = np.zeros(f.cube.n, bool)              # where a car would be cutting through something
    path = CIRCUITS[1 if second else 0]

    # Kerbs: red and white blocks on the corner the leader has just taken
    st["turn"] *= np.exp(-beats / 0.7)
    leg = int(np.floor(pos[0] + 0.12)) % 8
    if leg != st["leg"]:
        st["leg"] = leg
        st["turn"][path[leg]] = 1.0
    if racing:
        lit = np.where(st["turn"] > 0.12, st["turn"], 0)[g.near] * g.corner
        rgb += lit[:, None] * (c["lamp"] + st["kerb"][:, None] * (c["flag"] - c["lamp"])) * 0.75

    # Slipstream: hard gates whip past from front to back. Later they come from both ends and cross
    if racing and scene in (DUEL, HEAD_ON):
        both = scene == HEAD_ON
        way = 1.3 - 2.6 * ((st["clock"] / (4 if both else 2) + np.arange(2) / 2) % 1.0)
        ahead = np.abs(g.z[:, None] - way).min(axis=1) < (0.09 if both else 0.055)
        rgb[ahead] += c["pink" if both else "gate"] * 0.9
        solid |= ahead
        if both:
            cross = np.abs(g.x[:, None] + way).min(axis=1) < 0.09
            rgb[cross] = c["blue"] * 0.9
            rgb[cross & ahead] = c["flag"]
            solid |= cross

    # The tyre: a wheel as big as the cube rolls round it, blocks of tread running over the frame
    if racing and scene == TYRE:
        p = turned(f.cube.xyz, yaw=st["clock"] * np.pi / 16, pitch=np.pi / 2)
        tyre = donut(p, 1.5, 0.36) < 0
        tread = (np.arctan2(p[:, 2], p[:, 0]) * 7 / np.pi + st["clock"]) % 2 < 1.1
        rgb[tyre & tread] = c["yellow"] * 0.85
        rgb[tyre & ~tread] = c["lamp"] * 0.25
        solid |= tyre

    # Formation lap: marshals wave the field round, a hard yellow bar climbing two opposite posts, then the other two
    if not racing and not s.drops:
        bar = st["clock"] % 8
        pair = g.post & ((g.x * g.z > 0) == (bar < 4))
        rgb[pair & (np.abs(g.y + 0.8 - 0.4 * (bar % 4)) < 0.45)] = c["yellow"] * 0.8

    # Breakdown: one thin tilted sheet of blue searches the empty track
    if not racing and s.drops and s.calm > 2:
        p = turned(f.cube.xyz, yaw=st["clock"] * np.pi / 16, roll=0.7,
                   at=(0, 0.7 * np.sin(st["clock"] * np.pi / 16), 0))
        sheet = slab(p, 0.12) < 0
        rgb[sheet] = c["blue"] * 0.8
        solid |= sheet

    # The flag: checks that ripple, on one side at a time
    wave = f.pad["flag"].strength
    if racing and second and scene == PACK_OF and s.since > 0.35:   # the crossed flags land alone
        wave = 1.0
    if wave > 0:
        side = int(st["clock"] // 4) % 4
        face = st["faces"][side]
        if f.pad["flag"].strength > 0:            # held by hand it waves on the far side as well
            face = face | st["faces"][(side + 2) % 4]
        a = (g.z if side % 2 == 0 else g.x)[face]
        ripple = 0.22 * np.sin(3 * a - st["clock"] * np.pi / 2)
        check = (np.floor((a + 1) * 2.5 + st["clock"] / 2) + np.floor((g.y[face] + ripple + 1) * 2.5)) % 2
        rgb[face] += (check * 0.62 * wave)[:, None] * c["flag"]

    rgb *= s.light * dark

    # Lights out. The first beat is the biggest thing in the race, and it thins away instead of fading
    if s.drops and s.since < 5:
        age = s.since
        if second:
            swing = np.pi / 4 + 0.42 * np.sin(age * np.pi / 2)
            half = 0.23 * min(1.0, (5 - age) / 4)
            p = turned(f.cube.xyz, roll=swing)
            one, two = slab(p, half) < 0, slab(turned(f.cube.xyz, roll=-swing), half) < 0
            check = (np.floor(p[:, 0] / 0.32 + age) + np.floor(p[:, 2] / 0.32)) % 2
            rgb[two] = c["pink"]
            rgb[one] = np.where(check[one, None] > 0, c["flag"], c["blue"])
            rgb[one & two] = c["yellow"]
            solid |= one | two
        else:
            shells = []
            for k, name in ((path[2], "papaya"), (path[6], "leader")):
                gap = np.linalg.norm(f.cube.xyz - f.cube.corner_xyz[k], axis=1)
                shells.append((gap < 1.65 + 0.5 * age) & (gap > 1.25 * age - 0.3))
                rgb[shells[-1]] = c[name]
            rgb[shells[0] & shells[1]] = c["flag"]
            solid |= shells[0] | shells[1]

    # Sparks fly off the leader's floor on a snare and fall
    st["spray"] += beats
    if (ear.snap and s.drive > 0.4) or f.pad["sparks"].pressed:
        k = int(np.floor(pos[0])) % 8
        a, b = f.cube.corner_xyz[path[k]], f.cube.corner_xyz[path[(k + 1) % 8]]
        st["from"], st["spray"] = a + (b - a) * (pos[0] % 1), 0.0
    age = st["spray"]
    if age < 1.6:
        gap = np.linalg.norm(f.cube.xyz - st["from"] + np.array([0, 0.35 * age * age, 0]), axis=1)
        hot = (np.abs(gap - 0.15 - 0.75 * age) < 0.28) & ((g.grain * 7 + st["clock"] * 1.5) % 1 < 0.22)
        rgb[hot] += c["spark"] * (1 - age / 1.6) * dark

    # The cars, the leader last and brightest
    count = (5, 2, 5, 3, 2)[scene] if racing else 1 if s.opened < 32 and not s.drops else 2
    here = lap[on]
    # Short off the line so the solids own the first beat, then the longest streaks of the race
    launch = float(np.clip(1 - s.since / 10, 0, 1) * np.clip(s.since / 2 - 0.5, 0, 1))
    reach = float(np.clip(0.3 + s.since / 3, 0, 1)) if racing else 1.0
    twin = racing and scene in (PACK_OF, DUEL, HEAD_ON)  # two grids launch, from opposite corners
    paint = np.zeros((len(here), 3), np.float32)
    for place, age, open_ in st["burn"]:          # every bass note, still burning where it was played
        if age < 1.5:
            behind = (place - here) % (4 if twin else 8)
            flame = behind < (0.42 if racing else 0.2) * (1 - age / 1.5)
            paint[flame] = c["lamp"] + (c["yellow"] - c["lamp"]) * min(1.0, 0.25 + open_)
    for i in reversed(range(count)):
        back = scene in (TRAFFIC, HEAD_ON) and i % 2 == 1
        behind = (here - pos[i]) if not back else (-here - pos[i])
        behind = (-behind) % (4 if twin else 8)
        tail = (0.12 + (0.55 + 0.55 * launch if racing else 0.3) * speed[i]) * f.knob["streak"] * reach
        power = 0.85
        if i == 0:
            tail += 0.35 * st["revs"]
            power = 0.7 + 0.3 * h.level
        streak = behind < tail
        shade = (1 - behind[streak] / tail) ** 0.8 * power
        colour = shade[:, None] * c[PACK[i]]
        colour[behind[streak] < 0.09] = c["flag"] * power               # headlights
        colour[behind[streak] > tail - 0.05] = c["lamp"] * power        # tail light
        colour[solid[on][streak]] = c["flag"] * power                   # cutting through a solid
        paint[streak] = colour
    if not racing:  # warming the tyres: the car weaves across the truss
        weave = np.sin(st["clock"] * np.pi / 2)
        paint *= np.where((g.lane[on] > 0.5) == (weave > 0), 1.0, 0.25)[:, None]
    lit = paint.max(axis=1) > 0
    where = np.flatnonzero(on)[lit]
    rgb[where] = paint[lit] * s.hero_light * dark

    # Five red lights. They hold through the dark, and the drop is them going out.
    if lamps:
        rows = st["lamp"] < lamps
        rgb[rows] = c["lamp"] * st["glow"][rows, None]
