"""A grand prix told on a wireframe.

Lights: before a drop everything goes dark except the start gantry, five hard red lamps on each top rail
that come on one by one. The drop is those lamps going OUT, and two grids
launching from opposite corners with a hard ring of tyre smoke off each.
Cars: comets on a closed circuit that climbs and dives over eight edges. They brake into every corner and
stretch down every straight, striped kerbs light where the leader turns in, and the growling bass is its
engine: every note is a gear change that kicks it forward and lengthens its flame. Snares scrape gold sparks.
Story: the intro is a lone car weaving to warm its tyres. The first drop is the pack, then the slipstream
(trackside gates whipping past a duel), then traffic in both directions. The second drop takes another
circuit, with the chequered flag snapping from side to side of the cube.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "2Fast2Stop", "artist": "Flux Pavilion", "bpm": 175, "seconds": 202}
SWATCHES = {"leader": "#00F0D0", "papaya": "#FF6A00", "blue": "#1540FF", "yellow": "#FFD000", "pink": "#FF1478",
            "lamp": "#FF0600", "spark": "#FFB030", "flag": "#F4F6FF", "gate": "#2038C0"}
KNOBS = {"speed": Knob(1.0, 0.5, 1.6), "streak": Knob(1.0, 0.4, 1.8)}
PADS = {"sparks": Pad("fire"), "flag": Pad("hold")}

CIRCUITS = ((0, 1, 3, 2, 6, 7, 5, 4), (0, 2, 3, 7, 6, 4, 5, 1))
PACK = ("leader", "papaya", "blue", "yellow", "pink")
PACE = np.array([1.0, 0.94, 0.89, 0.83, 0.77])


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
            "race": 0, "gap": 999.0, "armed": False, "clock": 0.0, "leg": 0}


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
        st["cars"] = -np.arange(5) * 0.16 + 0.2   # nose to tail on the grid
        st["revs"] = 1.5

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
    lap, on = st["laps"][1 if second else 0]
    scene = s.scene % 3 if racing else 0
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

    # Slipstream: hard gates whip past from front to back
    if racing and scene == 1:
        for k in range(2):
            z = 1.3 - 2.6 * ((st["clock"] / 2 + k / 2) % 1.0)
            rgb[np.abs(g.z - z) < 0.055] += c["gate"] * 0.9

    # The launch: two hard rings of tyre smoke burst off the two grids and pass through each other
    if racing and s.since < 5:
        for k in (path[0], path[4]):
            gap = np.linalg.norm(f.cube.xyz - f.cube.corner_xyz[k], axis=1)
            ring = np.abs(gap - 0.35 - s.since * 0.9) < 0.26 - 0.04 * s.since
            rgb[ring] = c["papaya" if k == path[0] else "leader"] * (1 - s.since / 6)

    # The flag: checks that ripple, on one side at a time
    wave = f.pad["flag"].strength
    if racing and second and scene != 1:
        wave = 1.0
    if wave > 0:
        side = int(st["clock"] // 4) % 4
        face = st["faces"][side]
        a = (g.z if side % 2 == 0 else g.x)[face]
        ripple = 0.22 * np.sin(3 * a - st["clock"] * np.pi / 2)
        check = (np.floor((a + 1) * 2.5 + st["clock"] / 2) + np.floor((g.y[face] + ripple + 1) * 2.5)) % 2
        rgb[face] += (check * 0.62 * wave)[:, None] * c["flag"]

    rgb *= s.light * dark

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
    count = (2 if scene == 1 else 5) if racing else 1 if s.opened < 64 and not s.drops else 2
    here = lap[on]
    launch = float(np.clip(1 - s.since / 10, 0, 1))
    twin = racing and (s.since < 16 or scene == 1)  # two grids launch, from opposite corners
    paint = np.zeros((len(here), 3), np.float32)
    for i in reversed(range(count)):
        back = scene == 2 and i % 2 == 1
        behind = (here - pos[i]) if not back else (-here - pos[i])
        behind = (-behind) % (4 if twin else 8)
        tail = (0.12 + (0.55 + 0.9 * launch if racing else 0.14) * speed[i]) * f.knob["streak"]
        power = 0.85
        if i == 0:
            tail += 0.35 * st["revs"]
            power = 0.7 + 0.3 * h.level
        streak = behind < tail
        shade = (1 - behind[streak] / tail) ** 0.8 * power
        colour = shade[:, None] * c[PACK[i]]
        colour[behind[streak] < 0.09] = c["flag"] * power               # headlights
        colour[behind[streak] > tail - 0.05] = c["lamp"] * power        # tail light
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
