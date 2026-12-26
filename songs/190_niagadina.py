"""A waterfall at night, its ceiling full of cyan glow-worms, and a doorway hidden behind it.

Every note of the riff wakes a cluster of glow-worms along the top of the cube, and one bright drop
lets go of it, runs down the nearest post and splashes in the pool. The water falls down one face only, speeding up as it goes, and each kick sends a
ripple back across the pool. In a breakdown the falls thin to drips and a crack of lamplight shows
in the far wall, and after the first chorus someone behind it swings a lantern: one thin sheet of
light feels its way round the frame. On the drop the water is gone, the far wall is a gold doorway and
its light shoots halfway out. The second drop comes from another wall and we go through: a corridor
of doors, ice in front and gold behind, and the water falls upward and
floods the doorway: gold above a rising waterline, blue below it. In a long chorus the falls move
from face to face, then the lantern turns among them, then there are two falls. Between them only
worms are left, with a solid fall down two opposite posts, later with a bubble rising from the pool. Lamplight on water or bubble is white.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, skin

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Niagadina", "artist": "Rodriguez Jr.", "bpm": 125, "seconds": 416}
SWATCHES = {"worm": "#18ffd8", "silk": "#0090b8", "water": "#5a86ff", "foam": "#cfe4ff",
            "pool": "#1028c8", "lamp": "#ff9a1c", "ember": "#ff4a08"}
KNOBS = {"worms": Knob(1.0, 0, 1.5), "water": Knob(1.0, 0, 1.4), "door": Knob(1.0, 0, 1.4)}
PADS = {"door": Pad("fire", "lamp"), "part": Pad("hold", "water")}
WORMS = 64


def setup(cube):
    at, rng = Place(cube), cube.rng
    roof = np.flatnonzero(at.y > 0.9)
    nest = cube.xyz[rng.choice(roof, WORMS, replace=False)]
    gap = np.linalg.norm(cube.xyz[:, None] - nest[None], axis=2)
    near = gap.argmin(axis=1)
    size = 0.06 + 0.07 * rng.random(WORMS)
    body = np.clip(1.6 - gap.min(axis=1) / size[near], 0, 1)
    # silk hangs in thin lanes: the same lane all the way down a post
    lane = (np.round(at.x * 28) * 131 + np.round(at.z * 28) * 57).astype(int) % 251
    chance = rng.random(251)
    silk = np.where((chance[lane] < 0.45) & (at.arm < 0.99), 0.35 + 1.1 * chance[lane], 0)
    bead = np.clip(1.5 - np.abs((at.up * 22 + chance[lane] * 5) % 1 - 0.5) * 5, 0.08, 1)
    sides = []
    for depth, wide in ((at.z, at.x), (at.x, -at.z), (-at.z, -at.x), (-at.x, at.z)):
        column = np.round((wide + 1) * 16).astype(int) % 64
        sides.append({"depth": depth, "wide": np.abs(wide), "w": wide, "face": depth > 0.8, "back": depth < -0.8,
                      "phase": rng.random(64)[column], "pace": (0.8 + 0.5 * rng.random(64))[column],
                      "from": np.hypot(wide, depth - 1)})
    legs, feet = [], []  # each post, and the pool within reach of its foot
    for q in range(4):
        post = np.flatnonzero((np.abs(at.x) > 0.8) & (np.abs(at.z) > 0.8) & (at.quarter == q))
        foot = np.bincount(at.near[post[at.y[post] < -0.9]]).argmax()
        pool = np.flatnonzero((at.y < -0.8) & (at.gaps[:, foot] < 0.6))
        legs.append((post, at.up[post])), feet.append((pool, at.gaps[pool, foot]))
    return {"hero": Hero("lead", 290, 800), "score": Score(), "at": at, "sides": sides,
            "near": near, "body": body, "silk": silk, "bead": bead, "fall": np.sqrt(np.clip(1 - at.up, 0, 1)),
            "nest_at": np.arctan2(nest[:, 2], nest[:, 0]) / (2 * np.pi) % 1, "wake": np.zeros(WORMS),
            "flies": Walkers(cube, 7), "flow": 0.0, "spot": 0.1, "thread": 0.1, "open": 0.0, "part": 0.0,
            "rings": [], "ripples": [], "count": 0,
            "drips": [], "lamp": 0.0, "none": np.zeros(cube.n), "rise": 0.0, "flood": 0.0, "pour": 0.0, "pipe": 0.0, "xyz": cube.xyz.astype(np.float32),
            "legs": legs, "feet": feet}


def render(f, rgb):
    st, k, c, g = f.state, f.knob, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["rings"].clear(), st["ripples"].clear(), st["drips"].clear()
        st["wake"][:] = 0
        st["part"] = st["open"] = 0.0
    raging, through = s.storm > 0.5, s.drops >= 2
    scene = s.scene % 4 if raging else 0
    calm = s.calm > 3
    act = s.scene // 4 if raging else 0  # a long chorus goes round the scenes again, with more in them
    second = s.drops >= 2 or s.drops == 1 and not raging  # the second door is in another wall
    home = (3, 0, 3, 2) if second else (0, 1, 0, 3)
    side = st["sides"][home[scene]]
    slam = float(np.clip(1.9 - s.since, 0, 1)) ** 1.5 if s.drops else 0.0  # holds for a beat, gone after two

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the water: one face, hard-sided, quicker the further it falls
    up = -1 if through and raging else 1
    st["flow"] += beats * way * up * (0.35 if calm else 0.8)
    ajar = 0.07 + 0.10 * h.level if calm or second and not raging else 0.0
    wants = 1.05 if raging and scene != 2 else ajar
    ease("open", wants if alive > 0.1 else 0.0, 0.15 if s.since < 4 else 0.8)
    ease("part", 0.62 if raging and s.since > 0.9 and scene in (0, 3) or f.pad["part"].held else 0.0, 0.25)
    if raging or s.drive > 0.4:
        busy, long = 1.0, 1.9
    else:
        busy, long = 0.22, 3.5
    if scene == 2:
        busy = 0.12
    drop = (st["fall"] * 1.7 * side["pace"] - st["flow"] * side["pace"].round(1) + side["phase"]) % 1
    if up < 0:
        drop = 1 - drop  # the bright head leads, whichever way it runs
    streak = np.clip(1 - (1 - drop) * long, 0, 1) ** 1.6
    wet = side["face"] & (side["wide"] > st["part"]) & (side["phase"] < busy)
    water = streak * wet * alive * k["water"] * (1 - 0.35 * h.shine)
    if raging and act >= 2 and scene != 2:  # the far falls, running the other way
        far = side["back"] & (side["phase"] < 0.6)
        other = np.clip(1 - drop * long, 0, 1) ** 1.6 * far * alive * k["water"]
        water = np.maximum(water, other)
    rgb += water[:, None] * c["water"] + (water ** 4 * 0.6)[:, None] * c["foam"]

    # --- the pool: a kick lands in it and the ripple runs to the far wall
    if s.ear.beat and s.drive > 0.4:
        st["ripples"].append(0.0)
    floor = g.y < -0.9
    st["ripples"] = [r + beats * 1.5 for r in st["ripples"] if r < 2.5]
    for r in st["ripples"]:
        ring = np.clip(1.4 - np.abs(side["from"] - r) / 0.17, 0, 1) * floor * (1 - r / 2.6)
        rgb += ring[:, None] * (c["pool"] + 0.7 * c["silk"])

    # --- the doorway: a crack in the far wall that opens until its jambs are the posts
    if s.drop or f.pad["door"].pressed:
        st["rings"].append(-1.1)
        st["count"] = 0
    elif s.ear.beat and raging and (scene == 3 or through and scene in (0, 1)):
        st["count"] += 1
        if st["count"] % (4 if not through else 2) == 0:
            st["rings"].append(-1.1)
    if s.drop or f.discontinuity:
        st["flood"] = 0.0
    lamp, ember = c["lamp"], c["ember"]
    if through and raging:  # the doorway floods and drains: gold over a hard waterline, blue under it
        st["flood"] = (st["flood"] + beats / 32) % 1
        level = -1.15 + 3.6 * (1 - abs(2 * st["flood"] - 1))
        under = (g.y < level)[:, None]
        surface = (np.abs(g.y - level) < 0.05)[:, None]
        lamp = np.where(surface, c["foam"], np.where(under, 0.8 * c["water"] + 0.4 * c["silk"], lamp))
        ember = np.where(under, c["pool"], ember)
    door = side["back"] & (side["wide"] < st["open"])
    if raging:  # its outline: lintel, sill and jambs
        door = door & ((side["wide"] > 0.8) | (np.abs(g.y) > 0.8))
    glow = door * k["door"] * alive * (0.6 + 0.4 * s.ear.thump * s.drive if raging else 0.8)
    rgb += glow[:, None] * lamp
    st["rings"] = [r + beats * (0.6 + 0.35 * (r + 1.1)) for r in st["rings"] if r < 1.1]
    for r in st["rings"]:
        away = r - side["depth"]
        front = np.clip(1.5 - np.abs(away) / 0.10, 0, 1)
        tail = np.where(away > 0, np.exp(-away / 0.28), 0) * 0.7
        rgb += (front * k["door"])[:, None] * lamp + (tail * k["door"])[:, None] * ember

    # --- the bubble: it rises out of the pool among the wandering worms
    bubble = st["none"]
    if raging and scene == 2 and (act >= 1 or through):
        st["rise"] = (st["rise"] + beats / 16) % 1
        x, y, z = st["xyz"].T
        far = np.sqrt((x - 0.55) ** 2 + (y + 2.3 - 4.6 * st["rise"]) ** 2 + (z - 0.55) ** 2) - 1.05
        bubble = skin(far, 0.13) * alive
        rgb += bubble[:, None] * (c["silk"] + 0.5 * c["worm"])

    # --- the lantern: a sheet of light, hung in the crack and feeling about, or turning in the middle
    rest = second and not raging
    if rest or raging and (act % 2 == 1 or through and scene > 0):
        st["lamp"] += beats * way * (1 / 16 if rest else 1 / 12)
        if rest:
            turn, deep, thin = 1.0 * np.sin(2 * np.pi * st["lamp"]), side["depth"] + 1, 0.05
        else:
            turn, deep, thin = np.pi * st["lamp"], side["depth"], 0.10
        far = np.abs(side["w"] * np.cos(turn) - deep * np.sin(turn))
        cut = np.flatnonzero(far < thin)  # only the lights it passes through
        sheet = np.clip(1.5 - 1.5 * far[cut] / thin, 0, 1) * alive * k["door"] * (0.75 if rest else 0.9)
        both = np.clip(sheet * (2.5 * water[cut] + 1.6 * bubble[cut]), 0, 1)
        rgb[cut] = (rgb[cut] * (1 - 0.8 * np.minimum(sheet, 1))[:, None] + (sheet * (1 - both))[:, None] * c["lamp"]
                    + both[:, None] * c["foam"])

    # --- worms let go and wander when the falls run dry; what's left of the water is a solid fall down
    # two opposite posts, handed to the other two each bar. The first build has one, down a single post
    dry = raging and scene == 2
    ease("pipe", 1.0 if dry else 0.75 if not raging and not s.drops and s.drive > 0.4 else 0.0, 0.5)
    if st["pipe"] > 0.03:
        st["pour"] += beats * abs(way) / (4 if dry else 8)
        turn, age = int(st["pour"]), st["pour"] % 1
        head = min(1.05, 2.2 * age)
        for q in range(4):
            if not dry and q not in (turn % 4, (turn - 1) % 4):
                continue
            post, high = st["legs"][q]
            down = high if through else 1 - high
            pouring = q % 2 == turn % 2
            solid = down < head if pouring else down > head  # the old one runs out as the new one fills
            tip = solid & (np.abs(down - head) < 0.12)
            rgb[post] += st["pipe"] * alive * k["water"] * (0.8 * solid[:, None] * c["water"]
                                                            + 0.6 * tip[:, None] * c["foam"])
    if dry:
        st["flies"].move(beats * 0.22 * abs(way))
        dots = st["flies"].light(0.22 + 0.08 * s.ear.thump).max(axis=1) * alive
        rgb += dots[:, None] * c["worm"]
    # --- the drop: one beat of nothing but doorway, all hard sides
    if slam > 0 and raging:
        rgb *= 1 - 0.95 * min(1.0, 1.5 * slam)
        gold = 1.0 * side["back"]
        if through:  # a corridor of doors, the nearest one ice
            step = (side["depth"] - 0.6 * s.since) * 2.2 % 1
            gold += (step < 0.3) * (np.abs(side["depth"]) < 0.62)
            ice = side["face"] * (side["wide"] > 0.8) * slam
            rgb += ice[:, None] * c["foam"]
        else:  # its light shoots out over the pool and under the roof, and stops short
            reach = -1 + min(1.15, 0.5 + 1.3 * s.since)
            gold += 0.8 * (side["depth"] < reach) * ~side["back"]
        gold *= slam * alive * k["door"]
        rgb += gold[:, None] * (c["lamp"] + 0.2 * c["foam"])
    rgb *= s.light
    if f.pad["part"].held:  # the curtain drawn back: two solid posts of water, in any section
        rgb[side["face"] & (side["wide"] > 0.8)] = c["water"] + 0.3 * c["foam"]

    # --- the hero: each note wakes one cluster in the roof, and its silk drops
    if h.note:
        st["spot"] = (st["spot"] + 0.19 + 0.25 * h.pitch) % 1
        off = np.abs((st["nest_at"] - st["spot"] + 0.5) % 1 - 0.5)
        st["wake"] = np.maximum(st["wake"], np.clip(1.6 - off / 0.11, 0, 1))
        st["thread"] = min(1.0, st["thread"] + 0.5)
        st["drips"] = st["drips"][-4:] + [[int(st["spot"] * 4) % 4, 0.0]]
    st["wake"] *= np.exp(-beats / (3.5 if calm else 1.3))
    ease("thread", 0.12, 3.0)
    awake = st["wake"][st["near"]]
    shine = k["worms"] * s.hero_light * alive
    worm = st["body"] * (0.05 * (1 - slam) + 1.05 * awake) * shine
    hang = (1 - g.up < st["silk"] * st["thread"]) * st["bead"] * (st["silk"] > 0)
    gleam = hang * awake * (1 - side["back"] * raging) * shine
    rgb += worm[:, None] * c["worm"] + (worm ** 3 * 0.45)[:, None] * c["foam"]
    rgb += gleam[:, None] * (0.9 * c["worm"] + 0.3 * c["silk"])

    # --- and one drop runs down the nearest post, quicker as it goes, and splashes
    lit = min(1.0, float(shine))
    for drip in st["drips"]:
        drip[1] += beats * abs(way) / (3.0 if calm or not raging else 1.6)
        q, age = drip
        if age < 1:
            post, high = st["legs"][q]
            over = high - 1.0 + 1.05 * age ** 1.6
            head = (over >= 0) & (over < 0.13)
            tail = np.clip(1 - (over - 0.13) / 0.2, 0, 1) * 0.5 * (over >= 0.13)
            dark = 1 - 0.85 * lit * ((over > -0.10) & (over < 0.42))
            rgb[post] = (rgb[post] * dark[:, None] + ((head + tail) * lit)[:, None] * c["worm"]
                         + (0.5 * lit * head)[:, None] * c["foam"])
        else:  # two short arms of light run away from its foot
            pool, gap = st["feet"][q]
            gone = np.abs(gap - (age - 1)) < 0.05
            rgb[pool] += (gone * lit * max(0.0, 1.5 - age) * 2)[:, None] * c["worm"]
    st["drips"] = [d for d in st["drips"] if d[1] < 1.5]
