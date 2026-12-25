"""A waterfall at night, its ceiling full of cyan glow-worms, and a doorway hidden behind it.

Every note of the riff wakes a cluster of glow-worms along the top of the cube, and beaded silk
drops from them. The water falls down one face only, speeding up as it goes, and each kick sends a
ripple back across the pool. In a breakdown the falls thin to drips and a crack of lamplight shows
in the far wall. On the drop the crack flies open into a gold doorway and its light, a door-shaped
ring, bursts forward and parts the water. On the second drop we go through: door after door flies
past and the water falls upward. In between, the falls move to another face, or only worms are left.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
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
        sides.append({"depth": depth, "wide": np.abs(wide), "face": depth > 0.8, "back": depth < -0.8,
                      "phase": rng.random(64)[column], "pace": (0.8 + 0.5 * rng.random(64))[column],
                      "from": np.hypot(wide, depth - 1)})
    return {"hero": Hero("lead", 290, 800), "score": Score(), "at": at, "sides": sides,
            "near": near, "body": body, "silk": silk, "bead": bead, "fall": np.sqrt(np.clip(1 - at.up, 0, 1)),
            "nest_at": np.arctan2(nest[:, 2], nest[:, 0]) / (2 * np.pi) % 1, "wake": np.zeros(WORMS),
            "flies": Walkers(cube, 7), "flow": 0.0, "spot": 0.1, "thread": 0.1, "open": 0.0, "part": 0.0,
            "rings": [], "ripples": [], "count": 0}


def render(f, rgb):
    st, k, c, g = f.state, f.knob, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["rings"].clear(), st["ripples"].clear()
        st["wake"][:] = 0
        st["part"] = st["open"] = 0.0
    raging, through = s.storm > 0.5, s.drops >= 2
    scene = s.scene % 4 if raging else 0
    calm = s.calm > 3
    side = st["sides"][(1 if scene == 1 else 3 if scene == 3 else 0) if raging else 0]

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- the water: one face, hard-sided, quicker the further it falls
    up = -1 if through and raging else 1
    st["flow"] += beats * way * up * (0.35 if calm else 0.8)
    ajar = 0.07 + 0.10 * h.level if calm else 0.0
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
    door = side["back"] & (side["wide"] < st["open"])
    if raging:  # its outline: lintel, sill and jambs
        door = door & ((side["wide"] > 0.8) | (np.abs(g.y) > 0.8))
    glow = door * k["door"] * alive * (0.6 + 0.4 * s.ear.thump * s.drive if raging else 0.8)
    rgb += glow[:, None] * c["lamp"]
    st["rings"] = [r + beats * (0.6 + 0.35 * (r + 1.1)) for r in st["rings"] if r < 1.1]
    for r in st["rings"]:
        away = r - side["depth"]
        front = np.clip(1.5 - np.abs(away) / 0.10, 0, 1)
        tail = np.where(away > 0, np.exp(-away / 0.28), 0) * 0.7
        rgb += (front * k["door"])[:, None] * c["lamp"] + (tail * k["door"])[:, None] * c["ember"]

    # --- worms let go and wander when the falls run dry
    if raging and scene == 2:
        st["flies"].move(beats * 0.22 * abs(way))
        dots = st["flies"].light(0.22 + 0.08 * s.ear.thump).max(axis=1) * alive
        rgb += dots[:, None] * c["worm"]
    rgb *= s.light

    # --- the hero: each note wakes one cluster in the roof, and its silk drops
    if h.note:
        st["spot"] = (st["spot"] + 0.19 + 0.25 * h.pitch) % 1
        off = np.abs((st["nest_at"] - st["spot"] + 0.5) % 1 - 0.5)
        st["wake"] = np.maximum(st["wake"], np.clip(1.6 - off / 0.11, 0, 1))
        st["thread"] = min(1.0, st["thread"] + 0.5)
    st["wake"] *= np.exp(-beats / (3.5 if calm else 1.3))
    ease("thread", 0.12, 3.0)
    awake = st["wake"][st["near"]]
    shine = k["worms"] * s.hero_light * alive
    worm = st["body"] * (0.05 + 1.05 * awake) * shine
    hang = (1 - g.up < st["silk"] * st["thread"]) * st["bead"] * (st["silk"] > 0)
    gleam = hang * awake * (1 - side["back"] * raging) * shine
    rgb += worm[:, None] * c["worm"] + (worm ** 3 * 0.45)[:, None] * c["foam"]
    rgb += gleam[:, None] * (0.9 * c["worm"] + 0.3 * c["silk"])
