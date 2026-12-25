"""A ghost you only see as missing light. Thin violet lines are strung on the frame, and a dark ball
haunts them: whatever it passes is wiped out, and grows back only a few beats behind it. The lead makes
it lunge, and the raw ends of the lines it has just bitten through burn pale for as long as the note holds.
Intro: two posts, then more, being eaten. Breakdown: a few dim threads and one huge slow absence.
First drop: the ghost bursts out of the middle and eats the cube to its corners, then shrinks into a
hunting pack while the lines stream. Second drop: phantom sight. The lines are almost gone and you see
only what is inside the ghosts, in its own cold green. Odd drops eat, even drops see.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Phantom Sight", "artist": "KOAN Sound", "bpm": 135.0, "seconds": 288}
SWATCHES = {"violet": "#8420ff", "deep": "#4a10e0", "raw": "#ffd9f2", "sight": "#18ffb0"}
KNOBS = {"ghost": Knob(1.0, 0.5, 1.6), "wake": Knob(1.0, 0.2, 2.5)}
PADS = {"burst": Pad("fire", "raw"), "sight": Pad("hold", "sight")}
PACK = 4


def setup(cube):
    at = Place(cube)
    # Which strip of its edge or corner each light is on, so a line can be one strip thin
    rank, seen = np.zeros(cube.n, int), {}
    for part in cube.runs:
        key = (bool(at.corner[part.start]), int(at.near[part.start] if at.corner[part.start] else at.edge[part.start]))
        rank[part] = seen.get(key, 0)
        seen[key] = rank[part.start] + 1
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    along = np.take_along_axis(cube.xyz, axis[:, None], 1)[:, 0]
    x, y, z = at.x, at.y, at.z
    # The ways the lines can be strung: a stair of three edges, two rings, four posts, one face and its far rail
    sets = np.stack([np.isin(at.edge, (0, 1, 2)), np.isin(at.edge, (2, 4)), axis == 1, np.isin(at.edge, (3, 4, 8, 9)),
                     axis != 1, np.isin(at.edge, (0, 1, 2, 5, 6, 8)), (z > 0.8), np.ones(cube.n, bool)])
    return {"at": at, "hero": Hero("lead", 330, 900), "score": Score(), "walk": Walkers(cube, PACK),
            "xyz": cube.xyz.astype(np.float32), "r0": np.linalg.norm(cube.xyz, axis=1), "rank": rank,
            "along": along.astype(np.float32), "sets": sets.astype(np.float32), "where": None,
            "gone": np.full(cube.n, 99.0, np.float32), "lunge": 0.0, "burst": 99.0, "flow": 0.0, "kick": 0.0}


def render(f, rgb):
    st = f.state
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    beats = f.dt / s.span
    if f.discontinuity:
        st["gone"][:] = 99.0
        st["where"], st["burst"] = None, 99.0
    if h.note:
        st["lunge"] = 1.0
    if s.ear.kick:
        st["kick"] = 1.0
    if s.drop or f.pad["burst"].pressed:
        st["burst"] = 0.0
    st["lunge"] *= np.exp(-beats / 0.35)
    st["kick"] *= np.exp(-beats / 0.3)
    st["burst"] += beats
    storm = s.storm > 0.5
    calm = s.calm > 4 and not storm
    seeing = f.pad["sight"].held or storm and s.drops > 0 and s.drops % 2 == 0

    # The pack walks the frame, cutting corners like something with no bones
    pace = 0.05 if calm else 0.30 if storm else 0.13
    st["walk"].move(beats * (pace + 1.1 * st["lunge"]) * np.array([1, 0.8, 1.15, 0.9]))
    goal = st["walk"].at
    if st["where"] is None:
        st["where"] = goal.copy()
    st["where"] += (goal - st["where"]) * (1 - np.exp(-beats / 0.35))
    count = 1 if calm else PACK if seeing else 3 if storm else 1 + min(1, s.opened // 64)
    size = (1.15 if calm else 0.52 if storm else 0.68) * f.knob["ghost"] * (1 + 0.35 * st["kick"] * (not calm))
    near = np.full(len(rgb), 9.0, np.float32)
    for spot in st["where"][:count]:
        d = st["xyz"] - spot.astype(np.float32)
        near = np.minimum(near, np.sqrt(np.einsum("ij,ij->i", d, d)))
    near -= size
    # The burst: a hole from the middle out to the corners and back
    b = st["burst"]
    if b < 8:
        reach = 1.2 + 0.85 * min(1, b / 0.5) if b < 4 else 2.05 - 0.95 * (b - 4) / 4
        near = np.minimum(near, st["r0"] - reach)
    gone = st["gone"]
    gone += beats
    gone[near < 0] = 0.0
    wake = (0.6 if storm else 1.2) * f.knob["wake"]
    there = (gone > wake).astype(np.float32)

    # The lines
    if storm:
        pick = (7, 5, 4, 3)[s.scene % 4]
        thin = st["rank"] < 9
    elif calm:
        pick, thin = (2, 5)[s.scene % 2], st["rank"] % 3 != 1
    else:
        act = s.opened // 32
        pick = (1, 0, 2, 3)[act] if act < 4 and not s.drops else (2, 5, 4, 6)[s.scene % 4]
        thin = (st["rank"] % 3 != 1) | (act > 1)
    line = st["sets"][pick] * thin
    st["flow"] = (st["flow"] + beats * (0.5 if storm else 0.12)) % 1.0
    if not calm:  # the bass frays each line into dashes that stream
        gap = (0.3 if storm else 0.2) * min(1.0, s.ear.rumble)
        line = line * ((st["along"] / 0.52 + st["flow"]) % 1.0 >= gap)
    c = f.colour
    bright = 0.6 if calm else 0.7 + 0.3 * st["kick"]
    bright *= 1 - 0.35 * h.shine
    alive = 0.45 + 0.55 * min(1.0, f.energy * 2.5)
    if seeing and b > 4:
        # Only what's inside a ghost can be seen: every strip of it, in hard slices
        body = (near < 0) * ((st["along"] / 0.17 - 2 * st["flow"]) % 1.0 < 0.6)
        rgb += (body * (0.55 + 0.45 * st["kick"]) * alive)[:, None] * c["sight"]
        rgb += (line * (near > 0.5) * 0.16 * alive)[:, None] * c["deep"]
    else:
        tint = c["deep"] + (c["violet"] - c["deep"]) * (0.3 if calm else 1.0)
        rgb += (line * there * bright * alive)[:, None] * tint
    rgb *= s.light

    # The hero: the bitten ends burn on every strip, so the ghost's outline shows only while it sings
    glow = max(h.shine * h.level, st["lunge"])
    if b < 4:
        glow = max(glow, 1 - b / 4)
    wide = 0.07 + 0.13 * st["lunge"]
    ends = (near >= 0) & (near < wide) & (st["sets"][7 if storm or calm else pick] > 0)
    rgb += (ends * glow * s.hero_light)[:, None] * c["raw"]
