"""A pickpocket double act works the street that runs round the cube's front.

A clumsy mustard lump lurches along on the kick and walks into passers-by in long coats of oxblood, petrol
and lilac. Right behind him is his partner: a thin black gap with hard sides, only seen because it cuts the
light. On each word of the singer somebody gets bumped, their coat empties to an outline, and a silver light
hops off to one front corner. The lights go out for a beat, and the drop finds the loot: a glittering heap in that
corner, with everybody's white pocket linings hanging out. After that the act goes on in four turns: the heap,
the chase (everyone after the thieves, doubling back on the snare), the toss (the heap is thrown from one
front corner to the other on the kick) and the two takes (half the street mustard, half stolen, swapping over).
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Two Takes It (feat. Carmen Castro)", "artist": "Mr. Oizo/Carmen Castro", "bpm": 115.0, "seconds": 141}
SWATCHES = {"mustard": "#f0a000", "silver": "#cfe0ff", "oxblood": "#c0102c", "petrol": "#007f96",
            "lilac": "#8a4be0", "street": "#4a1238", "lining": "#fff2dc"}
CROWD = 4
STEPS = 100  # the street is painted flat first, this fine to an edge, then wrapped round the frame
LOOT = 1.0  # the front corner, bottom right, as a place on the street


def setup(cube):
    at = Place(cube)
    # The street: once round the front square, 0 to 4, an edge each. Bottom, right, top, left.
    # The back only sees his lantern. The rails that join them belong to the corners.
    x, y = at.x, at.y
    side = np.argmin(np.stack((1 + y, 1 - x, 1 - y, 1 + x)), axis=0)
    way = np.choose(side, ((1 + x) / 2, (1 + y) / 2, (1 - x) / 2, (1 - y) / 2))
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(), "at": at,
        "u": np.arange(4 * STEPS, dtype=np.float32) / STEPS, "spot": ((side + way) * STEPS).astype(int) % (4 * STEPS),
        "near": np.clip(0.75 + 1.2 * at.z, 0, 1).astype(np.float32),
        "coin": cube.rng.random(cube.n // 9 + 1)[np.arange(cube.n) // 9].astype(np.float32),
        "heap": [(np.linalg.norm(cube.xyz - cube.corner_xyz[c], axis=1)).astype(np.float32) for c in (5, 1)],
        "lump": 0.3, "to": 0.3, "gap": 3.8, "crowd": np.arange(CROWD) * 4 / CROWD + 0.35, "jolt": np.zeros(CROWD),
        "robbed": np.zeros(CROWD), "loot": [], "way": 1.0, "speed": 0.1, "side": 0.0, "goal": 0.0, "take": 0.0,
        "pile": 0.0, "clink": 0.0, "grab": 0.0, "bump": 0.0, "shy": 0.0,
    }


def ring(a, b):
    """How far apart two places on the street are, with a sign."""
    return (a - b + 2) % 4 - 2


def render(f, rgb):
    st, c = f.state, f.colour
    h, u, near = st["hero"], st["u"], st["near"]
    road = np.zeros((len(u), 3), np.float32)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["loot"].clear()
        st["robbed"][:] = 0
    on = s.drops > 0 and s.drive > 0.3
    scene = s.scene % 4 if on else -1
    lap = s.scene // 4  # the act comes round again with a second thief

    def fade(name, length):
        st[name] *= np.exp(-beats / length)

    for name, length in (("clink", 0.5), ("grab", 0.7), ("bump", 0.35), ("shy", 0.4)):
        fade(name, length)

    # --- who is where ------------------------------------------------------------------
    if ear.beat:
        st["to"] += st["way"] * (0.62 if scene == 1 else 0.34)
        st["bump"] = 1.0
        st["goal"] = 1.0 - st["goal"]
    if ear.snap:
        st["shy"] = 1.0
        if scene == 1 and ear.beats % 4 == 3:
            st["way"] *= -1  # they double back
    if scene != 1:
        st["way"] = 1.0
    st["lump"] += (st["to"] - st["lump"]) * (1 - np.exp(-beats / 0.16))
    st["take"] += (st["goal"] - st["take"]) * (1 - np.exp(-beats / 0.10))
    lump = st["lump"] + 0.05 * np.sin(9 * st["bump"]) * st["bump"]
    st["speed"] += ((0.55 * st["way"] if scene == 1 else -0.10) - st["speed"]) * (1 - np.exp(-beats / 0.3))
    crowd = st["crowd"] = st["crowd"] + beats * st["speed"]
    st["jolt"] *= np.exp(-beats / 0.4)
    st["robbed"] = np.maximum(0, st["robbed"] - beats / 3)
    if h.note:
        # The nearest one ahead who still has something
        victim = int(np.argmin(np.abs(ring(crowd, lump + 0.25)) + 3 * (st["robbed"] > 0.4)))
        st["robbed"][victim] = st["jolt"][victim] = st["grab"] = 1.0
        st["loot"] = st["loot"][-1:] + [[float(crowd[victim] % 4), 0.0]]
        st["gap"] = float(crowd[victim])
    st["gap"] += ring(lump - 0.42 * st["way"], st["gap"]) * (1 - np.exp(-beats / 0.45))

    # --- the street --------------------------------------------------------------------
    calm = 0.0 if on else 1.0
    lamp = np.clip(1.25 - np.abs(ring(u, lump)) / (0.55 + 0.25 * st["bump"]), 0, 1)  # his lantern
    road += c["mustard"] * (0.26 * lamp * (0.5 + 0.9 * st["bump"]) * alive)[:, None]

    # Coats: a long block each. Robbed, there's only the outline and a pocket lining.
    tones = (c["oxblood"], c["petrol"], c["lilac"])
    half = (0.17 if calm else 0.24) + 0.07 * st["shy"]
    show = CROWD // 2 if calm else CROWD
    for i in range(show):
        off = np.abs(ring(u, crowd[i] + 0.13 * st["jolt"][i] * st["way"]))
        body = off < half
        seam = off > half - 0.05
        empty = min(1.0, 2 * st["robbed"][i]) if scene != 0 else 1.0
        fill = np.where(seam, 1.0, 1.0 - 0.9 * empty) * body
        road += tones[i % 3] * (fill * alive * (0.75 + 0.5 * st["jolt"][i]))[:, None]
        if empty > 0.1:  # the linings flap out on the snare and hang between
            flap = np.abs(off - 0.10) < 0.035 + 0.045 * st["shy"]
            road += c["lining"] * (flap * empty * alive * (0.35 + 0.65 * st["shy"]))[:, None]
        else:
            pin = off < 0.028  # their little silver light
            road[pin] = c["silver"] * (0.9 * alive)

    if scene == 3:  # take one, take two: half the street is him, half is what's gone
        swing = (u + 2 * st["take"] + 0.5) % 4
        his = swing < 2
        bars = (swing * 3) % 1 < 0.62 + 0.3 * st["bump"]
        road *= np.where(his, 0.12, 1.0)[:, None]
        road += c["mustard"] * (his * bars * alive * (0.55 + 0.45 * st["bump"]))[:, None]
    # The lump himself
    wide = 0.17 + 0.09 * st["bump"] + 0.10 * (1 - calm)
    m = np.clip((wide - np.abs(ring(u, lump))) * 25, 0, 1)
    road *= (1 - m)[:, None]
    road += c["mustard"] * (m * alive * (0.8 + 0.4 * st["bump"]))[:, None]
    lantern = c["mustard"] * (0.7 * m * alive)[:, None]

    # --- the thief: a hole in all of it ----------------------------------------------------
    holes = [st["gap"]] + ([st["gap"] + 2] if lap % 2 and on else [])
    for hole in holes:
        off = np.abs(ring(u, hole))
        road *= np.clip((off - 0.11 - 0.05 * st["grab"]) * 40, 0, 1)[:, None]
    road *= s.light * (1 - 0.35 * h.shine * (scene != 0))

    # --- what the singer loses --------------------------------------------------------------
    for one in st["loot"]:
        one[1] += beats
        if one[1] < 1.5:
            go = np.clip(one[1] / 1.2, 0, 1) ** 1.6
            way = ring(LOOT, one[0])
            spot = one[0] + way * go
            off = ring(u, spot) * (1 if way >= 0 else -1)
            head = np.abs(off) < 0.10
            tail = np.clip(1 + off / (0.10 + 0.35 * go), 0, 1) * (off < 0)
            flare = np.abs(ring(u, one[0])) < 0.24
            road += c["silver"] * ((1.2 * head + 0.55 * tail + 0.9 * flare * np.exp(-one[1] / 0.2))
                                  * alive * s.hero_light)[:, None]
        elif one[1] - beats < 1.5:
            st["clink"] = 1.0
    st["loot"] = [one for one in st["loot"] if one[1] < 1.6]

    # Wrap it round the frame: the street in front, only his lantern at the back
    front = road[st["spot"]] * near[:, None]
    back = lantern[st["spot"]] * (1 - near)[:, None]
    rgb += front + back * s.light

    # --- the heap: solid, on top, and he never quite covers it ---
    if on:
        burst = np.exp(-s.since / 2.5) * min(1.0, 4 * s.since)
        roll = (st["coin"] + 0.381966 * ear.beats) % 1.0  # the coins turn over on the beat
        shine = np.where(roll < 0.62, 0.35 + 0.65 * (roll < 0.25), 0.04)
        size = 1.05 + 0.45 * ear.thump + 1.5 * burst + 0.35 * st["clink"]
        if scene == 0:
            size += 0.65
            sizes = (size, 0.0)
        elif scene == 2:
            sizes = (0.4 + 1.9 * (1 - st["take"]), 0.4 + 1.9 * st["take"])
        else:
            sizes = (0.75 + 0.3 * ear.thump, 0.0)
        for far, r in zip(st["heap"], sizes):
            if r > 0:
                m = np.clip((r - far) * 14, 0, 1)
                rgb *= (1 - 0.9 * m)[:, None]
                rgb += c["silver"] * (m * shine * alive * s.light * (0.75 + 0.35 * ear.thump))[:, None]
        if scene == 2:  # in the air: over the top on the way there, along the pavement on the way back
            move = 1 - abs(2 * st["take"] - 1)
            x, y = st["at"].x, st["at"].y
            path = np.abs(x - (1 - 2 * st["take"])) < 0.30
            rgb += c["silver"] * (path * (y > 0.7) * move * near * s.light)[:, None]
