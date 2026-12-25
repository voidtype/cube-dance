"""A lichen colony seen under a lens. The frame is cracked into about a hundred crooked living cells with
black seams between them, and nothing is ever drawn smaller, softer or smoother than a cell.

Hypha: the intro is one thread that feels its way along the bare frame, a cell a beat, behind a solid bright tip that
    never goes out: acid in a verse, spore pale in winter.
Cup: the growling bass is a fruiting cup, a pale rim round a yellow heart. It swells cell by cell with
the growl and opens somewhere new on each note. Everything else dims for it.
Contagion: a cell infects its neighbours, burns acid green, blinks against them, rusts and dies, so
growth crosses the cube as a ragged band with rust and then nothing behind it.
Winter: in a breakdown only a few rusted cells smoulder, and grey-green spores wander the frame.
Drop: patient zero. One corner bursts and the band eats the cube from there. On the second drop a rival
violet species comes from the far corner, and cells they both want burn pale. The third has four colonies.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Vorso - IV - 01 - IV", "artist": "", "bpm": 132, "seconds": 452}
SWATCHES = {"acid": "#6dff00", "moss": "#12b31c", "rust": "#b32a00", "heart": "#ffc400", "rim": "#eaffc0",
            "spore": "#7fd6b0", "rival": "#8a1cff"}
KNOBS = {"growth": Knob(1.0, 0.4, 2.0), "cup": Knob(1.0, 0.3, 1.6), "rust": Knob(1.0, 0, 1.6)}
PADS = {"infect": Pad("fire", "acid"), "rival": Pad("fire", "rival"), "winter": Pad("hold", "spore")}
CELL = 0.27  # metres


def setup(cube):
    rng, xyz = cube.rng, cube.xyz
    # Cells: seeds that keep their distance, then every light joins its nearest one
    seeds, free = [], np.ones(cube.n, bool)
    for i in rng.permutation(cube.n):
        if free[i]:
            seeds.append(i)
            free &= np.linalg.norm(xyz - xyz[i], axis=1) > CELL * rng.uniform(0.75, 1.15)
    mid = xyz[seeds]
    gap = np.sqrt(np.maximum(0, (xyz**2).sum(1)[:, None] + (mid**2).sum(1) - 2 * xyz @ mid.T))
    two = np.argpartition(gap, 1, axis=1)[:, :2]
    two = np.take_along_axis(two, np.argsort(np.take_along_axis(gap, two, 1), axis=1), 1)
    d1, d2 = (gap[np.arange(cube.n), two[:, j]] for j in (0, 1))
    m = len(seeds)
    # Steps from any cell to any other, through cells that touch
    hop = np.where(np.linalg.norm(mid[:, None] - mid[None], axis=2) < CELL * 0.8, 1.0, 99.0)
    close = d2 - d1 < 0.06
    hop[two[close, 0], two[close, 1]] = hop[two[close, 1], two[close, 0]] = 1
    np.fill_diagonal(hop, 0)
    link, seen = (hop == 1).astype(np.float32), hop == 0
    edge, far = seen, 0
    while edge.any():  # step outwards from every cell at once
        far += 1
        edge = (edge.astype(np.float32) @ link > 0) & ~seen
        hop[edge] = far
        seen = seen | edge
    corner = [int(np.linalg.norm(mid - c, axis=1).argmin()) for c in cube.corner_xyz]
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": Place(cube),
            "cell": two[:, 0], "body": (d2 - d1 > 0.032).astype(np.float32), "m": m, "hop": hop,
            "corner": corner, "rag": rng.uniform(-0.9, 0.9, (8, m)), "odd": rng.integers(0, 2, m),
            "luck": rng.random(m), "mid": mid, "walk": Walkers(cube, 7),
            "waves": [], "threads": [[corner[0]], [corner[3]], [corner[5]]], "cup": corner[6], "size": 0.0,
            "old": [], "pulse": 0, "winter": 0.0, "dim": 1.0, "last": 0, "wait": 0.0}


def infect(s, cell, species=0, reach=99.0, speed=3.5, age=0.0):
    """Start a colony. Its raggedness is its own, so no two bands look the same."""
    s["waves"] = s["waves"][-11:] + [[age, s["hop"][cell] + s["rag"][len(s["waves"]) % 8] * (s["hop"][cell] > 0),
                                      species, reach, speed]]


def elsewhere(s, rng, cell, near=9, far=20):
    ok = np.flatnonzero((s["hop"][cell] >= near) & (s["hop"][cell] <= far))
    return int(rng.choice(ok)) if len(ok) else cell


def render(f, rgb):
    st, k, c, rng = f.state, f.knob, f.colour, f.cube.rng
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["waves"], st["old"] = [], []
        st["threads"] = [t[-1:] for t in st["threads"]]
    calm = 1 - s.drive if not f.pad["winter"].held else 1.0
    calm = float(np.clip(1.6 * calm - 0.4, 0, 1)) * (1 - 0.85 * min(1.0, 1.6 * ear.rumble) * (not f.pad["winter"].held))
    st["winter"] += (calm - st["winter"]) * (1 - np.exp(-dt / (1.5 if calm > st["winter"] else 0.3)))
    winter = st["winter"] * (1 - (s.since < 16))
    corner, hop, m = st["corner"], st["hop"], st["m"]
    kind = (max(s.drops, 1) - 1) % 3  # one colony, two rivals, four at once

    # --- who gets infected ------------------------------------------------------
    if s.drop:
        st["waves"], st["old"] = [], []
        zero = [(corner[5], 0)] if kind == 0 else [(corner[2], 0), (corner[5], 1)] if kind == 1 else \
            [(corner[0], 0), (corner[3], 1), (corner[5], 1), (corner[6], 0)]
        for cell, who in zero:
            infect(st, cell, who, speed=3.5 if kind < 2 else 3.0, age=2.4 if kind == 0 else 1.6)
        st["pulse"], st["cup"] = 0, corner[2 if kind == 0 else 7]
    elif ear.beat:
        st["pulse"] += 1
        n = st["pulse"]
        if s.storm > 0.5:
            scene = (s.scene + kind) % 3
            if scene == 0 and n % 4 == 0:  # the band again, from the next corner
                infect(st, corner[(5 + 3 * (n // 4)) % 8], (n // 4) % 2 if kind else 0)
            elif scene == 1 and n % 2 == 0:  # outbreaks all over, small and quick
                infect(st, int(rng.integers(m)), int(kind and n % 4 == 0), reach=5, speed=2.2)
            elif scene == 2 and n % 6 == 0:  # two opposite corners, to meet in the middle
                a = (n // 6 * 3) % 8
                infect(st, corner[a], 0)
                infect(st, corner[a ^ 7], 1 if kind else 0)
        elif winter < 0.6:
            if n % 8 == 0 and s.opened > 16:  # the tip spreads out where it is
                infect(st, st["threads"][n // 8 % (1 + min(2, s.opened // 48))][-1], 0, reach=5, speed=1.2)
    st["wait"] += beats
    if s.storm <= 0.5 and (ear.beat or st["wait"] > 1.6):  # with no beat to follow it still feels its way
        st["wait"] = 0.0
        for t in st["threads"][:1 + min(2, s.opened // 48) if winter < 0.6 else 1]:
            step = np.flatnonzero(hop[t[-1]] == 1)
            fresh = [j for j in step if j not in t and min((hop[j][q] for q in t[-4:-1]), default=2) > 1]
            t.append(int(rng.choice(fresh if fresh else step)))
            del t[:-9]
    if f.pad["infect"].pressed:
        infect(st, int(rng.integers(m)))
    if f.pad["rival"].pressed:
        infect(st, corner[int(rng.integers(8))], 1)

    # --- the colony. Every cell shows the latest thing it caught --------------------
    look = np.zeros((m, 3), np.float32)
    when = np.full((2, m), 99.0)
    for w in st["waves"]:
        w[0] += beats * k["growth"]
        u = w[0] - np.maximum(w[1], 0) / w[4]  # beats since this cell caught it
        u = np.where((u > 0) & (w[1] < w[3]), u, 99.0)
        when[w[2]] = np.minimum(when[w[2]], u)
    st["waves"] = [w for w in st["waves"] if w[0] < min(w[3], 45) / w[4] + 5]
    u = when.min(axis=0)
    rival = (when[1] < when[0])[:, None]
    blink = np.where((st["odd"] + ear.beats) % 2 == 0, 1.0, 0.30)
    fresh = u < 0.7
    grown = (u >= 0.7) & (u < 2.5)
    dying = (u >= 2.5) & (u < 4.5) & (st["luck"] < 0.75)
    young = np.where(rival, c["rival"], c["acid"])
    old = np.where(rival, c["rival"] * 0.5, c["moss"])
    burst = s.since < 8  # a new colony is all alive: solid and bright behind its front
    if burst:
        old, blink = young, np.maximum(blink, 0.7)
    look += young * fresh[:, None]
    look += old * (grown * blink)[:, None]
    look += c["rust"] * (dying * np.clip((4.5 - u) / 2, 0, 1) * 0.8 * k["rust"])[:, None]
    fight = (np.abs(when[0] - when[1]) < 0.7) & (u < 1.6)
    look[fight] = c["rim"] * (0.55 + 0.45 * ear.thump)

    # --- hyphae ------------------------------------------------------------------
    bare = (1 - s.storm) * (1 - 0.6 * winter)
    if bare > 0.02:
        for t in st["threads"][:1 + min(2, s.opened // 48)]:
            for back, cell in enumerate(t[::-1]):
                tone = c["acid"] * (0.55 + 0.45 * ear.thump) if back == 0 else c["moss"] * (1.0 - 0.09 * back)
                look[cell] = np.maximum(look[cell], tone * bare)

    # --- winter -------------------------------------------------------------------
    if winter > 0.01:
        breath = np.clip(np.sin(f.t * (0.35 + 0.5 * st["luck"]) + 40 * st["luck"]) * 2 - 0.9, 0, 1)
        few = (st["luck"] * 7.3 % 1.0) < 0.20 + 0.25 * ear.lift
        look += c["rust"] * (breath * few * 0.55 * winter * k["rust"])[:, None]
        st["walk"].move(beats * (0.10 + 0.25 * ear.lift))
        gap = np.linalg.norm(st["mid"][:, None] - st["walk"].at[None], axis=2)
        here = np.zeros(m)
        here[gap.argmin(axis=0)] = 1.0  # a spore sits in one cell at a time
        look += c["spore"] * (here * 0.75 * winter)[:, None]
    st["dim"] += ((1 - (0.15 if burst else 0.5) * min(1.0, st["size"] / 2)) - st["dim"]) * (1 - np.exp(-dt / 0.08))
    look *= st["dim"] * s.light * alive
    lead = (1 - s.storm) * s.hero_light * max(alive, 0.6)
    if lead > 0.02:  # the first tip is one solid patch that lasts through quiet parts and into the dark
        tip = hop[st["threads"][0][-1]]
        tone = c["acid"] * (1 - winter) + c["spore"] * winter
        look[tip <= 2] = np.maximum(look[tip <= 2], tone * lead * (0.8 + 0.2 * ear.thump))
        look[tip == 0] = np.maximum(look[tip == 0], c["rim"] * lead)

    # --- the cup --------------------------------------------------------------------
    st["last"] += beats
    if (h.note and st["last"] > 0.9 or st["last"] > 8) and not s.since < 0.5:
        st["old"] = st["old"][-2:] + [[0.0, st["cup"], st["size"]]]
        st["cup"], st["last"], st["size"] = elsewhere(st, rng, st["cup"]), 0.0, 0.6
    want = np.clip(1.5 * h.level - 0.4, 0, 1) * (3.0 + 2.2 * h.pitch + 0.8 * s.storm) * k["cup"] * f.size
    st["size"] += (want - st["size"]) * (1 - np.exp(-dt / (0.05 if want > st["size"] else 0.16)))
    for one in st["old"]:  # the last ones shrivel
        one[0] += beats
        left = hop[one[1]] <= one[2] * (1 - one[0] / 1.5)
        look[left] = np.maximum(look[left], c["rust"] * 0.8 * s.hero_light * alive)
    st["old"] = [one for one in st["old"] if one[0] < 1.5]
    if st["size"] > 0.4:
        far = hop[st["cup"]]
        edge = round(st["size"])
        glow = s.hero_light * alive * min(1.0, 0.45 + 0.6 * h.level)
        look[far < edge] = c["heart"] * glow * 0.85
        look[far == edge] = c["rim"] * glow
        look[far == edge + 1] = 0  # a black moat, so it stands clear of the colony
    rgb += look[st["cell"]].astype(np.float32) * st["body"][:, None]
    f.light("infect", c["acid"], 0.3 + 0.7 * ear.thump)
