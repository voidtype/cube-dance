"""A dot-to-dot puzzle book, drawn on the frame in the dark, with one dot that always gets forgotten.

The dots are the eight corners and the middle of every edge. The bass is the pen: each growl joins one
more dot, white-hot at the nib and biro blue behind it. Every puzzle has a last dot the pen misses, and
it waits there in red. In the intro and verses the dots are counted out one a beat, then joined, but the
picture never closes. In a breakdown the lines are rubbed out, the dots come loose and wander off along
the frame, a dashed outline of the answer creeps in, and the red dot stays put, the last light before the drop.

The drop is the forgotten dot at last: two red fuses race from it, both ways round the puzzle, and
meet at the far side. Then pictures get finished: the last dot closes the loop, and it's coloured in
with crayon hatching and kicked about the cube, a new place each beat. Every eight bars the game changes:
one pen, two pens that mirror each other, a sheet of paper pinned through three dots that
hinges as they jump, and a snake that eats dots. Even drops start from two forgotten dots and lay two sheets,
which burn cream where they cross.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "A.M.C - Don't Forget the Dots - 01 - Don't Forget the Dots", "artist": "", "bpm": 175, "seconds": 295}
SWATCHES = {"paper": "#fff0cc", "biro": "#1a34ff", "red": "#ff1022", "orange": "#ff7000",
            "green": "#0fd850", "pink": "#ff2fa0"}
KNOBS = {"dots": Knob(1.0, 0, 1.5), "ink": Knob(1.0, 0.3, 1.5)}
PADS = {"forgotten": Pad("fire", "red"), "new puzzle": Pad("fire", "paper")}

# Closed walks over the corners: a square, a bent book, a hexagon, a chair and a crown
PICTURES = ((0, 1, 5, 7, 3, 2), (0, 1, 3, 2), (0, 1, 3, 7, 6, 4), (0, 1, 3, 2, 6, 7, 5, 4), (0, 1, 5, 7, 3, 2, 6, 4))
CRAYONS = ("orange", "green", "pink")


def setup(cube):
    xyz, corner = np.asarray(cube.xyz), np.asarray(cube.corner_xyz)
    # Every edge as a pencil line: which lights are on it, and how far along
    lines, mids = {}, []
    for a in range(8):
        for d in (4, 2, 1):
            b = a ^ d
            way = corner[b] - corner[a]
            along = (xyz - corner[a]) @ way / (way @ way)
            off = np.linalg.norm(xyz - corner[a] - along[:, None] * way, axis=1)
            idx = np.flatnonzero((off < 0.17) & (along > -0.08) & (along < 1.08))
            lines[a, b] = idx, np.clip(along[idx], 0, 1).astype(np.float32)
            if a < b:
                mids.append((a, b))
    spots = np.concatenate((corner, [(corner[a] + corner[b]) / 2 for a, b in mids]))
    where = {(a, b): 8 + i for i, (a, b) in enumerate(mids)}
    where.update({(b, a): i for (a, b), i in list(where.items())})
    gap = np.linalg.norm(xyz[:, None] - spots[None], axis=2)
    size = np.where(np.arange(20) < 8, 0.24, 0.12)
    st = {"hero": Hero("bass", 60, 420), "score": Score(), "at": Place(cube), "lines": lines, "where": where,
          "spots": spots, "dots": np.clip((size - gap) * 25 + 0.5, 0, 1).astype(np.float32),
          "loose": Walkers(cube, 10), "hatch": (xyz @ np.array([1.0, 0.8, 0.6])).astype(np.float32),
          "flare": np.zeros(10), "number": 0, "raging": False, "pens": 0.0, "jolt": 0.0, "snake": 0.0,
          "snake_to": 0.0, "fuse": 99.0, "turn": 0, "pins": np.array([[0, 7, 10], [3, 12, 5]]), "pin_n": 0,
          "answer": 0.0, "heat": 0.0, "quiet": 0.0, "under": None}
    st["held"] = spots[st["pins"]].copy()
    fresh(st, cube.rng)
    return st


def moved(picture, order, flip):
    """The same picture somewhere else on the cube: swap the axes, then mirror."""
    return [sum(((p >> i) & 1) << order[i] for i in range(3)) ^ flip for p in picture]


def fresh(st, rng):
    """Turn the page."""
    st["number"] += 1
    st["page"] = PICTURES[(st["number"] * 2) % 5]
    st["order"], st["flip"] = rng.permutation(3), int(rng.integers(8))
    st["pen"] = st["to"] = 0.0
    st["kicks"], st["done"] = 0, False
    st["colour"] = CRAYONS[st["number"] % 3]


def draw(rgb, st, walk, pen, tone, tail=None, nib=None, dash=None, mask=None):
    """Ink a closed walk up to ``pen`` edges, optionally only the last ``tail`` of it."""
    pen = float(pen)
    for i in range(len(walk)):
        if pen <= i:
            break
        if tail is not None and pen - i - 1.1 > tail:
            continue
        idx, along = st["lines"][walk[i], walk[(i + 1) % len(walk)]]
        behind = pen - i - along
        lit = np.clip(behind * 25 + 0.5, 0, 1)
        if tail is not None:
            lit = lit * np.clip((tail - behind) * 25, 0, 1)
        if dash is not None:
            lit = lit * (((along * 6 + dash) % 1) < 0.45)
        if mask is not None:
            lit = lit * mask[idx]
        rgb[idx] = np.maximum(rgb[idx], lit[:, None] * tone)
        if nib is not None:
            hot = lit * np.clip(1 - behind / 0.5, 0, 1) ** 1.5
            rgb[idx] = np.maximum(rgb[idx], hot[:, None] * nib)


def path_spots(st, walk):
    out = []
    for i, a in enumerate(walk):
        out += [a, st["where"][a, walk[(i + 1) % len(walk)]]]
    return out


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, rng = st["hero"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(raging=False, fuse=99.0, under=None, jolt=0.0, quiet=0.0, answer=0.0)
        fresh(st, rng)
    alive = min(1.0, 4 * f.energy)
    st["raging"] = s.storm > (0.6 if st["raging"] else 0.72)
    rage = st["raging"]
    st["quiet"] += ((s.drive < 0.5) - st["quiet"]) * (1 - np.exp(-beats / 2))
    quiet = st["quiet"] = float(st["quiet"])
    st["jolt"] = 1.0 if ear.beat else float(st["jolt"] * np.exp(-beats / 0.45))
    st["heat"] = 1.0 if h.note else float(st["heat"] * np.exp(-beats / 0.5))
    if ear.beat:
        st["turn"] += 1  # the hand-drawn hatching is redrawn on each beat
    if f.pad["new puzzle"].pressed:
        fresh(st, rng)
    if s.drop or f.pad["forgotten"].pressed:
        st["fuse"], st["under"] = 0.0, None
        fresh(st, rng)
        st["to"] = 2.0
    st["fuse"] += beats
    even = s.drops > 0 and s.drops % 2 == 0
    game = ((2, 1, 3, 0) if even else (0, 1, 2, 3))[s.scene % 4] if rage else 0
    # A growl joins a dot. If the bass only holds, the beat moves the pen.
    step = h.note or ear.beat and h.since > 0.8 * s.span
    walk = moved(st["page"], st["order"], st["flip"])
    size = len(walk)
    last = size - 0.5  # the dot before home, where the pen stops short
    hot = float((0.55 + 0.45 * max(h.level, st["heat"])) * k["ink"])
    pulse = 0.35 + 0.65 * st["jolt"] if s.drive > 0.5 else 0.65 + 0.35 * float(np.sin(f.t * 2.2))

    # --- the drop: fuses from the forgotten dot --------------------------------------
    if st["fuse"] < 3:
        ring = moved(PICTURES[3], st["order"], st["flip"])
        head = 1.7 + 1.15 * st["fuse"]  # lit on the first frame, meeting after two beats
        tone = c["red"] * 1.1
        for way in ((0, 1), (7, 6)) if even else ((0, 1),):
            for back in way[:1] + (None,):
                lap = [p ^ way[0] for p in ring]
                lap = lap if back is not None else lap[:1] + lap[:0:-1]
                draw(rgb, st, lap, min(head, 4.0), tone, tail=max(0.0, 4.2 - 2.6 * max(0, head - 4)), nib=c["paper"])
        meet = float(np.clip(1 - np.abs(st["fuse"] - 2.1) / 0.6, 0, 1))
        rgb += (st["dots"][:, ring[4]] * meet)[:, None] * c["paper"]
        if even:
            rgb += (st["dots"][:, ring[4] ^ 7] * meet)[:, None] * c["paper"]
    elif quiet < 0.6:
        play = 1 - quiet / 0.6
        layer = np.zeros_like(rgb)
        if game in (0, 1):
            # --- the puzzle ------------------------------------------------------------
            counting = not rage and st["pen"] == 0 and st["kicks"] < 2 * size
            if st["done"]:
                if ear.beat:
                    st["kicks"] += 1
                    st["flip"] ^= (1, 4, 2)[st["kicks"] % 3]  # kicked to another side
                    if st["kicks"] >= 8:
                        st["under"] = moved(st["page"], st["order"], st["flip"] ^ 7), st["colour"]
                        fresh(st, rng)
                    walk = moved(st["page"], st["order"], st["flip"])
                    size = len(walk)
            elif counting:
                st["kicks"] += int(ear.beat)
            elif step:
                if st["to"] < last - 0.01:
                    st["to"] += 0.5
                elif rage:  # don't forget the last one
                    st.update(done=True, kicks=0, jolt=1.0)
                else:
                    st["kicks"] += 1
                    if st["kicks"] > 2 * size + 8:
                        fresh(st, rng)
                        walk = moved(st["page"], st["order"], st["flip"])
                        size, last = len(walk), len(walk) - 0.5
            st["pen"] += (st["to"] - st["pen"]) * (1 - np.exp(-beats / 0.1))
            spots = path_spots(st, walk)
            hatch = ((st["hatch"] * 2.1 + 0.37 * st["turn"]) % 1.0) < 0.62
            if rage and st["under"] and not st["done"]:  # the last picture shows through the page
                old, crayon = st["under"]
                draw(layer, st, old, 9, c[crayon] * (0.22 + 0.45 * st["jolt"]), mask=hatch)
            if st["done"]:
                draw(layer, st, walk, size + 1, c[st["colour"]] * (0.5 + 0.7 * st["jolt"]), mask=hatch)
                rim = st["dots"][:, walk].max(axis=1)
                layer = np.maximum(layer, (rim * (0.25 + 0.75 * st["jolt"]))[:, None] * c["paper"])
            else:
                shown = min(len(spots) - 1, st["kicks"]) if counting else len(spots) - 1
                new = shown - 1 if counting else -1
                glows = np.zeros(20, np.float32)
                for i in range(shown):  # dots still to join, and the ones just counted
                    if i > 2 * st["pen"] or counting:
                        glows[spots[i]] = 0.30 + 0.7 * st["jolt"] * (i == new or i == int(2 * st["to"]) + 1)
                layer += (st["dots"] @ glows * k["dots"])[:, None] * c["paper"]
                pens = [walk] + ([[p ^ 7 for p in walk]] if game == 1 else [])
                for j, path in enumerate(pens):
                    ink = (c["biro"], c[st["colour"]])[j] * ((0.8 if rage else 0.5) + 0.4 * st["jolt"])
                    draw(layer, st, path, st["pen"], ink, nib=c["paper"] * hot)
                    if j:
                        layer = np.maximum(layer, st["dots"][:, path_spots(st, path)[-1], None] * c["red"] * pulse)
                if not counting or shown == len(spots) - 1:
                    layer = np.maximum(layer, st["dots"][:, spots[-1], None] * c["red"] * pulse)
        elif game == 2:
            # --- a sheet of paper pinned through three dots ------------------------------
            if step:
                st["pin_n"] += 1
                for sheet in range(2):
                    free = [i for i in range(20) if i not in st["pins"][sheet]]
                    st["pins"][sheet, st["pin_n"] % 3] = rng.choice(free)
            st["held"] += (st["spots"][st["pins"]] - st["held"]) * (1 - np.exp(-beats / 0.16))
            both = []
            for sheet in range(2 if even else 1):
                a, b, d = st["held"][sheet]
                n = np.cross(b - a, d - a)
                n = n / (np.linalg.norm(n) + 1e-3)
                off = np.abs(f.cube.xyz @ n.astype(np.float32) - float(a @ n))
                lit = np.clip((0.24 + 0.12 * st["jolt"] - off) * 25, 0, 1) * np.float32(n @ n > 0.5)
                both.append(lit)
                layer = np.maximum(layer, lit[:, None] * (c["biro"], c["pink"])[sheet] * (0.7 + 0.5 * st["jolt"]))
                for i, p in enumerate((a, b, d)):
                    pin = np.square(f.cube.xyz - p.astype(np.float32)).sum(axis=1) < 0.23**2
                    tone = c["paper"] * hot if i == st["pin_n"] % 3 else c["red"] * 0.8
                    layer[pin] = tone
            if even:
                layer = np.maximum(layer, (both[0] * both[1] * hot)[:, None] * c["paper"])
        else:
            # --- a snake that eats the dots ---------------------------------------------
            ring = moved(PICTURES[4], st["order"], st["flip"])
            if step:
                st["snake_to"] += 0.5
            st["snake"] += (st["snake_to"] - st["snake"]) * (1 - np.exp(-beats / 0.12))
            head = st["snake"] % 8
            for flip, tone in ((0, c["green"]), (7, c["orange"])):
                path = [p ^ flip for p in ring]
                for pen in (head, head + 8) if head < 2.75 else (head,):
                    draw(layer, st, path, pen, tone * (0.65 + 0.5 * st["jolt"]), tail=2.75, nib=c["paper"] * hot)
                    food = [spot for i, spot in enumerate(path_spots(st, path)) if 0.3 < (i / 2 - head) % 8 < 2.2]
                layer = np.maximum(layer, (st["dots"][:, food].max(axis=1) * 0.45)[:, None] * c["paper"])
        rgb += layer * play

    # --- the breakdown: loose dots, and the answer in dashes ------------------------------
    if quiet > 0.02 and st["fuse"] > 3:
        lift = ear.lift
        st["loose"].move(np.full(10, beats * (0.10 + 0.35 * lift)) * (0.6 + 0.13 * np.arange(10)))
        if h.note or ear.kick:
            st["flare"][int(rng.integers(10))] = 1.0
        st["flare"] *= np.exp(-beats / 1.5)
        st["answer"] = min(8.0, st["answer"] + beats / 4)
        answer = moved(PICTURES[4], st["order"], st["flip"])
        draw(rgb, st, answer, st["answer"], c["biro"] * 0.5 * quiet, dash=-0.04 * s.calm)
        drift = st["loose"].light(0.36)
        rgb[:] = np.maximum(rgb, (drift @ (0.28 + 0.72 * st["flare"]).astype(np.float32)).clip(0, 1)[:, None] * c["paper"] * quiet)
    else:
        st["answer"] = 0.0
    alive = float(alive)
    rgb *= float(s.light) * alive
    if quiet > 0.02 and st["fuse"] > 3:  # the one they forgot, last to go
        home = moved(PICTURES[3], st["order"], st["flip"])[0]
        rgb[:] = np.maximum(rgb, (st["dots"][:, home] * (0.5 + 0.5 * pulse) * quiet * s.hero_light * alive)[:, None] * c["red"])
    f.light("forgotten", c["red"], pulse)
