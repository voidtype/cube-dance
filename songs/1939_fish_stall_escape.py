"""An octopus leaving its tank at the fish stall. One mottled rust arm feels over the top rail, then another, then the
soft body follows, squeezing down to a single strip to get round a corner. Every bass note sends one arm out to a new
rail, and an arm takes the colour of whatever it touches: brine, ice, straw or plum. Under it
the crushed ice on the front of the stall jumps with the kick and the snare splashes brine up both front posts. The
drop is the stallholder's torch, snapping on out of the dark and flooding the whole front white: caught in it, the
octopus freezes and pretends to be a slatted crate, a black gap round it, then pours away down a front post with the
torch hunting after it. Each time it's caught somewhere else, and the second drop brings a second torch."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Feelin' Kinda Strange (Original Mix)", "artist": "Drumattic Twins", "bpm": 130.0, "seconds": 358}
SWATCHES = {"rust": "#d63200", "sucker": "#ffc9a0", "brine": "#00a58c", "ice": "#3d8cff", "straw": "#ffae20",
            "plum": "#9a1470", "torch": "#f4f6ff"}
KNOBS = {"reach": Knob(1.0, 0.4, 1.6), "crawl": Knob(1.0, 0.2, 2.0)}
PADS = {"torch": Pad("hold", "torch"), "reach": Pad("fire", "rust")}
BITS = (4, 2, 1)
CAUGHT = ((3, 7, 0.92), (3, 1, 0.90), (3, 7, 0.50), (7, 5, 0.45))  # the right corner, the left post and floor, the roof, the right post
HOPS = np.array([[bin(a ^ b).count("1") for b in range(8)] for a in range(8)], float)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    code = (p > 0) @ np.array(BITS)
    low = np.array([int(v) & ~BITS[a] for v, a in zip(code, axis)])
    ends = [(c, c | b) for b in BITS for c in range(8) if not c & b]
    name = {e: i for i, e in enumerate(ends)}
    edge = np.array([name[int(c), int(c) | BITS[a]] for c, a in zip(low, axis)])
    u = (p[np.arange(cube.n), axis] + 1) / 2
    # Strips of one rail in a shuffled order, 0 to 1: the thin end of an arm uses only the first ones
    rank = np.zeros(cube.n, np.float32)
    for e in range(12):
        lanes = np.unique(at.run[(edge == e) & ~at.corner])
        for k, lane in enumerate(lanes):
            rank[at.run == lane] = k / max(1, len(lanes) - 1)
    skin = 0.5 + 0.5 * np.sin(9 * p[:, 0] + 4 * np.sin(5 * p[:, 1])) * np.sin(11 * p[:, 1] + 7 * p[:, 2])
    return {"hero": Hero("bass", 45, 300), "score": Score(), "at": at, "edge": edge, "u": u.astype(np.float32),
            "ends": np.array(ends), "rank": rank, "skin": (0.7 * skin + 0.3 * at.grain).astype(np.float32),
            "wood": np.arange(12) * 5 % 4, "from": 3, "to": 7, "along": 0.45, "reach": np.full(12, 0.3),
            "goal": np.zeros(12), "turn": 0, "wave": 9.0, "torch": np.zeros((2, 3)), "blend": 0.0,
            "bar": 99.0, "caught": -1, "jump": 9.0, "splash": 9.0, "ice": 0.0,
            "touch": np.array([(np.array(ends) == n).any(axis=1) for n in range(8)]), "xyz": cube.xyz.astype(np.float32),
            "front": np.flatnonzero(at.z > 0.85), "bed": np.flatnonzero((at.y < -0.85) & (at.z > -0.6)),
            "posts": np.flatnonzero((at.z > 0.85) & (np.abs(at.x) > 0.85)),
            "chunk": np.floor((at.x - at.z) * 6.5 + 40).astype(int) * 7 % 5}


def step_on(st, cube, aim):
    """At a corner: pick the next rail of the front face, towards ``aim`` if there is one. Now and then it doubles back."""
    here, was = st["to"], st["from"]
    ways = [here ^ b for b in (4, 2) if here ^ b != was]
    if aim is not None and here != aim:
        ways = [here ^ b for b in (4, 2) if HOPS[here ^ b, aim] < HOPS[here, aim]]
    there = ways[0] if ways and (aim is not None or cube.rng.random() > 0.2) else was
    st["from"], st["to"], st["along"] = here, there, 0.0


def render(f, rgb):
    st, c, at, cube = f.state, f.colour, f.state["at"], f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["goal"][:], st["reach"][:] = 0.0, 0.3
        st.update(wave=9.0, bar=99.0, ice=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.4) * 3, 0, 1))
    calm = 1 - s.drive
    act = 3 if s.drops else min(3, s.opened // 32)
    bar = s.since % 32 if storm > 0.5 else 99.0
    if s.drop or bar < st["bar"] < 90:  # the torch snaps on, and there it is, somewhere else
        st["caught"] = (s.drops - 1) % 3 if s.drop else (st["caught"] + 1) % 4
        st["from"], st["to"], st["along"] = CAUGHT[st["caught"]]
        st["goal"][:], st["reach"][:] = 0.0, 0.25
    st["bar"] = bar
    hold = 4.0
    crate = 1.0 if bar < hold else 0.0
    pour = hold <= bar < hold + 6

    # --- where the body is
    way = 0 if f.freeze else 1
    pace = (0.0 if crate else 0.5 if pour else 0.045 + 0.07 * s.drive + 0.13 * storm * (0.4 + 1.2 * ear.thump))
    if act == 0:
        pace = 0.0
    st["along"] += way * beats * pace * f.knob["crawl"]
    if st["along"] >= 1:
        step_on(st, cube, (5, 1)[st["caught"] % 2] if pour else None)
    a, b, t = st["from"], st["to"], st["along"]
    where = cube.corner_xyz[a] * (1 - t) + cube.corner_xyz[b] * t
    corner = np.minimum(t + HOPS[a], 1 - t + HOPS[b])  # how far every corner is, along the frame
    ends, u, edge = st["ends"], st["u"], st["edge"]
    home = int(np.flatnonzero((ends[:, 0] == min(a, b)) & (ends[:, 1] == max(a, b)))[0])
    first = corner[ends[:, 0]] <= corner[ends[:, 1]]
    near = np.minimum(corner[ends[:, 0]], corner[ends[:, 1]])
    far = near[edge] + np.where(first[edge], u, 1 - u)
    mine = edge == home
    far = np.where(mine, np.abs(u - (t if a < b else 1 - t)), far).astype(np.float32)

    # --- the arms: a note sends the next one feeling along another rail
    st["wave"] += beats
    if h.note or f.pad["reach"].pressed:
        st["wave"] = 0.0
        open_ = np.flatnonzero((near < 1.35) & (np.arange(12) != home))
        many = 1 if act == 0 else 2 if act == 1 else len(open_)
        st["turn"] += 1
        for k in range(2 if storm > 0.5 or act == 3 else 1):  # on the run it throws out two at a time
            pick = int(open_[(st["turn"] * 3 + 2 * k if many > 2 else st["turn"]) % many % len(open_)])
            st["goal"][pick] = 0.55 + 0.45 * h.pitch
    st["goal"] *= np.exp(-beats / (3.2 if storm < 0.5 else 2.6))
    rest = 0.12 if act == 0 else 0.34 + 0.25 * calm
    want = (rest + st["goal"]) * f.knob["reach"] * (1 - crate)
    want = want + near * (st["goal"] > 0.08)  # a feeling arm starts from the body, so it needs to get there first
    want[home] = 0.5 * (1 - crate)
    st["reach"] += (want - st["reach"]) * (1 - np.exp(-beats / np.where(want > st["reach"], 0.35, 1.2)))
    reach = st["reach"].copy()
    # an arm on a far rail comes over a nearer one
    over = st["touch"][np.where(first, ends[:, 0], ends[:, 1])] & (near[None] < near[:, None] - 0.5)
    odd = np.arange(12)
    over &= ((st["turn"] + odd) % 2 == 0) & (reach > near + 0.05)[:, None] | (odd == home)
    over &= (near > 0.999)[:, None]
    reach = np.maximum(reach, np.where(over, np.minimum(reach, near + 0.02)[:, None], 0).max(axis=0))
    length = np.maximum(reach, 0.01)[edge].astype(np.float32)
    beast = np.zeros(cube.n, np.float32)

    # --- the body: a soft lump that goes long and thin to get through a corner
    tight = float(np.clip(1 - min(t, 1 - t) / 0.22, 0, 1)) if act else 0.0
    breath = 0.02 * np.sin(np.pi * ear.beats + np.pi * (f.audio.beat % 1.0)) if ear.beats else 0.0
    show = {0: 0.0, 1: 0.35}.get(act, 1.0)
    st["blend"] += (float(np.clip(0.25 + 0.6 * calm, 0, 1)) - st["blend"]) * (1 - np.exp(-beats / 3))
    if not crate:  # only the lights it is lying on
        w = np.flatnonzero(far < np.maximum(length, 0.45))
        far_, along, rank = far[w], far[w] / length[w], st["rank"][w]
        arm = (along < 1) & (rank <= 1.02 - 0.42 * along)
        tip = (along < 1) & (far_ > length[w] - 0.09) & (length[w] > near[edge[w]] + 0.06)
        spots = st["skin"][w] > 0.42 + 0.25 * np.sin(6 * far_ - 2.5 * st["wave"])  # the mottling runs outward
        woods = np.array([c["brine"], c["ice"], c["straw"], c["plum"]])[st["wood"][edge[w]]]
        mix = np.clip(st["blend"] + 1.1 * (along - 0.45), 0, 1)[:, None]
        tone = c["rust"] * (1 - mix) + woods * mix
        flush = np.exp(-np.square((far_ - 0.9 * st["wave"]) / 0.16) - st["wave"] / 1.2)
        lump = (far_ < (0.23 + breath + 0.18 * tight) * f.size) & (rank <= 1.0 - 0.62 * tight)
        eye = lump & (np.abs(far_ - 0.07) < 0.018) & (tight < 0.4)
        glow = arm * (np.where(spots, 1.0, 0.30) * (0.6 + 0.4 * h.level) + 0.9 * flush) * (0.6 + 0.25 * s.drive + 0.15 * storm)
        beast[w] = np.maximum(glow, lump * show * np.where(spots, 0.95, 0.45))

    # --- the stall: crushed ice jumps on the kick, brine splashes up the front posts on the snare
    st["jump"] = 0.0 if ear.beat else st["jump"] + beats
    st["splash"] = 0.0 if ear.snap else st["splash"] + beats
    st["ice"] += (s.drive * min(1.0, s.opened / 24) * (1 - 0.6 * crate) - st["ice"]) * (1 - np.exp(-beats / 1.5))
    if st["ice"] > 0.05:
        w = st["bed"]
        up = (st["chunk"][w] + 2 * ear.beats) % 5 < (2 + 1.5 * ear.rumble)
        rgb[w] += np.outer(up * (0.25 + 0.75 * np.exp(-st["jump"] / 0.35)), c["ice"] * (st["ice"] * alive * 0.9))
        if st["splash"] < 1.4:
            w = st["posts"]
            top = 0.75 * np.sin(np.pi * st["splash"] / 1.4) ** 0.7 * (0.55 + 0.45 * at.lane[w])
            gap = top - at.up[w]
            rgb[w] += np.outer((gap > 0) & (gap < 0.20), c["brine"] * (1.2 * st["ice"] * alive))

    # --- the torch, and the crate it finds
    lamp = np.zeros(cube.n, np.float32)
    if storm > 0.02 or f.pad["torch"].held:
        count = 2 if s.drops >= 2 else 1
        for k in range(count):
            hunt = 0.0 if crate else 0.75
            swing = (s.since * (0.11 if k == 0 else -0.08) + 0.5 * k) * 2 * np.pi
            goal = where + hunt * np.array([np.cos(swing), 0.7 * np.sin(2 * swing), np.sin(swing)])
            if k and crate:
                goal = -where  # the other one is looking in the wrong place
            pull = 1.0 if s.since < 0.1 else 1 - np.exp(-beats / 0.9)
            st["torch"][k] += (goal - st["torch"][k]) * pull
            size = (2.05 if k == 0 else 0.9) if crate else 0.75
            off = st["xyz"] - st["torch"][k].astype(np.float32)
            off = np.einsum("ij,ij->i", off, off)
            size *= f.size
            spot = off < size * size
            lamp = np.maximum(lamp, spot if crate else spot * np.where(off > max(0.0, size - 0.16) ** 2, 1.0, 0.22))
        if bar < 2.2:  # it floods the whole front first, then narrows
            w = st["front"]
            wide = 5.0 if bar < 1.0 else 5.0 - 2.6 * (bar - 1.0)
            off = st["xyz"][w] - where.astype(np.float32)
            lamp[w] = np.maximum(lamp[w], np.einsum("ij,ij->i", off, off) < wide * wide)
        lamp *= max(storm, float(f.pad["torch"].held))
    if crate:
        q = np.abs(st["xyz"] - where.astype(np.float32))
        q = np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2])
        block = q < 1.1
        gap_ = q < 1.24
        slat = (at.up * 11) % 1.0 < 0.68
        side = np.where(at.post, slat, ((at.x + at.z) * 4.5) % 1.0 < 0.68)
        shake = 0.80 + 0.20 * h.level
        rgb += c["straw"] * (block * side * shake * alive * storm)[:, None]
        rgb *= (~gap_ | block)[:, None]
        lamp = lamp * ~gap_
        peek = block & (far < 0.03)  # one eye stays open
        rgb[peek] = c["rust"] * (0.4 + 0.6 * ear.thump)
    if pour or bar < hold + 10 and not crate:  # what has run down the post lies on the floor
        aim = (5, 1)[st["caught"] % 2]
        pour_x = 1 if aim == 5 else -1
        w = st["posts"]
        drip = (at.x[w] * pour_x > 0) & ((at.up[w] * 5 + bar * 1.6 + at.lane[w]) % 1.0 < 0.38)
        rgb[w] += c["rust"] * (drip * 0.8 * storm * alive)[:, None]
        w = st["bed"]
        pool = at.gaps[w, aim] < 0.13 * (bar - hold)
        rgb[w] += c["rust"] * (pool * (st["skin"][w] > 0.42) * 0.8 * storm * np.clip((hold + 10 - bar) / 3, 0, 1) * alive)[:, None]
    free = beast < 0.05
    rgb += np.outer(lamp * free, c["torch"] * ((0.75 + 0.25 * ear.thump) * alive))
    rgb *= s.light

    # --- the octopus on top of it all. In the torch it goes the colour of a crate.
    if not crate:
        w = np.flatnonzero(far < np.maximum(length, 0.45))
        lit = (np.clip(lamp[w] * 2, 0, 1) * 0.85)[:, None]
        rgb *= free[:, None]
        mine = (tone * (1 - lit) + c["straw"] * lit) * (beast[w] * 1.1 * alive)[:, None]
        mine += np.outer(np.maximum(tip * ((0.45 + 0.55 * h.level) * alive), eye * show * 0.9), c["sucker"])
        rgb[w] += mine * s.hero_light
    if 0.0 < s.togo < 1.5 and s.since > 19:  # out goes the lamp over the stall
        rgb *= 0.02
    f.light("torch", c["torch"], 0.2 + 0.8 * storm)
