"""An octopus leaving its tank at the fish stall. One mottled rust arm feels over the top rail, then another, then the
soft body follows, squeezing down to a single strip to get round a corner. Every bass note sends one arm out to a new
rail, and an arm takes the colour of whatever it touches: brine, ice, straw or plum. The drop is the stallholder's
torch, a hard white spot: caught in it, the octopus freezes and pretends to be a slatted crate, then pours away along
the rail and down the back post with the torch hunting after it. The second drop brings a second torch."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball

API = 1
SONG = {"title": "Feelin' Kinda Strange (Original Mix)", "artist": "Drumattic Twins", "bpm": 130.0, "seconds": 358}
SWATCHES = {"rust": "#d63200", "sucker": "#ffc9a0", "brine": "#00a58c", "ice": "#3d8cff", "straw": "#ffae20",
            "plum": "#9a1470", "torch": "#f4f6ff"}
KNOBS = {"reach": Knob(1.0, 0.4, 1.6), "crawl": Knob(1.0, 0.2, 2.0)}
PADS = {"torch": Pad("hold", "torch"), "reach": Pad("fire", "rust")}
BITS = (4, 2, 1)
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
            "goal": np.zeros(12), "turn": 0, "wave": 9.0, "torch": np.zeros((2, 3)), "blend": 0.0}


def step_on(st, cube, aim):
    """At a corner: pick the next rail, towards ``aim`` if there is one, never straight back."""
    here, was = st["to"], st["from"]
    ways = [here ^ b for b in BITS if here ^ b != was]
    if aim is None or here == aim:
        there = ways[int(cube.rng.integers(2))]
    else:  # along the top first, down last
        good = [here ^ b for b in (4, 1, 2) if HOPS[here ^ b, aim] < HOPS[here, aim]]
        there = good[0]
    st["from"], st["to"], st["along"] = here, there, 0.0


def render(f, rgb):
    st, c, at, cube = f.state, f.colour, f.state["at"], f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["goal"][:], st["reach"][:] = 0.0, 0.3
        st.update(wave=9.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.4) * 3, 0, 1))
    calm = 1 - s.drive
    act = 3 if s.drops else min(3, s.opened // 32)
    if s.drop:  # caught on the front corner
        st["from"], st["to"], st["along"] = 3, 7, 0.90
        st["goal"][:], st["reach"][:] = 0.0, 0.25
    bar = s.since % 32 if storm > 0.5 else 99.0
    hold = 4.0 if s.drops >= 2 else 8.0
    crate = 1.0 if bar < hold else 0.0
    pour = hold <= bar < hold + 6

    # --- where the body is
    way = 0 if f.freeze else 1
    pace = (0.0 if crate else 0.5 if pour else 0.035 + 0.05 * s.drive + 0.13 * storm * (0.4 + 1.2 * ear.thump))
    if act == 0:
        pace = 0.0
    st["along"] += way * beats * pace * f.knob["crawl"]
    if st["along"] >= 1:
        step_on(st, cube, 4 if pour else None)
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
        for k in range(2 if storm > 0.5 else 1):  # on the run it throws out two at a time
            pick = int(open_[(st["turn"] * 3 + 2 * k if many > 2 else st["turn"]) % many % len(open_)])
            st["goal"][pick] = 0.55 + 0.45 * h.pitch
    st["goal"] *= np.exp(-beats / (3.2 if storm < 0.5 else 2.6))
    rest = 0.12 if act == 0 else 0.34 + 0.25 * calm
    want = (rest + st["goal"]) * f.knob["reach"] * (1 - crate)
    want = want + near * (st["goal"] > 0.08)  # a feeling arm starts from the body, so it needs to get there first
    want[home] = 0.5 * (1 - crate)
    st["reach"] += (want - st["reach"]) * (1 - np.exp(-beats / np.where(want > st["reach"], 0.35, 1.2)))
    reach = st["reach"].copy()
    for e in np.flatnonzero(near > 0.999):  # an arm on a far rail comes over a nearer one
        n = ends[e, 0] if first[e] else ends[e, 1]
        for k in np.flatnonzero(((ends == n).any(axis=1)) & (near < near[e] - 0.5)):
            if reach[e] > near[e] + 0.05 and (st["turn"] + k) % 2 == 0 or k == home:
                reach[k] = max(reach[k], min(reach[e], near[e] + 0.02))
    length = np.maximum(reach, 0.01)[edge].astype(np.float32)
    along = far / length
    arm = (far < length) & (st["rank"] <= 1.02 - 0.55 * np.clip(along, 0, 1))
    tip = (far < length) & (far > length - 0.075) & (length > near[edge] + 0.06)
    spots = st["skin"] > 0.42 + 0.25 * np.sin(6 * far - 2.5 * st["wave"])  # the mottling runs outward
    woods = np.array([c["brine"], c["ice"], c["straw"], c["plum"]])[st["wood"]]
    st["blend"] += (float(np.clip(0.25 + 0.6 * calm, 0, 1)) - st["blend"]) * (1 - np.exp(-beats / 3))
    mix = np.clip(st["blend"] + 1.1 * (along - 0.45), 0, 1)[:, None]
    tone = c["rust"] * (1 - mix) + woods[edge] * mix
    flush = np.exp(-np.square((far - 0.9 * st["wave"]) / 0.16)) * np.exp(-st["wave"] / 1.2)

    # --- the body: a soft lump that goes long and thin to get through a corner
    tight = float(np.clip(1 - min(t, 1 - t) / 0.22, 0, 1)) if act else 0.0
    breath = 0.02 * np.sin(np.pi * ear.beats + np.pi * (f.audio.beat % 1.0)) if ear.beats else 0.0
    lump = (far < (0.23 + breath + 0.18 * tight) * f.size) & (st["rank"] <= 1.0 - 0.62 * tight)
    eye = lump & (np.abs(far - 0.07) < 0.018) & (tight < 0.4)
    show = {0: 0.0, 1: 0.35}.get(act, 1.0)

    glow = (arm * np.where(spots, 0.95, 0.26) * (0.55 + 0.45 * h.level) + 0.9 * arm * flush) * (0.4 + 0.6 * s.drive + 0.25 * calm)
    lumpy = lump * show * np.where(spots, 0.95, 0.40)
    beast = np.maximum(glow, lumpy) * (1 - crate)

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
            size = (1.45 if k == 0 else 0.7) if crate else 0.62
            d = ball(cube.xyz - st["torch"][k].astype(np.float32), size * f.size)
            lamp = np.maximum(lamp, np.where(d < 0, np.where(d > (-9.0 if crate else -0.16), 1.0, 0.22), 0.0))
        lamp *= max(storm, float(f.pad["torch"].held))
    if crate:
        q = np.abs(cube.xyz - where)
        block = q.max(axis=1) < 0.95
        slat = (at.up * 11) % 1.0 < 0.68
        side = np.where(at.post, slat, ((at.x + at.z) * 4.5) % 1.0 < 0.68)
        shake = 0.80 + 0.20 * h.level
        rgb += c["straw"] * (block * side * shake * alive * storm)[:, None]
        lamp = lamp * ~block
        peek = block & (far < 0.03)  # one eye stays open
        rgb[peek] = c["rust"] * (0.4 + 0.6 * ear.thump)
    if pour or bar < hold + 10 and not crate:  # what has run down the back post lies on the floor
        drip = (np.abs(at.x - 1) < 0.2) & (np.abs(at.z + 1) < 0.2) & ((at.up * 5 + bar * 1.6 + at.lane) % 1.0 < 0.38)
        rgb += c["rust"] * (drip * 0.8 * storm * alive)[:, None]
        pool = (at.up < 0.1) & (at.gaps[:, 4] < 0.13 * (bar - hold))
        rgb += c["rust"] * (pool * spots * 0.45 * storm * np.clip((hold + 10 - bar) / 3, 0, 1) * alive)[:, None]
    lit = np.clip(lamp * 2, 0, 1) * (beast > 0.05)
    rgb += c["torch"] * (lamp * (0.75 + 0.25 * ear.thump) * (beast < 0.05) * alive)[:, None]
    rgb *= s.light

    # --- the octopus on top of it all. In the torch it goes the colour of a crate.
    shade = tone * (1 - 0.85 * lit)[:, None] + c["straw"] * (0.85 * lit)[:, None]
    rgb *= (beast < 0.05)[:, None]
    rgb += shade * (beast * 1.1 * alive * s.hero_light)[:, None]
    ends_ = tip * (1 - crate) * (0.35 + 0.65 * h.level) * alive * s.hero_light
    rgb += c["sucker"] * (np.maximum(ends_, eye * show * 0.9 * (1 - crate) * s.hero_light))[:, None]
    f.light("torch", c["torch"], 0.2 + 0.8 * storm)
