"""A rain chain at a temple eave: six copper cups on a string, hanging from one top corner to the
floor. Every sung note is a bright bead that runs along the eave and drops into the top cup. A full
cup of jade water tips its lip and spills into the one below, and the last spills out over the
floor. The cups swing more as the rain comes on. The drop is the cloudburst: one braided silver rope
pours down over the copper, and wide green rings knock outward across the floor and splash up the
other posts. Later the rain slants in, the floor floods, and a second chain pours at the far corner.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tom Santa - Rainfall (Extended Mix)", "artist": "", "bpm": 128, "seconds": 286}
SWATCHES = {"copper": "#d2500f", "jade": "#00d284", "silver": "#cfe6f5", "deep": "#00614a"}
CUPS = 6
# Each chain: the corner on the floor, the one above it, and the two its eaves run from
CHAINS = ((1, 3, (7, 2)), (4, 6, (2, 7)))


def setup(cube):
    at = Place(cube)
    chains = []
    for foot, top, ends in CHAINS:
        here = cube.xyz - cube.corner_xyz[foot]
        idx = np.flatnonzero(np.hypot(here[:, 0], here[:, 2]) < 0.42)
        sx, sz = np.sign(cube.corner_xyz[foot][[0, 2]])
        cell = (0.97 - at.up[idx]) / 0.94 * CUPS  # counted down from the eave
        chains.append({
            "idx": idx, "cell": cell.astype(np.float32),
            "side": ((here[idx, 0] * sx - here[idx, 2] * sz) / 0.3).astype(np.float32),
            "eaves": [cube.route(e, top) for e in ends],
            "far": np.hypot(here[:, 0], here[:, 2]).astype(np.float32),
            "away": np.hypot(here[:, 0], here[:, 2]) > 0.45,
        })
    upright = at.post | at.corner
    return {
        "hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "chains": chains,
        "floor": (at.up < 0.09), "upright": upright,
        "swell": (0.03 * np.sin(3 * at.x + 2 * at.z)).astype(np.float32),
        "clock": 0.0, "beads": [], "rings": [], "eave": 0, "wait": 0.0, "swing": 0.1,
        "full": np.zeros(CUPS), "tip": np.zeros(CUPS), "ping": np.zeros(CUPS), "next": 0,
    }


def ring(st, power, foot=0):
    st["rings"] = st["rings"][-5:] + [[0.0, power, foot]]


def pour(st, amount):
    """Water into the top cup. A full one tips into the next, all the way down."""
    st["full"][0] += amount
    for k in range(CUPS):
        if st["full"][k] >= 1 and st["tip"][k] < 0.25:
            st["full"][k] = 0.0
            st["tip"][k] = 1.0
            if k + 1 < CUPS:
                st["full"][k + 1] += 0.55
            else:
                ring(st, 0.8)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["beads"].clear(), st["rings"].clear()
        st["full"][:] = st["tip"][:] = st["ping"][:] = 0
        st.update(clock=0.0, swing=0.1)
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.5 * (round(st["clock"]) - st["clock"])
    clock = st["clock"]
    raging = s.storm > 0.45
    twice = s.drops >= 2
    scene = ((3, 1, 2, 0) if twice else (0, 1, 2, 3))[int(s.scene) % 4] if raging else -1
    pair = scene == 3 or twice and scene in (0, 2)
    chains = st["chains"][:2 if pair else 1]
    if s.drop:
        st["clock"] = clock = 0.0
        st["full"][:] = 0.9
        st["tip"][:] = 1.0
        for k in range(len(st["chains"][:2 if twice else 1])):
            ring(st, 1.4, k)

    # --- water arriving -----------------------------------------------------------
    st["wait"] -= beats
    st["tip"] *= np.exp(-beats / 0.45)
    st["ping"] *= np.exp(-beats / 0.8)
    if h.note and st["wait"] <= 0:
        st["wait"] = 0.24
        st["eave"] ^= 1
        st["beads"] = st["beads"][-6:] + [[st["eave"], 0.25 + 0.45 * (1 - h.pitch), 0.7 + 0.3 * h.level]]
        if raging:
            st["ping"][st["next"]] = 1.0
            st["next"] = (st["next"] + 1) % CUPS
    kept = []
    for bead in st["beads"]:
        bead[1] += beats * (0.25 + 0.75 * bead[1])
        if bead[1] < 0.96:
            kept.append(bead)
        else:
            pour(st, 0.6)
    st["beads"] = kept
    if ear.beat and s.drive > 0.4:
        pour(st, 0.2 + 0.05 * min(6, s.opened // 16))  # the drip becomes a trickle
        if raging:
            ring(st, 1.0, int(round(clock)) % 2 if pair else 0)
    aim = 0.75 if raging else 0.10 + 0.10 * min(5, s.opened // 16) if s.drive > 0.4 else 0.14
    st["swing"] += (aim - st["swing"]) * (1 - np.exp(-beats / 6))

    # --- rings across the floor, splashing up the posts they meet --------------------
    alive = []
    for one in st["rings"]:
        one[0] += beats
        age, power, foot = one
        reach = 0.25 + 1.0 * age
        if reach < 4.1:
            alive.append(one)
            off = np.abs(st["chains"][foot]["far"] - reach)
            wide = 0.10 + 0.10 * power * raging
            splash = (0.42 if raging else 0.3) * power * np.clip(1 - off / 0.45, 0, 1)
            wet = np.where(st["upright"], g.up < splash, st["floor"] & (off < wide)) & st["chains"][foot]["away"]
            rgb += (wet * min(1.0, power) * (1 - reach / 5.5))[:, None] * c["jade"]
    st["rings"] = alive

    if s.since < 5:  # the cloudburst itself: a sheet of water comes down every other post, once
        head = 1.05 - 0.55 * s.since + 0.12 * g.lane
        sheet = (g.up > head) & (g.up < head + 0.5) & st["upright"] & chains[0]["away"]
        rgb += (sheet * (0.55 + 0.45 * (g.up < head + 0.08)))[:, None] * c["silver"]
    if scene == 1:  # the rain slants in on the other posts
        fall = (g.up + 0.35 * g.across + 0.55 * clock + 5 * g.lane) % 1
        rain = (fall < 0.16) & (g.lane < 0.7) & st["upright"] & chains[0]["away"]
        rgb += (rain * 0.75)[:, None] * c["silver"]
    elif scene == 2:  # the floor floods
        level = 0.06 + 0.66 * min(1.0, (clock % 32) / 26) + st["swell"] * np.sin(clock * np.pi / 4)
        line = np.abs(g.up - level) < 0.028
        rgb += (line * 0.95)[:, None] * c["jade"]
        under = (g.up < level) & (((g.up * 4 + g.lane * 3 - clock / 8) % 1) < 0.16)
        rgb += (under * 0.6)[:, None] * c["deep"]
    calm = np.clip((s.calm - 3) / 6, 0, 1) * (1 - s.storm) * min(1, 4 * f.energy)
    if calm > 0.01:  # a still pond with one slow ripple
        slow = clock % 16 / 16 * 4.2
        line = st["floor"] & (np.abs(chains[0]["far"] - slow) < 0.28) & ~st["upright"]
        rgb += (line * calm * 0.7)[:, None] * c["jade"]

    # --- the chain ------------------------------------------------------------------
    for number, chain in enumerate(chains):
        idx, side = chain["idx"], chain["side"]
        rgb[idx] *= 0.15
        k = np.clip(chain["cell"].astype(int), 0, CUPS - 1)
        sway = st["swing"] * np.sin(clock * np.pi / 2 - 0.55 * k + number * np.pi)
        lean = sway + 1.3 * st["tip"][k]
        deep = chain["cell"] - k + 0.30 * lean * side  # 0 at the top of a cup's cell, 1 at its foot
        cup = (deep > 0.30) & (deep < 0.88)
        lip = (deep > 0.24) & (deep <= 0.34)
        water = cup & (deep > 0.88 - 0.54 * np.minimum(1, st["full"][k]))
        copper = cup * np.where(water, 0.0, 0.42) + lip * (0.75 + 0.25 * st["tip"][k])
        spill = (deep <= 0.24) & (st["tip"][np.maximum(k - 1, 0)] > 0.2) & (np.abs(side) < 0.75)
        look = copper[:, None] * c["copper"]
        look += (water * (0.65 + 0.35 * st["ping"][k]))[:, None] * c["jade"]
        look += (spill * 0.9 + lip * st["tip"][k] * 0.5)[:, None] * c["silver"]
        if raging:
            run = chain["cell"] * 1.9 - clock * 3.2
            braid = np.minimum(np.abs(side - 0.8 * np.sin(run)), np.abs(side + 0.8 * np.sin(run)))
            rope = braid < 0.30
            if s.since < 2:
                rope = rope & (chain["cell"] < s.since * 6)  # it comes down in one beat
            look = np.where(rope[:, None], c["silver"] * (0.75 + 0.25 * ear.thump), look)
        rgb[idx] += look * 0.95
        if raging:  # the gutters run full, both ways into the corner
            for way, (road, along) in enumerate(chain["eaves"]):
                dash = ((along * 3 - clock * 0.75 + 0.5 * way) % 1 < 0.42) & (along < 0.9)
                rgb[road] = np.maximum(rgb[road], (dash * 0.75)[:, None] * c["silver"])
    rgb *= s.light

    # --- the voice: beads on the eave, and a cup that rings with each note ---------------
    for chain in chains:
        for eave, along_now, power in st["beads"]:
            road, along = chain["eaves"][eave]
            gap = along_now - along
            bead = (np.abs(gap) < 0.05) + 0.4 * ((gap > 0) & (gap < 0.2)) * (1 - gap / 0.2)
            rgb[road] = np.maximum(rgb[road], (np.minimum(bead, 1) * power * s.hero_light)[:, None] * c["silver"])
        if raging:
            k = np.clip(chain["cell"].astype(int), 0, CUPS - 1)
            deep = chain["cell"] - k
            ringing = ((deep > 0.30) & (deep < 0.88)) * st["ping"][k]
            rgb[chain["idx"]] *= (1 - 0.85 * ringing)[:, None]
            rgb[chain["idx"]] += (ringing * s.hero_light)[:, None] * c["jade"]
