"""A flute stood on end. A post is a silver tube with six dark finger holes, and a note shuts the holes below it:
pale breath slides up inside and comes out at the first open one. It starts with the two
flutes at the front, answering each other, and the back pair join in canon. Each kick is a puff blown out along the
floor, each clap one drawn back in along the roof. In a breakdown the silver fades and the tubes slowly fill and empty
like lungs. Before a drop the pipes hold their breath and shrink, then every hole lifts off the top at once and mint
air pours out along the roof. Later the pipes are cut to different lengths like panpipes, laid on their sides, and wound
round with one long ribbon of air.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Flutes - Sasha Remix", "artist": "Hot Chip/Sasha", "bpm": 126.0, "seconds": 569}
SWATCHES = {"silver": "#8fa6c8", "breath": "#e4f4ff", "mint": "#1effa0", "deep": "#0a56c4"}
KNOBS = {"air": Knob(1.0, 0.2, 1.5), "tube": Knob(1.0, 0.2, 1.4)}
PADS = {"lift": Pad("fire", "mint"), "breathe": Pad("hold", "breath")}
HOLES = np.linspace(0.20, 0.80, 6)
GRID = 400  # each tube is worked out once along its length, then looked up by every light on it
CUTS = np.array([[0.9, 0.35, 0.7, 0.5], [0.45, 0.8, 0.3, 0.95], [0.6, 0.95, 0.5, 0.3], [0.3, 0.6, 0.95, 0.75]])


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T / 1.32
    flat = np.minimum(np.abs(x), np.abs(z))
    post = (flat > 0.70) & (np.abs(y) < 0.97)
    # laid down, the flutes are the four rails that run left to right
    lying = (np.minimum(np.abs(y), np.abs(z)) > 0.70) & (np.abs(x) < 0.97)
    around = np.arctan2(z, x) / (2 * np.pi) % 1.0
    u = np.tile((np.arange(GRID, dtype=np.float32) + 0.5) / GRID, 4)
    cell = lambda who, along: who * GRID + np.clip((along * GRID).astype(int), 0, GRID - 1)
    stood, laid = cell(at.quarter[post], y[post] * 0.5 + 0.5), cell((y[lying] > 0) * 2 + (z[lying] > 0), x[lying] * 0.5 + 0.5)
    return {"hero": Hero("lead", 330, 830), "score": Score(), "at": at,
            "post": np.flatnonzero(post), "up": (y[post] * 0.5 + 0.5), "who": at.quarter[post],
            "lying": np.flatnonzero(lying), "stood": stood, "laid": laid, "u": u, "tube": np.repeat(np.arange(4), GRID),
            "ends": np.where(np.abs(u - 0.5) > 0.36, 0.45, 1.0).astype(np.float32),
            "standing": np.flatnonzero(post), "roof": np.flatnonzero((y > 0.80)), "around": around,
            "floor": np.flatnonzero((y < -0.80) & ~post), "rail": np.flatnonzero((y > 0.80) & ~post), "front": z > 0.70,
            "puff": 9.0, "draw": 9.0,
            "from_pipe": np.minimum(np.abs(np.abs(x) - 1), 1) + np.minimum(np.abs(np.abs(z) - 1), 1),
            "finger": np.full(4, 2.0), "shut": np.full((4, 6), 0.5), "notes": [], "breaths": [], "cut": np.ones(4),
            "clock": 0.0, "wind": 0.0, "lift": 9.0, "calm": 0.0, "count": 0, "last": 9.0, "turn": 0.0, "next": 3}


def pipe(st, u, who, cut=None):
    """How much silver is left at each light, and the rim of each hole, for tubes with places u (0-1)."""
    silver, rims = np.ones(len(u), np.float32), np.zeros(len(u), np.float32)
    rise = st["lift"] ** 1.6 * 0.16 if st["lift"] < 4.5 else 0.0  # on a drop the holes float off the top
    for k, hole in enumerate(HOLES):
        away = np.abs(u - hole - rise)
        shut = st["shut"][who, k]
        size = 0.050 * (1 - 0.8 * shut)
        silver *= 1 - np.clip((size - away) * 90, 0, 1)
        rims = np.maximum(rims, np.clip(1.3 - np.abs(away - size - 0.012) / 0.018, 0, 1) * (1 - 0.8 * shut))
    if cut is not None:
        silver, rims = silver * (u < cut[who]), rims * (u < cut[who])
    return silver, rims


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span * (0 if f.freeze else 1)
    if f.discontinuity:
        st["notes"], st["breaths"], st["lift"], st["count"] = [], [], 9.0, 0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.45 and s.since < 900
    scene = (s.scene + s.drops - 1) % 4 if storm else -1
    if s.since < 32:
        scene = 0  # a drop always lets the air out first
    ease = lambda now, to, beats: now + (to - now) * (1 - np.exp(-b / beats))
    st["calm"] = ease(st["calm"], max(float(s.drive < 0.45), f.pad["breathe"].held), 2.5 if s.drive < 0.45 else 0.5)
    st["clock"] += b
    st["lift"] += b
    st["last"] += b
    st["puff"] = 0.0 if ear.kick else st["puff"] + b
    st["draw"] = 0.0 if ear.snap else st["draw"] + b
    if ear.beat and alive > 0.3:
        st["count"] += 1
    if s.drop or f.pad["lift"].pressed:
        st["lift"], st["breaths"], st["cut"] = 0.0, [], np.ones(4)

    # --- a note is fingered, and the others copy it half a beat apart
    if h.note or st["last"] > 1.9 and ear.beat and alive > 0.3:
        if st["last"] > 0.20:
            want = int(np.clip(round(h.pitch * 6), 0, 5))
            st["next"] = want if want != st["next"] else (want + 2) % 6
            st["last"] = 0.0
            for who in range(4):
                st["notes"].append([-0.5 * who, who, st["next"]])
    for note in st["notes"]:
        note[0] += b
        if note[0] >= 0:
            st["finger"][note[1]] = note[2]
            st["breaths"].append([0.0, note[1], HOLES[note[2]]])
    st["notes"] = [n for n in st["notes"] if n[0] < 0][-16:]
    st["breaths"] = st["breaths"][-12:]
    goal = (np.arange(6)[None] < st["finger"][:, None]).astype(float)  # everything under the note is shut
    if st["lift"] < 5:
        goal[:] = 0.0
    if 4.0 < st["lift"] < 5.5:  # they are all gone. New ones open where they were.
        goal[:] = st["shut"][:] = 1.25
    st["shut"] = np.minimum(st["shut"], 1.25)
    st["shut"] += (goal - st["shut"]) * (1 - np.exp(-b / 0.07))

    # --- the silver
    playing = 4 if s.drops or storm else min(4, 2 + st["count"] // 32)
    lying = scene == 2
    spot, cell = (st["lying"], st["laid"]) if lying else (st["post"], st["stood"])
    u, who = st["u"], st["tube"]
    if scene == 1:
        st["cut"] = ease(st["cut"], CUTS[ear.beats // 4 % 4], 0.12)
    else:  # they hold their breath and shrink before a drop
        long = 1.0 if storm else 0.86  # and only reach the roof once the air is out
        hold = 0.25 + (long - 0.25) * min(1.0, s.togo / 8) if s.since > 20 else 1.0
        st["cut"] = ease(st["cut"], np.full(4, hold), 0.3)
    silver, rims = pipe(st, u, who, st["cut"])
    on = who < playing
    out = np.zeros((len(u), 3), np.float32)
    body = (0.32 + 0.16 * ear.thump * s.drive) * (1 - 0.65 * st["calm"]) * f.knob["tube"] * (1 - 0.3 * h.shine) * st["ends"]
    if 0.0 <= st["lift"] < 5:
        body += 0.55 * np.exp(-st["lift"] / 1.2)
    out += c["silver"] * (silver * on * body * alive * 1.5)[:, None]
    out += c["deep"] * (rims * on * alive * (0.8 + 0.5 * st["calm"]))[:, None]

    out += c["deep"] * (silver * on * alive * 0.7 * ear.rumble * s.drive * st["ends"])[:, None]
    if st["calm"] > 0.02:  # lungs: the tubes slowly fill and empty, front pair against back pair
        full = 0.55 + 0.42 * np.sin(2 * np.pi * st["clock"] / 16 + np.pi * (who > 1))
        lung = np.clip((full - u) * 14, 0, 1) * (0.25 + 0.75 * np.clip(u / full, 0, 1) ** 2)
        out += c["breath"] * (lung * silver * (u < st["cut"][who]) * st["calm"] * alive * 0.42)[:, None]
        # the longer it floats the further the air drifts, first across the front and then all round
        drift = np.clip(np.sin(2 * np.pi * (at.x + at.z + st["clock"] / 16)) * 3, 0, 1)
        reach = np.where(st["front"], np.clip(s.calm / 16, 0, 1), np.clip((s.calm - 48) / 32, 0, 1))
        for rail, much in ((st["rail"], 0.45), (st["floor"], 0.25)):
            air = drift[rail] * reach[rail] * much * st["calm"] * alive * min(1.0, s.togo / 8)
            rgb[rail] += c["mint"] * air[:, None]

    # --- a kick is blown out along the floor from the middle, a clap drawn in along the roof from the posts
    if not lying:
        beat = alive * min(1.0, s.drive * 1.3) * (1.0 if storm else 0.75)
        for rail, age, off in ((st["floor"], st["puff"], 1 - at.arm), (st["rail"], st["draw"], at.arm)):
            if age < 1.5 and beat > 0.02:
                d = off[rail]
                band = np.clip((age * 1.5 + 0.22 - d) * 12, 0, 1) * np.clip((d - age * 1.5 + 0.55) * 12, 0, 1)
                near = 1.0 if storm else np.where(st["front"][rail], 1.0, 0.45)
                rgb[rail] += (c["deep"] + (0.4 * c["mint"] if storm else 0.4 * c["silver"])) * (band * near * np.exp(-0.7 * age) * beat)[:, None]

    # --- mint air
    st["wind"] += b * (0.30 + 0.22 * ear.rumble)
    flow = np.zeros(at.n, np.float32)
    if storm:
        w, clock = st["wind"], st["clock"]
        if scene != 2:
            # out of the four open ends and along the roof, in torn strips that meet and curl
            roof = st["roof"]
            d = st["from_pipe"][roof]
            grow = np.clip((st["lift"] * 0.55 - d) * 5, 0, 1)
            strip = np.sin(2 * np.pi * (d * 1.5 - 1.6 * w)) + 0.6 * np.sin(2 * np.pi * (d * 2.7 - 2.3 * w) + 5 * at.lane[roof])
            flow[roof] = np.clip(strip * 1.6 + 1.0, 0, 1) * grow * (0.75 + 0.25 * ear.rumble)
        if st["lift"] < 12:  # and over the edge, down between the pipes' tops and the floor
            stand = st["standing"]
            down = 1.0 - st["up"]
            sheet = np.clip((st["lift"] * 0.5 - down) * 8, 0, 1) * np.clip(np.sin(2 * np.pi * (down * 1.5 - st["lift"] * 0.5)) * 3, 0, 1)
            flow[stand] = np.maximum(flow[stand], sheet * 0.8 * min(1.0, (12 - st["lift"]) / 3))
        if scene == 1:
            flow *= 0.5
        if scene == 3:  # one ribbon wound down round the frame
            coil = np.abs((st["around"] + at.up * 0.9 - 0.45 * w) % 1.0 - 0.5) * 2
            flow *= 0.35
            flow = np.maximum(flow, np.clip((0.30 - coil) * 12, 0, 1) * (0.6 + 0.4 * ear.thump))
        elif scene == 1:  # a gust straight out of each cut end
            top = st["cut"][who]
            puff = np.clip((u - top) * 60, 0, 1) * np.exp(-np.maximum(u - top, 0) / (0.05 + 0.16 * ear.rumble))
            out += c["mint"] * (puff * alive * f.knob["air"] * 1.2)[:, None]
        elif scene == 2:  # it spills off the ends and falls down the posts
            stand = st["standing"]
            fall = (st["up"] * 1.3 + 1.5 * w + 0.25 * st["who"]) % 1.0
            flow[stand] = np.clip((fall - 0.62) * 2.6, 0, 1) * (0.45 + 0.55 * ear.thump)
        rgb += c["mint"] * (flow * alive * f.knob["air"] * (1 - 0.25 * h.shine))[:, None]
    rgb[spot] += out[cell]
    rgb *= s.light

    # --- the breath: up the tube to the first open hole, and out of it
    glow, mint = np.zeros(len(u), np.float32), np.zeros(len(u), np.float32)
    slow = 0.55 if st["calm"] > 0.5 else 2.2
    for one in st["breaths"]:
        one[0] += b * slow
        head, hole = min(one[0], one[2]), one[2]
        past = max(0.0, one[0] - hole)
        mine = who == one[1]
        slug = np.clip((head - u) * 40, 0, 1) * np.clip(1 - (head - u) / 0.26, 0, 1)
        glow = np.maximum(glow, slug * mine * np.exp(-past * 5))
        if past:
            burst = np.clip(1.4 - np.abs(np.abs(u - hole) - 0.06 - 0.10 * past) / 0.03, 0, 1)
            mint = np.maximum(mint, burst * mine * np.exp(-past * 3.2))
    st["breaths"] = [one for one in st["breaths"] if one[0] < one[2] + 1.2]
    show = on * (u < st["cut"][who]) * alive * s.hero_light
    rgb[spot] += (c["breath"] * (glow * show * 1.15)[:, None] + c["mint"] * (mint * show)[:, None])[cell]
    f.light("lift", c["mint"], 0.2 + 0.8 * h.level)
