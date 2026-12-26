"""A desert oracle under a hood. The whole cube is covered by black cloth and only its hem shows, a thin bone
line across the frame. Each stab of the guitar jerks the hem up on one side and, for as long as it's up,
sand-coloured writing can be read beneath it: broken dashes, a new page for every stab. When the beat goes, all
that's left is two embers on the top rail, watching, that blink and look somewhere else.
On the drop the hood is whipped round in stop-start jerks, one a beat, with rust red spilling out behind its
edge and draining away. Then its axis falls over and it tumbles. The second drop has two hoods, back to back,
that jerk against each other and leave a slit of writing where they part.
He faces the crowd, and while the band plays the cloth is never still: each kick slams a rust red fold down all four posts
into the ground, each snare tears a page open on one half of the cube and then the other, and the bass lets the
lining show, ember stripes hanging from the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
CROWD_TURN = 0  # he already looks at the crowd
SONG = {"title": "02 - No One Knows", "artist": "", "bpm": 170.61, "seconds": 278}
SWATCHES = {"sand": "#e8a650", "bone": "#ffe3b0", "rust": "#ee2a06", "ember": "#ff4a08"}
PAGES = 9


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    g = Place(cube)
    along = np.where(g.post, cube.xyz[:, 1], np.where(np.abs(cube.xyz[:, 0]) < np.abs(cube.xyz[:, 2]), cube.xyz[:, 0], cube.xyz[:, 2]))
    cell = np.floor((along + 1.4) / 0.085).astype(int)
    rng = np.random.default_rng(17)
    # Writing: dashes on each strip, words of five signs with a gap between
    book = rng.random((PAGES, len(cube.runs), 40)) < 0.52
    pages = np.stack([book[p][g.run, cell] & (cell % 6 != 5) for p in range(PAGES)])
    folds = np.flatnonzero((g.post | (g.y > 0.85)) & (g.lane < 0.55))
    hang = np.where(g.post, 1 - g.up, np.minimum(np.abs(g.x), np.abs(g.z)))[folds]
    return {"near": np.where(g.z > 0, 1.0, 0.65).astype(np.float32), "folds": folds, "hang": hang.astype(np.float32), "slams": [],
            "tear": 0.0, "torn": 0, "bass": 0.0, "turned": 0, "hero": Hero("stab", 350, 1800), "score": Score(), "at": g, "pages": pages, "page": 0,
            "lift": 0.0, "side": 1.1, "aim": 1.1, "count": 0, "edge": 0.0, "goal": 0.0, "old": 0.0, "jerk": 9.0, "way": 1,
            "look": 0, "blink": 0.0, "hit": 0.0, "xyz": cube.xyz.astype(np.float32)}


def _hem(p, yaw, low, high):
    """Height above the hem of a hood that's lifted on the side facing ``yaw``: negative is uncovered."""
    out = (p[:, 0] * np.cos(yaw) + p[:, 2] * np.sin(yaw)) / 1.84
    return p[:, 1] - (low + (high - low) * np.clip(out, -0.2, 1))


def _whip(p, edge, spill, tail=1.6):
    """How far each light is behind a turning edge (radians): its hard line and the red that drains behind it."""
    behind = (edge - np.arctan2(p[:, 2], p[:, 0])) % TAU
    reach = np.hypot(p[:, 0], p[:, 2])
    line = np.minimum(behind, TAU - behind) * reach < 0.17
    return behind, line, np.where(behind < spill, np.exp(-behind / tail), 0)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p = s.ear, st["xyz"]
    beats = 0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1)) if s.drops else 0.0  # a verse goes back to the start
    cover = 1 - storm                                        # how much of the verse's hood is there
    if h.note:
        st["page"] = (st["page"] + 1) % PAGES
        st["lift"] = 1.0
    else:
        st["lift"] *= np.exp(-beats / (2.2 if h.on else 0.55))
    if ear.beat:
        st["count"] += 1
        st["hit"] = 1.0
        if st["count"] % 8 == 0:                             # he turns to somebody else in the crowd
            st["turned"] += 1
            st["aim"] = TAU / 4 + (-0.75, 0.75, 0.0, 0.9, -0.9, 0.3)[st["turned"] % 6]
        st["old"], st["jerk"] = st["goal"], 0.0
        if st["count"] % 16 == 0:
            st["way"] = -st["way"]
        st["goal"] += st["way"] * TAU / (6 if st["count"] % 4 else 3)
    st["hit"] *= np.exp(-beats / 0.4)
    st["side"] += (st["aim"] - st["side"]) * (1 - np.exp(-beats / 0.25))
    st["jerk"] += beats
    st["edge"] = st["old"] + (st["goal"] - st["old"]) * min(1.0, st["jerk"] / 0.3) ** 0.6
    words = st["pages"][st["page"]]

    # --- the drop: the hood whipped round, red pouring out behind it
    if storm > 0.02:
        part, twice = s.scene % 3, s.drops >= 2
        if part == 1:                                        # its axis has fallen over
            q = turned(p, yaw=0.4 * st["count"] / 8, roll=TAU / 4)
        elif part == 2:
            q = turned(p, pitch=0.62, roll=0.5)
        else:
            q = p
        way = st["way"]
        hot = 0.75 + 0.45 * st["hit"]
        turn = st["edge"] if way > 0 else -st["edge"]        # so the spill is always behind
        m = q if way > 0 else q * np.array([1, 1, -1], np.float32)
        behind, line, red = _whip(m, turn, (2.3 - 0.4 * twice) + 1.6 * np.exp(-s.since / 1.5), 1.7 + 2 * np.exp(-s.since / 1.5))
        torn = np.where(words, 1.0, np.clip(1.9 - behind * 0.9, 0.06, 1))   # solid at the edge, tatters further back
        add(rgb, c["rust"], red * torn * 1.6 * hot * storm)
        add(rgb, c["bone"], line * (0.85 + 0.5 * st["hit"]) * storm)
        if twice:                                            # the other hood, on the far side, turns against it
            m2 = m * np.array([1, 1, -1], np.float32)
            behind2, line2, red2 = _whip(m2, turn + np.pi, 1.5, 1.2)
            add(rgb, c["ember"], red2 * np.where(words, 1.0, 0.15) * hot * storm)
            add(rgb, c["bone"], line2 * 0.9 * storm)
    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- the hood: black, a thin hem, and the writing under it while it's lifted
    light = alive * s.hero_light
    if cover > 0.02:
        low = -1.36
        high = -0.85 + 1.5 * st["lift"] * (0.55 + 0.45 * s.drive)
        d = _hem(p, st["side"], low, high)
        seen = d < 0
        fresh = 0.40 + 0.60 * st["lift"]
        add(rgb, c["sand"], seen * words * fresh * cover * light * (0.25 + 0.75 * s.drive))
        add(rgb, c["bone"], (np.abs(d - 0.04) < 0.045) * (0.35 + 0.8 * st["lift"]) * cover * light)
        # A kick stamps the cloth down: one dull red line round the ground
        add(rgb, c["rust"], (p[:, 1] < -1.2) * ~seen * st["hit"] * s.drive * 0.9 * cover * light)
    # In the drop a stab tears a slit open: writing on the post the edge has just left
    elif st["lift"] > 0.05:
        slit = np.abs((g.around * TAU - st["edge"]) % TAU - np.pi) < 0.32
        rgb += c["bone"] * (slit * words * st["lift"] * 1.1 * storm * light)[:, None]

    # --- the cloth, whenever the band plays: only in what is still dark
    go = s.drive * alive * min(1.0, 0.4 + s.opened / 24) * s.light
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.12)))
    st["tear"] = 1.0 if ear.snap else st["tear"] * np.exp(-beats / 0.4)
    st["torn"] += int(ear.snap)
    if ear.kick:
        st["slams"] = st["slams"][-1:] + [0.0]
    if go > 0.25:
        dark, near = rgb.max(axis=1) < 0.10, st["near"]
        dark &= p[:, 2] > 0.0  # all of this is for the crowd: the hood has the back to itself
        go *= 0.8 + 0.2 * storm
        if st["tear"] > 0.14:
            half = (p[:, 0] > 0) == (st["torn"] % 2 == 0)
            page = st["pages"][(st["page"] + 4) % PAGES] & half & dark
            add(rgb, c["sand"], page * near * (0.95 * st["tear"] * go))
        for age in st["slams"]:
            behind = p[:, 1] - (1.45 - 3.0 * min(1.0, age / 0.8) ** 1.4)  # it falls, and lies there a moment
            much = (behind > 0) * np.clip(1 - behind / 0.55, 0, 1) * dark * near * go * min(1.0, 2.2 - 1.6 * age)
            lit = np.flatnonzero(much > 0.01)
            tone = np.where((behind[lit] < 0.12)[:, None], c["bone"], c["rust"])
            rgb[lit] += tone * much[lit, None].astype(np.float32)
        i = st["folds"]
        lining = (st["hang"] < 0.02 + 0.42 * st["bass"]) & (rgb[i].max(axis=1) < 0.10)
        add(rgb, c["ember"], lining * near[i] * (0.26 + 0.40 * st["bass"]) * go, i)
    st["slams"] = [age + beats for age in st["slams"] if age + beats < 1.35]

    # --- the eyes, when there's hardly anything else
    st["blink"] += beats
    if st["blink"] > 13:
        st["blink"] = 0.0
        st["look"] += 1 + st["look"] % 2
    still = (1 - s.drive) * cover * light
    if still > 0.02:
        face = st["look"] % 4
        u, out = ((g.x, g.z), (g.z, g.x), (g.x, -g.z), (g.z, -g.x))[face]
        lid = min(1.0, 4 * abs(np.sin(np.pi * st["blink"] / 13)))
        gaze = 0.12 * np.sin(st["blink"] * 0.5)
        eyes = (np.abs(np.abs(u - gaze) - 0.33) < 0.13) & (out > 0.8) & (np.abs(g.y - 0.92) < 0.10 * lid)
        rgb += c["ember"] * (eyes * 1.3 * still)[:, None]
