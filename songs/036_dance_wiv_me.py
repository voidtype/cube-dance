"""Grime in a disco, 2008: hot pink shutter shades, big lime trainers and a chequered floor.

The cube wears the shades: a brow bar and slatted lenses hang on one side of the top, and each
syllable jumps to the next slat, down one lens and then down the other. Below, two trainers do the
two-step, one foot a beat. The intro is a single trainer tapping under a brow bar, verses are only
feet and slats, and floor tiles belong to the choruses. Before a drop the shades slip down the nose.
Drop one stomps a burst of lime chequers out of that very foot. Drop two brings the partner: two big
chequered boxes, lime and pink, that waltz round each other and go white where they overlap. On
drop three the cube itself is the dancer, with two giant legs kicking under the shades.
In between, the floor is a lift, a mirrorball slides by, and the feet walk up the posts and over the
ceiling. In a breakdown the floor goes and the shades tilt.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "Dance Wiv Me - Radio Edit", "artist": "Dizzee Rascal/Calvin Harris/Chrom3", "bpm": 111.99, "seconds": 203}
SWATCHES = {"shades": "#ff0f7b", "trainer": "#a8ff00", "sole": "#fff6e0", "floor": "#1238ff", "ball": "#8a4dff"}

H = 1.3
FLOOR = np.array([(-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)], np.float32) * H
# Along the floor, up a post, over the ceiling, down the far post, and across to the other side
CEILING = np.array([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (1, 1, -1), (1, -1, -1), (-1, -1, -1), (-1, 1, -1), (-1, 1, 1)],
                   np.float32) * H
TILE = 2 * H / 5  # five squares to an edge


# What each chorus does, eight bars at a time
ACTS = (("step", "lift", "ball", "moonwalk"), ("wall", "partners", "lift", "wall"), ("legs", "partners", "wall", "legs"))


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    cell = np.clip(np.floor((xyz + H) / TILE), 0, 4).astype(int)
    angle = np.arctan2(xyz[:, 2], xyz[:, 0]) / (2 * np.pi) % 1.0
    row = np.clip(((xyz[:, 1] + H) / (2 * H) * 7).astype(int), 0, 6)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "xyz": xyz,
            "odd": cell.sum(axis=1) % 2, "angle": angle.astype(np.float32), "row": row, "way": np.where(row % 2, 1.0, -1.0).astype(np.float32),
            "sparse": cube.rng.random((7, 24)) < 0.14,
            "feet": np.array([0.25, 0.75]), "was": np.array([0.25, 0.75]), "step": 9.0, "foot": 0, "path": 0,
            "swap": 0, "yaw": 0.0, "face": 0, "word": 0, "fall": 0.0, "big": 0.0, "slip": 0.0, "roll": 0.0,
            "burst": 99.0, "from": FLOOR[0].copy(), "turns": 0.0, "glow": 0.0, "stomp": 0.0, "quiet": 0.0}


def place(path, u):
    """The spot u edges along a closed path, and the way it's heading."""
    i = int(np.floor(u)) % len(path)
    a, b = path[i], path[(i + 1) % len(path)]
    return (a + (b - a) * (u % 1.0)).astype(np.float32), ((b - a) / (2 * H)).astype(np.float32)


def far(p):
    return np.sqrt(np.einsum("ij,ij->i", p, p))


def add(rgb, amount, colour):
    """Light only where there is some, which is most of the cost saved."""
    on = np.flatnonzero(amount)
    rgb[on] += np.asarray(amount[on], np.float32)[:, None] * colour


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["burst"], st["step"], st["was"], st["path"] = 99.0, 9.0, np.array([0.25, 0.75]), 0
        st["feet"] = st["was"].copy()
    heard = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    ease("quiet", float(s.drive < 0.45 and s.opened >= 8), 2.0, 0.15)
    floor_on = 1 - st["quiet"]
    ease("big", float(s.storm > 0.62), 0.6)
    big = st["big"] > 0.5  # a chorus. Verses keep to feet and slats
    act = ACTS[(s.drops - 1) % 3] if s.drops else ("step",)
    show = act[s.scene % len(act)] if big else "step"
    if st["burst"] < 7 and s.drops % 3 == 2:
        show = "partners"  # drop two is theirs, then the feet take the walls
    wild = show == "wall"
    if s.drop:
        st["burst"], st["fall"], st["stomp"] = 0.0, 0.8, 1.0
        st["big"], big, show = 1.0, True, ("step", "partners", "legs")[(s.drops - 1) % 3]
        wild = False
    path = CEILING if st["path"] else FLOOR

    # --- the two-step: whichever foot is behind goes next -----------------------
    st["step"] += beats
    st["burst"] += beats
    st["stomp"] *= np.exp(-beats / 0.7)
    if ear.beat:
        st["swap"] += 1
        if s.opened > 8 or s.storm > 0.5:
            if int(wild) != st["path"]:  # both paths begin on the same edge
                st["path"], st["feet"] = int(wild), np.array([0.25, 0.75])
                path = CEILING if wild else FLOOR
            back = show == "moonwalk"
            st["was"] = st["feet"].copy()
            order = st["feet"] if not back else -st["feet"]
            st["foot"] = int(order.argmin())
            st["feet"][st["foot"]] += -1.0 if back else 1.0
        else:
            st["foot"], st["was"] = 0, st["feet"].copy()  # just tapping
        st["step"] = 0.0
        if s.drop:
            st["from"] = place(path, st["feet"][st["foot"]])[0]
    p = min(1.0, st["step"] / 0.42)
    p = p * p * (3 - 2 * p)
    landing = np.exp(-max(0.0, st["step"] - 0.3) / 0.9)
    spots = []
    for i in (0, 1):
        at, along = place(path, st["was"][i] + (st["feet"][i] - st["was"][i]) * p)
        spots.append((at, along))

    # --- the floor lights around the feet, and squares swap on the beat ----------
    grown = 0.6 * np.clip((s.opened - 16) / 8, 0, 1) if s.drops == 0 else st["big"]
    square = st["odd"] == st["swap"] % 2
    low = (xyz[:, 1] < -0.95) if not st["path"] else np.ones(len(xyz), bool)
    gap = np.minimum(*(far(xyz - at) for at, _ in spots))
    reach = (0.9 + 0.75 * s.storm) * grown
    if show == "lift" and floor_on > 0.5:  # the whole floor is a lift, a storey a beat
        storey = (0, 1, 2, 3, 4, 3, 2, 1)[st["swap"] % 8]
        low, reach = np.abs(xyz[:, 1] - (storey - 2) * TILE) < TILE / 2, 9.0
    tiles = square * low * (gap < reach) * (0.35 + 0.65 * landing)
    paint = tiles * floor_on * (0.35 + 0.65 * s.storm) * heard * (show not in ("partners", "legs"))

    add(rgb, paint, c["floor"])

    # --- drop one: lime chequers burst out of the stomp in a shell ------------------
    if st["burst"] < 6 and s.drops % 3 == 1:
        r = far(xyz - st["from"])
        front = 2.6 + 0.7 * st["burst"]  # metres: big on the beat itself, gone past the far corner in three
        shell = (r < front) & (r > front - 2.4) & square
        rgb[shell] = 0
        add(rgb, shell & (r < front - 0.3), c["trainer"])
        add(rgb, shell & (r >= front - 0.3), c["sole"])

    # --- drop two: a lime box and a pink box waltz, white where they overlap ---------
    fresh = np.exp(-max(0.0, st["burst"] - 0.6) / 0.8)
    pulse = heard * (0.45 + 0.55 * landing)
    if show == "partners":
        turn = (st["swap"] - 1 + p) * np.pi / 4
        # Close on one bar, at arm's length on the next
        big_box = np.array([0.85, 0.95, 0.85], np.float32) + np.float32(0.35 * fresh)
        apart = 1.0 + 0.6 * np.sin((st["swap"] - 1 + p) * np.pi / 4)
        lead, follow = ((np.abs(turned(xyz, yaw=way * turn, at=(0.85 * np.cos(at), lift, 0.85 * np.sin(at)))) - big_box).max(axis=1)
                        for at, way, lift in ((turn, 1, -0.4), (turn + apart, -1, 0.4)))
        both = (lead < 0) & (follow < 0)
        for d, colour in ((lead, c["trainer"]), (follow, c["shades"])):
            lit = np.where(np.abs(d) < 0.07, max(heard, fresh), (d < 0) * np.where(square, max(pulse, fresh), 0.8 * fresh))
            add(rgb, lit * ~both, colour)
        add(rgb, both * (0.4 * heard + 0.6 * max(pulse, fresh)), c["sole"])

    # --- drop three: the cube is the dancer. Two legs from the hip, one kicks each beat ----
    if show == "legs":
        q = turned(xyz, yaw=st["yaw"], at=(0, 1.45, 0))
        wide = 0.2 + 0.4 * fresh
        limbs = []
        for i, way in enumerate((-1, 1)):
            now = p if st["swap"] % 2 == i else 1 - p
            swing = 0.45 + 0.45 * now  # planted under the hip, or kicked up to the post
            limbs.append((np.abs(q[:, 0] * way * np.cos(swing) + q[:, 1] * np.sin(swing)) < wide) & (q[:, 0] * way > -0.3))
        both = limbs[0] & limbs[1]
        shoe = q[:, 1] < -2.6
        for i, (limb, colour) in enumerate(zip(limbs, (c["trainer"], c["shades"]))):
            bright = max(heard * (1.0 if st["swap"] % 2 == i else 0.45), fresh)
            add(rgb, (limb & ~both) * np.float32(bright), colour)
            add(rgb, (limb & shoe & (np.abs(q[:, 2]) < 0.9)) * np.float32(0.6 * bright), c["sole"])
        add(rgb, both * np.float32(max(heard * 0.6, fresh)), c["sole"])

    # --- mirrorball squares, rows sliding against each other -----------------------
    ball = max(st["quiet"], 0.9 * (show == "ball"))
    st["turns"] += beats / 32
    if ball > 0.02:
        col = np.floor((st["angle"] + st["way"] * st["turns"]) * 24).astype(int) % 24
        add(rgb, st["sparse"][st["row"], col] * (ball * heard * 0.75), c["ball"])
    rgb *= s.light

    # --- trainers: lime upper, white toe. The floor stays dark right round them -----
    tap = np.exp(-st["step"] / 0.8)
    for i, (at, along) in enumerate(spots):
        there = 1.0 if i == 0 or s.opened > 8 or s.storm > 0.5 else 0.0
        there *= (1 - 0.85 * st["quiet"]) * (show not in ("partners", "legs"))
        if there < 0.02:
            continue
        off = xyz - at
        forward = off @ along
        side = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", off, off) - forward**2))
        rgb[(np.abs(forward) < 0.55) & (side < 0.4)] *= 1 - there
        shoe = (np.abs(forward) < 0.42) & (side < 0.38)
        toe = shoe & (forward > 0.2)
        bright = (0.45 + 0.55 * (tap if i == st["foot"] else 0.25)) * there * heard * s.light
        rgb[shoe & ~toe] += np.float32(bright) * c["trainer"]
        rgb[toe] += np.float32(bright) * c["sole"]

    # --- the shades, last and on top ----------------------------------------------
    if h.note:
        st["word"] += 1
    st["face"] = (s.opened // 16) % 4 if s.opened else 0
    turn = (st["face"] * np.pi / 2 - st["yaw"] + np.pi) % (2 * np.pi) - np.pi
    st["yaw"] += turn * (1 - np.exp(-beats / 0.3))
    st["fall"] *= np.exp(-beats / 0.6)
    ease("slip", float(np.clip(1.15 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0, 0.3, 0.1)
    ease("roll", 0.3 * st["quiet"] * np.sin(st["turns"] * 2 * np.pi * 2), 1.0)
    drop_by = 1.3 * max(st["fall"], st["slip"])  # slipping down the nose, then pushed back up
    cy, sy, cr, sr = np.cos(st["yaw"]), np.sin(st["yaw"]), np.cos(st["roll"]), np.sin(st["roll"])
    head = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    q = (xyz + np.array([0, drop_by, 0], np.float32)) @ head.T.astype(np.float32)
    fronts = q[:, 2] > 0.75
    brow = fronts & (np.abs(q[:, 1] - 1.22) < 0.13)
    arm = (~fronts) & (q[:, 1] > 1.24) & (q[:, 2] > -0.9)
    lens = fronts & (s.opened > 15 or s.drops > 0) & (q[:, 1] < 1.09) & (q[:, 1] > 0.01)
    slat = np.floor((1.09 - q[:, 1]) / 0.27)
    slats = lens & ((1.09 - q[:, 1]) / 0.27 % 1.0 < 0.55)
    ease("glow", h.level, 0.08, 0.5)
    say = 0.3 + 0.7 * st["glow"]
    # The syllable's own slat is full on, the rest of that lens is dim, and the other lens rests in a verse
    mine = q[:, 0] * (1 if st["word"] // 4 % 2 else -1) > 0
    spoken = mine & (slat == st["word"] % 4) & slats
    pick = np.where(spoken, 1.0, np.where(mine, 0.4, 0.22 * big + 0.3 * st["quiet"]))
    worn = np.maximum(brow * ((0.5 if big else 0.25) + 0.5 * st["glow"]), np.maximum(arm * 0.3 * (s.drops > 0) * big * (1 - st["quiet"]), slats * say * pick))
    worn = np.maximum(worn, (brow | slats) * st["fall"])
    shown = np.clip(max(1.2 * h.level * (s.opened > 7), (s.opened - 24) / 8 if s.drops else 0, s.storm), 0.1, 1)
    worn = worn * shown * s.hero_light**2 * max(heard, 0.2)
    rgb[worn > 0.05] *= 0.15
    add(rgb, worn, c["shades"])
    hot = np.clip(h.level - 0.75, 0, 0.25) * 1.6  # a loud word goes white-hot
    add(rgb, worn * hot, c["sole"])
    add(rgb, spoken * worn * np.exp(-h.since / (0.5 * s.span)), c["sole"])  # each new one lands white
    np.clip(rgb, 0, 1, out=rgb)
