"""Grime in a disco, 2008: hot pink shutter shades, big lime trainers and a chequered floor.

The cube wears the shades. A brow bar, two arms and slatted lenses hang on one side of the top,
and every syllable flicks the slats and leans on one lens. Every so often the head turns. Below,
two trainers do the two-step, one foot a beat, and floor tiles only light around the foot that
has just landed. The intro is a single trainer tapping under a dim brow bar, then a pair, then the floor.
On a drop the foot stomps: a shell of 3D chequers bursts out of that very spot, swapping
squares on the beat, while the shades fall down the frame and get pushed back up.
Later the whole floor becomes a lift that climbs and sinks one storey a beat. In a breakdown the floor goes, the shades tilt, and a few mirrorball squares slide by. From the
second drop the trainers leave the floor and dance up the posts and across the ceiling.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dance Wiv Me - Radio Edit", "artist": "Dizzee Rascal/Calvin Harris/Chrom3", "bpm": 111.99, "seconds": 203}
SWATCHES = {"shades": "#ff0f7b", "trainer": "#a8ff00", "sole": "#fff6e0", "floor": "#1238ff", "ball": "#8a4dff"}

H = 1.3
FLOOR = np.array([(-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)], np.float32) * H
# Along the floor, up a post, over the ceiling, down the far post, and across to the other side
CEILING = np.array([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (1, 1, -1), (1, -1, -1), (-1, -1, -1), (-1, 1, -1), (-1, 1, 1)],
                   np.float32) * H
TILE = 2 * H / 5  # five squares to an edge


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    cell = np.clip(np.floor((xyz + H) / TILE), 0, 4).astype(int)
    angle = np.arctan2(xyz[:, 2], xyz[:, 0]) / (2 * np.pi) % 1.0
    row = np.clip(((xyz[:, 1] + H) / (2 * H) * 7).astype(int), 0, 6)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "xyz": xyz,
            "odd": cell.sum(axis=1) % 2, "angle": angle.astype(np.float32), "row": row, "way": np.where(row % 2, 1.0, -1.0).astype(np.float32),
            "sparse": cube.rng.random((7, 24)) < 0.14,
            "feet": np.array([0.25, 0.75]), "was": np.array([0.25, 0.75]), "step": 9.0, "foot": 0, "path": 0,
            "swap": 0, "yaw": 0.0, "face": 0, "flick": 0.0, "lens": 1.0, "slide": 0.0, "fall": 0.0, "roll": 0.0,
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
    wild = s.drops >= 2 and s.scene % 2 == 0  # up the walls
    if s.drop:
        st["burst"], st["fall"], st["stomp"] = 0.0, 1.0, 1.0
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
            back = s.scene % 4 == 3  # the moonwalk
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
    grown = np.clip((s.opened - 8) / 8, 0, 1) if s.drops == 0 else 1.0
    square = st["odd"] == st["swap"] % 2
    low = (xyz[:, 1] < -0.95) if not st["path"] else np.ones(len(xyz), bool)
    gap = np.minimum(*(far(xyz - at) for at, _ in spots))
    reach = (0.9 + 0.75 * s.storm) * grown
    if s.scene % 4 == 1 and s.drops and floor_on > 0.5:  # the whole floor is a lift, a storey a beat
        storey = (0, 1, 2, 3, 4, 3, 2, 1)[st["swap"] % 8]
        low, reach = np.abs(xyz[:, 1] - (storey - 2) * TILE) < TILE / 2, 9.0
    tiles = square * low * (gap < reach) * (0.35 + 0.65 * landing)
    paint = tiles * floor_on * (0.35 + 0.65 * s.storm) * heard

    # --- the drop: chequers burst out of the stomp in a shell ----------------------
    if st["burst"] < 9:
        r = far(xyz - st["from"])
        front = 0.9 + 1.1 * st["burst"]  # metres, reaches the far corner after about three beats
        shell = (r < front) & (r > front - 1.7)
        paint = np.maximum(paint, shell * square * min(1.0, (9 - st["burst"]) / 3))
    add(rgb, paint, c["floor"])
    if st["burst"] < 9:
        edge = np.clip(1 - np.abs(r - front + 0.16) / 0.16, 0, 1) * square
        add(rgb, edge, c["sole"])

    # --- mirrorball squares, rows sliding against each other -----------------------
    ball = max(st["quiet"], 0.8 * (s.storm > 0.5 and s.scene % 4 == 2))
    st["turns"] += beats / 32
    if ball > 0.02:
        col = np.floor((st["angle"] + st["way"] * st["turns"]) * 24).astype(int) % 24
        add(rgb, st["sparse"][st["row"], col] * (ball * heard * 0.6), c["ball"])
    rgb *= s.light

    # --- trainers: lime upper, white toe. The floor stays dark right round them -----
    tap = np.exp(-st["step"] / 0.8)
    for i, (at, along) in enumerate(spots):
        there = 1.0 if i == 0 or s.opened > 8 or s.storm > 0.5 else 0.0
        there *= 1 - 0.85 * st["quiet"]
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
        st["flick"] += 0.5
        st["lens"] = -st["lens"]
    ease("slide", st["flick"], 0.12)
    st["face"] = (s.opened // 16) % 4 if s.opened else 0
    turn = (st["face"] * np.pi / 2 - st["yaw"] + np.pi) % (2 * np.pi) - np.pi
    st["yaw"] += turn * (1 - np.exp(-beats / 0.3))
    st["fall"] *= np.exp(-beats / 1.6)
    ease("roll", 0.3 * st["quiet"] * np.sin(st["turns"] * 2 * np.pi * 2), 1.0)
    drop_by = 1.9 * st["fall"]
    cy, sy, cr, sr = np.cos(st["yaw"]), np.sin(st["yaw"]), np.cos(st["roll"]), np.sin(st["roll"])
    head = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    q = (xyz + np.array([0, drop_by, 0], np.float32)) @ head.T.astype(np.float32)
    fronts = q[:, 2] > 0.75
    brow = fronts & (np.abs(q[:, 1] - 1.22) < 0.13)
    arm = (~fronts) & (q[:, 1] > 1.24) & (q[:, 2] > -0.9)
    lens = fronts & (s.opened > 7 or s.drops > 0) & (q[:, 1] < 1.09) & (q[:, 1] > 0.0)
    slats = lens & ((q[:, 1] / 0.27 + st["slide"] % 1.0) % 1.0 < 0.5)
    ease("glow", h.level, 0.08, 0.5)
    say = 0.3 + 0.7 * st["glow"]
    pick = np.where(q[:, 0] * st["lens"] > 0, 1.0, 0.35 + 0.3 * st["quiet"])
    worn = np.maximum(brow * (0.5 + 0.5 * st["glow"]), np.maximum(arm * 0.3 * (s.drops > 0) * (1 - st["quiet"]), slats * say * pick))
    worn = np.maximum(worn, (brow | slats) * st["fall"])
    shown = np.clip(max(1.2 * h.level * (s.opened > 7), (s.opened - 24) / 8 if s.drops else 0, s.storm), 0.1, 1)
    worn = worn * shown * s.hero_light * max(heard, 0.2)
    rgb[worn > 0.05] *= 0.15
    add(rgb, worn, c["shades"])
    hot = np.clip(h.level - 0.75, 0, 0.25) * 1.6  # a loud word goes white-hot
    add(rgb, worn * hot, c["sole"])
    np.clip(rgb, 0, 1, out=rgb)
