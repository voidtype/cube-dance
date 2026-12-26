"""One tear. A silver-blue bead swells at a front top corner while she sings, trembles, and runs down one post alone,
leaving a wet line and a ring in the puddle along the floor. The next one falls down the other post. When the drums come,
rows of tears run down with them, round heads and tapering tails, and the snare turns one row blush pink. The drop turns
it all round: every falling tear stops, and hundreds run up out of the floor, up the posts, and meet over the doorway.
After each eight bars they change: both sides, sobbing side to side, a fine fast rain, up and down colliding.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Cry for You - Weaver Remix", "artist": "September/Weaver", "bpm": 169.0, "seconds": 357}
SWATCHES = {"silver": "#62a4ff", "deep": "#1238e0", "blush": "#ff3f8e", "wet": "#2f5cff", "white": "#f4f8ff"}
FLOOR, BOTTOM, TOP, MIDDLE = 0.0, 1.0, 3.0, 4.0  # along the path a tear takes: floor, post, top rail


def setup(cube):
    at = Place(cube)
    p = cube.xyz / 1.3
    axis = np.abs(p).argmin(axis=1)
    u = np.abs(p[np.arange(cube.n), axis])
    path = np.where(at.post | at.corner, 2 + p[:, 1], np.where(p[:, 1] > 0, 4 - u, u)).astype(np.float32)
    # which half of the cube, seen by the crowd. Lights in the middle of the side rails follow their own end
    half = np.where(p[:, 0] >= 0, 1.0, -1.0).astype(np.float32)
    front = p[:, 2] > 0.7
    return {"hero": Hero("voice"), "score": Score(), "at": at, "path": path, "half": half, "front": front,
            "x": p[:, 0].astype(np.float32), "dim": np.where(front, 1.0, 0.5).astype(np.float32),
            "bead": 0.0, "side": 1.0, "tears": [], "rows": [], "wet": [0.0, 0.0], "rings": [], "fine": 0.0,
            "brim": 0.0, "sob": 1.0, "dry": 9.0}


def tear(path, head, way, size, lane):
    """A tear going up (way 1) or down (-1): a round head, and a tail that narrows to one line of lights."""
    behind = (head - path) * way
    body = (behind > 0) & (behind < size * (1.05 - 0.75 * lane))
    return body * (1 - 0.75 * np.clip(behind / size, 0, 1))


def add(rgb, tone, amount):
    rgb += tone * amount[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, path, half, front = s.ear, st["path"], st["half"], st["front"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["tears"].clear(), st["rows"].clear(), st["rings"].clear()
        st["bead"], st["wet"] = 0.0, [0.0, 0.0]
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, s.storm
    up = storm > 0.55 and s.drops > 0
    scene = s.scene % 4 if up else 0
    way = 1 if up else -1

    if s.drop:  # everything that was falling turns round, and a long tide rises out of the floor
        for one in st["tears"]:
            one[1], one[2] = 1, 0.8
        for one in st["rows"]:
            one[1] = 1
        st["rows"] = st["rows"][-2:] + [[FLOOR, 1, 2.6, 0.0, "silver"]]

    # --- the puddle: the floor rail holds water, and rings run out from where a tear lands
    shore = path < 1.02
    st["wet"] = [w * np.exp(-beats / 9) for w in st["wet"]]
    ripple = np.zeros_like(path)
    for ring in st["rings"]:
        ring[1] += beats
        gap = np.abs(np.abs(st["x"] - ring[0]) - 0.9 * ring[1])
        ripple += np.clip(1 - gap / 0.13, 0, 1) * np.exp(-ring[1] / 1.2)
    st["rings"] = [r for r in st["rings"] if r[1] < 3][-5:]
    pool = 0.20 + 0.25 * max(st["wet"])
    add(rgb, c["deep"], (shore & front & (g.lane < 0.6)) * ((pool + 0.25 * ear.rumble) * alive * (1 - 0.6 * storm)))
    add(rgb, c["silver"], (shore & front) * ripple * (0.9 * alive))

    # --- rows of tears, one for each beat
    if ear.beat and drive > 0.4 and s.since > 0.9:
        st["sob"] = -st["sob"]
        n = ear.beats
        who = st["sob"] if scene == 1 or not up else 0.0
        tone = ("silver", "deep")[n % 2]
        size = 1.5 if scene == 1 else 0.7 if scene == 2 else 0.85
        start, go = (FLOOR, 1) if up else (MIDDLE, -1)
        st["rows"].append([start, go, size, who, tone])
        if scene == 3 or up and s.drops >= 3 and scene == 0:
            st["rows"].append([MIDDLE, -1, 0.8, 0.0, "deep"])
    st["dry"] += beats
    if ear.snap and drive > 0.4 and st["rows"] and st["dry"] > 3.5:
        st["dry"] = 0.0
        st["rows"][-1][4] = "blush"
    speed = (1.0, 1.15, 1.6, 1.0)[scene]
    glow = (0.62 + 0.38 * storm) * alive * (1 + 0.4 * np.exp(-s.since / 8))
    hang = 0.25 if s.since < 0.5 else 1.0  # the moment of turning
    for one in st["rows"]:
        one[0] += one[1] * beats * speed * hang * (1.0 + 0.5 * ear.thump)
        shape = tear(path, one[0], one[1], one[2], g.lane)
        if one[3]:
            shape = shape * (half == one[3])
        elif not up:
            shape = shape * front
        add(rgb, c[one[4]], shape * glow * st["dim"])
    st["rows"] = [r for r in st["rows"] if -r[2] < r[0] < 4 + r[2]][-8:]

    # --- the fine ones: hundreds, each light strip with its own
    if up:
        st["fine"] += beats * (1.5 if scene == 2 else 0.8)
        run = (path * 1.3 - st["fine"] * (0.8 + 0.4 * g.lane) + 7 * g.lane) % 1.0
        many = 0.7 if scene == 2 else 0.25
        spark = np.clip((run - 0.72) / 0.28, 0, 1) * (g.lane < many)
        add(rgb, c["white" if scene == 2 else "wet"], spark * ((0.45 + 0.4 * ear.air) * storm * alive) * st["dim"])
        # where they meet over the doorway they burst
        crown = front & (path > 4 - 0.55 * ear.thump - 0.12)
        add(rgb, c["blush" if s.drops % 2 == 0 else "white"], crown * (0.75 * ear.thump * storm * alive))
        if scene == 3:  # up meets down half way up the posts
            splash = np.clip((0.34 * ear.crack + 0.04 - np.abs(path - 2)) * 9, 0, 1)
            add(rgb, c["blush"], splash * (ear.crack * alive) * st["dim"])

    if s.togo < 8:
        rgb *= 0.3 + 0.7 * s.togo / 8
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the one tear. Her voice fills the rim over the doorway, then the bead, and it runs
    here = alive * s.hero_light
    st["brim"] += (h.level * (h.on or h.shine > 0.3) - st["brim"]) * (1 - np.exp(-beats / 0.35))
    rim = front & ~g.post & ~g.corner & (path > 2.75)
    reach = 3.0 + 1.0 * st["brim"]
    add(rgb, c["silver"], (rim & (path < reach) & (g.lane < 0.4)) * ((0.2 + 0.4 * st["brim"]) * here))
    add(rgb, c["white"], (rim & (np.abs(path - reach + 0.13) < 0.13)) * (min(1.0, 1.6 * st["brim"]) * here))
    st["bead"] = min(1.0, st["bead"] + beats * (0.05 + 0.32 * h.level) * (0.3 + alive))
    if h.note:
        st["bead"] = min(1.0, st["bead"] + 0.14)
    full = st["bead"]
    shake = 0.03 * np.sin(f.t * 34) * np.clip(full * 3 - 2, 0, 1)
    round_ = np.clip((0.12 + 0.36 * full - np.abs(path - 2.95 - shake)) * 12, 0, 1)
    add(rgb, c["white"], round_ * (front & (half == st["side"]) & (st["x"] * st["side"] > 0.7)) * ((0.35 + 0.75 * full) * here))
    if full >= 1.0 and (ear.beat or ear.snap or h.note or drive < 0.3):
        st["tears"] = st["tears"][-3:] + [[2.9, way, 0.05, st["side"]]]
        st["bead"], st["side"] = 0.0, -st["side"]
    for one in st["tears"]:
        one[2] = min(1.5, one[2] + beats * 0.55)
        was = one[0]
        one[0] += one[1] * one[2] * beats
        mine = front & (half == one[3])
        behind = (one[0] - path) * one[1]
        drop = np.clip((0.21 - np.abs(behind - 0.17)) * 14, 0, 1)
        add(rgb, c["white"], drop * mine * (1.1 * here))
        if one[1] < 0:
            k = int(one[3] > 0)
            st["wet"][k] = max(st["wet"][k], 0.8 if one[0] < 2.2 else 0.0)
            trail = (behind > 0.2) & (behind < 1.1 * (1.1 - g.lane)) & (path < 2.95) & g.post
            add(rgb, c["silver"], (trail & mine) * (0.55 * here))
            if was > BOTTOM >= one[0]:
                st["rings"].append([one[3], 0.0])
    st["tears"] = [q for q in st["tears"] if -0.5 < q[0] < 4.5]
    for k, side in enumerate((-1.0, 1.0)):  # the wet line dries slowly from the top
        if st["wet"][k] > 0.03:
            line = front & g.post & (half == side) & (path < 1.0 + 2.4 * st["wet"][k]) & (g.lane < 0.65)
            add(rgb, c["wet"], line * (0.75 * st["wet"][k] * here * (1 - 0.7 * storm)))
