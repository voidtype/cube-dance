"""A patchwork quilt, passed round a yard. A warm square of cloth, brick red, marigold or leaf green, each with
its own weave, is unrolled on the frame on every offbeat, where the guitar chops, and tacked down with a cream
cross-stitch in the nearest corner brace. The voice is the needle: each syllable pulls it one stitch further and
leaves a dashed thread behind. When the band drops out only the stitches glow. In the chorus four people take the
corners and toss the quilt up; it billows to the roof and floats back down. Later choruses toss it sideways too.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Could You Be Loved", "artist": "Bob Marley", "bpm": 103.29, "seconds": 240}
SWATCHES = {"brick": "#e02410", "marigold": "#ffa800", "leaf": "#1fae2c", "thread": "#fff2d0"}
KNOBS = {"billow": Knob(1.0, 0, 2.0), "patches": Knob(6, 3, 10)}
PADS = {"toss": Pad("fire", "marigold"), "patch": Pad("fire", "brick")}
CYCLE = (0, 1, 3, 2, 6, 7, 5, 4, 0)      # round all eight corners and home again


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1).astype(np.float32)
    axis = np.abs(p).argmin(1)
    along = np.take_along_axis(p, axis[:, None], 1)[:, 0]
    # two squares to an edge, with a dark seam between them and at the corners
    u = (np.abs(along) - 0.03) / 0.70
    patch = np.where((u >= 0) & (u <= 1) & ~g.corner, g.edge * 2 + (along > 0), 24)
    lane = np.zeros(cube.n, int)
    for i, part in enumerate(cube.runs):
        lane[part] = i % 2
    # four weaves: plain, broad stripes, checks, a hollow square
    u = np.clip(u, 0, 0.999)
    weave = np.stack((np.ones(cube.n), (u * 5).astype(int) % 2 == 0, ((u * 4).astype(int) + lane) % 2 == 0,
                      (u < 0.3) | (u > 0.7))).astype(np.float32)
    # where the thread goes: distance in edges round the cycle
    weave = weave.astype(np.float32)
    u = u.astype(np.float32)
    path = np.full(cube.n, -9.0, np.float32)
    for k in range(8):
        idx, far = cube.route(CYCLE[k], CYCLE[k + 1])
        new = path[idx] < 0
        path[idx[new]] = k + far[new]
    # each square's corner, and the next square to lay: the quilt goes round, not up and down the list
    middle = np.array([p[patch == i].mean(0) for i in range(24)])
    order = np.lexsort((middle[:, 1], np.round(np.arctan2(middle[:, 2], middle[:, 0]), 1)))
    signs = np.asarray(cube.corner_xyz) / 1.3
    near = ((middle[:, None] - signs[None])**2).sum(2).argmin(1)
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "p": p, "u": u, "patch": patch, "weave": weave,
            "path": path, "dash": (path * 6 % 1 < 0.58) & (path >= 0), "order": order, "near": near, "cross": np.flatnonzero(cube.diagonals), "corner": g.near,
            "age": np.full(25, 99.0), "life": np.zeros(25), "dye": np.zeros(25, int), "kind": np.zeros(25, int),
            "sewn": np.full(8, 99.0), "next": 0, "was": 0.0, "needle": 0.0, "goal": 0.0, "toss": 9.0, "tosses": 0,
            "mode": 0.0, "pull": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["age"][:] = st["sewn"][:] = 99.0
        st["toss"] = 9.0
    alive = min(1.0, 4 * f.energy)
    dyes = np.stack((c["brick"], c["marigold"], c["leaf"]))
    phase = f.audio.beat
    off = st["was"] < 0.5 <= phase and phase - st["was"] < 0.45      # the chop, halfway between two beats
    down = phase < st["was"] - 0.5
    st["was"] = phase
    band = float(np.clip((s.drive - 0.25) * 3, 0, 1))                # no band, no cloth

    # --- is it being tossed or sewn? A chorus opens with a toss, and every third scene tosses again
    tossing = s.drops > 0 and (s.since < 24 or s.storm > 0.4 and s.scene % 3 == 0 and s.since % 32 < 24)
    st["toss"] += beats
    if s.drop or f.pad["toss"].pressed or tossing and st["toss"] >= 3.6 and down:
        st["toss"] = 0.0
        st["tosses"] += 1
    flying = st["toss"] < 5
    st["mode"] += (flying - st["mode"]) * (1 - np.exp(-beats / 0.12))

    # --- lay a square on the offbeat, with its cross-stitch
    st["age"] += beats
    st["sewn"] += beats
    if (off and band > 0.3 and alive > 0.3 and not flying) or f.pad["patch"].pressed:
        for j in range(2 if s.scene % 3 == 2 and s.drops else 1):    # later on two people sew, across the yard
            i = st["order"][(st["next"] + 12 * j) % 24]
            st["age"][i], st["life"][i] = 0.0, k["patches"] / (1 + 0.4 * j)
            st["dye"][i], st["kind"][i] = (st["next"] + j) % 3, (st["next"] // 2 + j) % 4
            st["sewn"][st["near"][i]] = -0.25
        st["next"] += 1

    p, patch, u = st["p"], st["patch"], st["u"]
    cloth = np.zeros(f.cube.n, np.float32)
    dye = np.zeros(f.cube.n, int)
    bounce = 0.55 + 0.45 * s.ear.thump
    if st["mode"] < 0.95:
        age, life = st["age"], st["life"]
        rolled = 1 - np.exp(-age / 0.16)                             # unrolls quickly
        left = np.clip((age - life) / 0.7, 0, 1)                     # and is folded up again from the same end
        rolled[24], left[24] = 0.0, 1.0
        fresh = 0.75 + 0.9 * np.exp(-age / 0.5)
        lit = (u < rolled[patch] * 1.03) & (u >= left[patch]) & (patch < 24)
        i = np.flatnonzero(lit)
        q = patch[i]
        cloth[i] = st["weave"][st["kind"][q], i] * fresh[q] * bounce * (1 - st["mode"]) * band
        # the roll itself, a bright bar running along
        cloth[i] += 0.8 * (np.abs(u[i] - rolled[q]) < 0.09) * (age[q] < 0.6) * (1 - st["mode"])
        dye[i] = st["dye"][q]

    # --- the toss: up like a shot, corners last, then down on a cushion of air
    if st["mode"] > 0.05:
        turn = (st["tosses"] // 2) % 3 if s.drops >= 2 else 0
        a, b, v = ((p[:, 0], p[:, 2], p[:, 1]), (p[:, 1], p[:, 2], p[:, 0]), (p[:, 0], p[:, 1], -p[:, 2]))[turn]
        held = np.abs(a * b)                                         # 1 where the hands are
        t = np.clip(st["toss"] - 0.45 * held, 0, 4)
        rise = np.where(t < 1, 1 - (1 - t)**2.2, 0.5 + 0.5 * np.cos((t - 1) * np.pi / 3))
        top = -0.62 + 1.75 * rise + k["billow"] * 0.16 * np.sin(4.2 * (a - b) + 1.7 * st["toss"]) * (1 - held)
        deep = (top - v) / 0.5
        i = np.flatnonzero((deep > 0) & (deep < 2))
        ca, cb, row = ((a[i] + 1) * 1.499).astype(int), ((b[i] + 1) * 1.499).astype(int), deep[i].astype(int)
        seam = (np.abs((a[i] + 1) * 1.499 % 1 - 0.5) < 0.45) & (np.abs((b[i] + 1) * 1.499 % 1 - 0.5) < 0.49)
        shade = np.where(row == 0, 1.5, 0.95) * seam * (np.abs(deep[i] - 1) > 0.09)
        cloth[i] += shade * st["mode"] * alive * (0.85 + 0.25 * s.ear.thump)
        dye[i] = (ca + 2 * cb + row + st["tosses"]) % 3
    rgb += dyes[dye] * (cloth * alive)[:, None]

    # --- cross-stitches in the corner braces, drawn from the bottom up
    sewn = st["sewn"]
    hold = 1.6 if band > 0.3 else 5.0
    if band < 0.3 and down and alive > 0.2:                           # alone, one corner answers another
        sewn[(st["next"] * 3) % 8] = 0.0
        st["next"] += 1
    glow = np.where(sewn > 0, np.exp(-np.maximum(sewn, 0) / hold), 0)
    here = st["cross"][glow[st["corner"][st["cross"]]] > 0.05]
    q = st["corner"][here]
    drawn = (np.abs(p[here, 1]) - 0.75) / 0.25 < sewn[q] * 3
    rgb[here] = rgb[here] * 0.2 + c["thread"] * (glow[q] * drawn * 0.7 * alive)[:, None]

    # --- the needle: the voice sews. One syllable, one stitch.
    if h.note:
        st["goal"] += 0.17
    st["goal"] += 0.22 * beats * h.shine
    st["needle"] += (st["goal"] - st["needle"]) * (1 - np.exp(-f.dt / 0.05))
    st["pull"] += (h.shine - st["pull"]) * (1 - np.exp(-beats / 1.5))
    behind = (st["needle"] - st["path"]) % 8
    longest = (1.3 + 1.7 * (1 - band)) * (0.35 + 0.65 * st["pull"])
    stitch = (st["dash"])
    line = stitch * np.sqrt(np.clip((longest - behind) / longest, 0, 1))
    near = np.minimum(behind, 8 - behind)
    rgb *= np.clip((near - 0.10 * f.size) * 14, 0.0, 1)[:, None]      # a dark gap round the needle
    rgb *= (1 - 0.85 * (behind < longest) * st["pull"] * (1 - 0.5 * st["mode"]))[:, None]      # cloth dims under the thread
    head = np.clip((0.085 * f.size - near) * 40, 0, 1) * (st["path"] >= 0)
    show = alive * s.hero_light * (0.15 + 0.85 * st["pull"])
    rgb += c["thread"] * (np.maximum(line * 0.8, head * (0.8 + 0.6 * h.level)) * show)[:, None]
    f.light("toss", c["marigold"], 0.3 + 0.7 * st["mode"])
