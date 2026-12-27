"""Four pieces of a dissection puzzle trade places on the front frame.
Each syllable steals a square from the assembled wedge. When the break hits,
the coloured pieces fly down the depth beams and a porcelain square turns
in the empty space, visible where its edges cut the truss. On the return
there are two holes and the fragments reassemble in reverse order."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Lost & Not Found - Kove Remix", "artist": "Chase & Status, Louis Mattrs, Kove", "bpm": 174, "seconds": 253}
SWATCHES = {"brick": "#e63722", "moss": "#80ae20", "mustard": "#ffa907",
            "lilac": "#b06bff", "tile": "#fffdf2"}
PIECES = ("brick", "moss", "mustard", "lilac")
ORDERS = ((0, 1, 2, 3), (1, 0, 3, 2), (3, 0, 1, 2), (0, 3, 2, 1),
          (2, 3, 0, 1), (2, 1, 0, 3), (3, 2, 1, 0), (0, 2, 3, 1))


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    front = np.flatnonzero((cube.corners | cube.posts) & (z > 0))
    front = np.concatenate((front, cube.paths[1], cube.paths[3]))
    # A paper strip folded around the four sides. The corner blocks are
    # indivisible cells. Cutting on a bias makes one chord longer than another.
    u = np.where(cube.posts, np.where(x < 0, .5 + y / 2, 2.5 - y / 2),
                 np.where(y > 0, 1.5 + x / 2, 3.5 - x / 2))
    key = np.where(x < 0, (y > 0) * 1, 2 + (y < 0))
    u = np.where(cube.corners, key, u)[front].astype(np.float32)
    bias = ((z[front] - .88) * .78 + (np.maximum(abs(x[front]), abs(y[front])) - .89) * .51)
    sides = np.concatenate(cube.paths[8:])
    back = np.flatnonzero(cube.corners & (z < 0))
    return dict(score=Score(), voice=Hero("voice", 325, 765), front=front,
                x=x[front], y=y[front], u=u, bias=bias, corner_cell=cube.corners[front], lace=cube.diagonals[front],
                sides=sides, depth=.5 - z[sides] * .5, key=key[sides],
                back=back, slot=key[back], back_x=cube.diagonals[back],
                order=np.arange(4), prev=np.arange(4), shift=2., time=0., beat=0,
                cut=1., old=3., note=8., kick=8., clap=8., corner=0, angle=0., tilt=0.)


def gap(a, b):
    return (a - b + 2) % 4 - 2


def flat(rgb, idx, colour, strength):
    if idx.size:
        rgb[idx] += colour * strength


def render(f, rgb):
    t, c = f.state, f.colour
    h = t["voice"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        t.update(time=0., beat=0, shift=2., kick=8., clap=8., note=8.,
                 prev=np.arange(4), order=np.arange(4), angle=0., tilt=0., cut=1., old=3.)
    t["time"] += dt
    for name in ("shift", "kick", "clap", "note"):
        t[name] += dt
    if e.kick:
        t["kick"] = 0.
        t["corner"] ^= 2
    if e.snap:
        t["clap"] = 0.
    if h.note:
        t["old"], t["note"] = t["cut"], 0.
        t["cut"] = (int(7.99 * h.pitch) * .5 + (2 if t["cut"] < 2 else 0)) % 4
        t["tilt"] += np.pi / 4
    if s.drop:
        t.update(beat=0, angle=0., kick=0., clap=0., cut=1. if s.drops == 1 else 2., old=0.)
    if e.beat:
        t["beat"] += 1
    n = t["beat"]
    reverse = s.drops >= 2
    if s.drop or (e.beat and n % 4 == 1):
        choice = (n // 4 + n // 32 * 3) % 8
        t["prev"] = t["order"]
        t["order"] = np.array(ORDERS[-choice - 1 if reverse else choice])
        t["shift"] = 0.
    travel = min(1., t["shift"] / (1.75 - .95 * s.drive))
    slide = travel * travel * (3 - 2 * travel)
    shuffle = 4 * travel * (1 - travel)
    alive = min(1., f.energy * 3.3)
    first = min(1., max(0., (13 - s.since) / 5))
    drive = max(s.drive, first)
    free = s.drops > 0 and drive > .58
    t["angle"] += dt * (.18 + .35 * drive) * (-1 if n // 16 % 2 else 1)
    t["tilt"] *= np.exp(-2.7 * dt)
    clap = max(0., 1 - t["clap"] * 1.38)
    stomp = max(0., 1 - t["kick"] * 1.12)
    attack = max(0., 1 - t["note"] * 2)
    # Slots pack into a long triangular wedge, then spring apart. Each
    # end of a swap takes a different chord where the pieces cross.
    u, front = t["u"], t["front"]
    spread = .57 + .18 * drive + .21 * shuffle + .12 * first
    pivot = (1.5, 2., .5, 3., 2.5, 1., 3.5, 0.)[n // 8 % 8]
    if not free:
        pivot = 1.5 + .52 * np.sin(.4 * t["time"])
    centres = t["prev"] + gap(t["order"], t["prev"]) * slide
    cell = t["corner_cell"]
    coord = u + t["bias"] * (~cell) * (1 if n // 8 % 2 else -1)
    hole = abs(gap(u, t["cut"])) < .125 + .155 * h.level + .07 * attack
    if reverse:
        hole |= abs(gap(u, t["old"])) < .135
    reach = .16 + .145 * e.rumble + .035 * drive
    for j, colour in enumerate(PIECES):
        slot = centres[j]
        pos = pivot + (slot - 1.5) * spread
        pos += (-1 if j % 2 else 1) * (stomp * .28 + shuffle * .16)
        width = reach + (.072, .02, -.03, -.042)[j] - .068 * first
        dist = abs(coord - pos)
        dist = np.minimum(dist, abs(dist - 4))
        mask = (dist < width) & ~hole
        if shuffle > .3:
            mask &= cell | ((t["bias"] > -.03) if j % 2 else (t["bias"] < .055))
        flat(rgb, front[mask], c[colour], .67 + .23 * drive)
    # A kick shoots two opposing fragments into depth. The snare drives
    # the other diagonal back at the viewer, meeting at the bass line.
    which = (t["key"] + n // 8) % 4
    kick_pair = (which % 2) == (n // 16 % 2)
    flight = min(.95, .10 + t["kick"] * .94)
    return_at = max(.07, .91 - t["clap"] * 1.15)
    mid = np.where(kick_pair, flight, return_at)
    if first:
        mid = mid * (1 - first) + first * (.50 + .16 * np.sin(2 * s.since + which * 1.57))
    radius = np.where(kick_pair, .23 * stomp, .25 * clap) + .10 * drive + .11 * first
    piece = abs(t["depth"] - mid) < radius
    for j, color in enumerate(PIECES):
        use = (which == t["order"][j]) & piece
        flat(rgb, t["sides"][use], c[color], .31 + .51 * drive + .17 * first)
        if free:
            pinned = (t["slot"] == t["order"][j]) & (t["back_x"] | (first > .6))
            flat(rgb, t["back"][pinned], c[color], .35 + .27 * e.rumble)
    # The missing square is a real turning cut through the front frame.
    # Its dark bevel clears a little space before the porcelain comes in.
    angle = t["angle"] + t["tilt"] * .44
    co, si = np.cos(angle), np.sin(angle)
    x = t["x"] - .18 * np.sin(angle * 2)
    y = t["y"] - .17 * np.cos(angle * 3)
    square = np.maximum(abs(x * co + y * si), abs(y * co - x * si))
    rim = abs(square - (.95 + .13 * e.rumble))
    # Keep the corner outlines whole as the tile rolls through them.
    fine = .033 + .022 * h.level + .031 * first
    rim[cell] = 2.
    turn = (rim < fine) & ~t["lace"]
    if free:
        rgb[front[rim < fine + .044]] *= .13
    shade = min(1., .20 + max(0., s.togo) * .10)
    rgb *= alive * s.light * shade * (1 - .24 * h.shine)
    # A syllable leaves only a white keyline, then fills its own hole.
    power = alive * s.hero_light * min(1., .45 + .11 * max(0., s.togo))
    keyline = (abs(abs(gap(u, t["cut"])) - (.125 + .155 * h.level + .07 * attack)) < .043)
    keyline &= ~cell
    if free:
        keyline |= turn
    tile = hole & ~t["lace"] & (free or attack > .56) & (cell | (abs(gap(u, t["cut"])) < .17))
    flat(rgb, front[keyline | tile], c["tile"], (.55 + .35 * h.level + .22 * first + .16 * attack) * power)
