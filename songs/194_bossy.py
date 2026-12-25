"""A boss's corner office in hot pink. Stiletto prints (long toe, gap, sharp heel) click round the
floor a step at a time, a clap is a pair of fingers snapping: one laced corner goes white and flicks
three short arms out. The voice is on a gold phone: one post is the handset, and every syllable runs
away as a white bead down its coiled cord.
It opens as just that phone ringing in the dark. Breakdowns stop walking: a gold rotary dial turns and
springs back while office windows come on across the skyline. Verses walk the floor on a pink
carpet that rolls out ahead of her (a violet one keeps pace across the cube), then climb a wall,
then pace round an empty office drawn in gold outline.
Every drop goes black with one gold heel tip raised at the ceiling, then she slams something new: one
giant stiletto that floods the floor pink and cracks it; both shoes, pink against violet; two
rotary dials flung through each other, white where they cross; the heels through the roof; and last, four
corner offices that trade places with the four empty ones."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned, donut, inside
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bossy", "artist": "Kelis/Too $hort", "bpm": 168, "seconds": 273}
SWATCHES = {"pink": "#ff0a78", "gold": "#ffa018", "white": "#fff0e4", "violet": "#7a20ff"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "heels": Knob(1.0, 0, 1.4)}
PADS = {"snap": Pad("fire", "white"), "stamp": Pad("fire", "pink")}
FLOOR = (0, 1, 5, 4)  # corners round the floor. The ceiling is the same + 2
WALL = (0, 1, 3, 2)   # up one side and down the other
# What each drop brings, eight bars at a time
ACTS = (("shoe", "office", "dials", "pair"), ("pair", "rooms", "dials"), ("dials", "rooms", "pair"),
        ("roof", "dials", "rooms"), ("four", "roof", "dials"))


def setup(cube):
    at, half = Place(cube), 1.3
    steps = []  # sixteen prints round the floor
    for i in range(8):  # and sixteen more up, over and down one wall
        way = FLOOR if i < 4 else WALL
        idx, along = cube.route(way[i % 4], way[(i + 1) % 4])
        for j in range(4):
            p = along * 4 - j
            print_ = ((p > .38) & (p < .92)) | ((p > .10) & (p < .20))
            steps.append((idx[print_], (p[print_] < .3)))
    carpets = []  # how many steps along each way every light is: the floor, one wall, the wall across from it
    for way in (FLOOR, WALL, [w + 4 for w in WALL]):
        q = np.full(cube.n, np.nan, np.float32)
        for i in range(4):
            idx, along = cube.route(way[i], way[(i + 1) % 4])
            q[idx] = 4 * i + 4 * along
        carpets.append(q)
    cords = []  # from each handset: along the floor, up the next post, along the ceiling
    for i in range(4):
        a, b, c = FLOOR[i], FLOOR[(i + 1) % 4], FLOOR[(i + 2) % 4]
        cords.append([cube.route(a, b), cube.route(b, b + 2), cube.route(b + 2, c + 2)])
    shoes, posts = [], []
    x, y, z = cube.xyz.T
    for c in FLOOR:
        there = cube.corner_xyz[c]
        u = ((there[0] - x) * np.sign(there[0]) + (there[2] - z) * np.sign(there[2])) / (4 * half)
        shoes.append(u.astype(np.float32))  # 0 at the heel, 1 at the toe
        posts.append((np.abs(x - there[0]) < .2) & (np.abs(z - there[2]) < .2))
    cell = np.floor((cube.xyz + 1.4) / .17).astype(int)
    key = np.sin(cell @ np.array([12.9898, 78.233, 37.719])) * 43758.5453 % 1.0
    gap = ((cube.xyz + 1.4) / .17 % 1.0)
    axis = np.abs(cube.xyz).argmin(axis=1)
    pane = gap[np.arange(cube.n), axis] < .65
    far = np.abs(cube.xyz[:, None] - cube.corner_xyz[None]).max(axis=2).astype(np.float32)
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "at": at, "steps": steps, "cords": cords,
            "carpets": carpets, "roll": 0.0, "laid": 0.0,
            "shoes": shoes, "posts": posts, "key": key, "pane": pane & (at.up > .3) & ~at.corner,
            "far": far, "rest": 0.0, "turn": 0.0, "goal": 0.0, "worn": np.zeros(32), "step": 0, "snap": 9.0, "corner": 7, "stamp": 9.0, "foot": 0,
            "beads": [], "phone": 0, "scene": -1, "crack": 9.0, "clap": 9.0, "snaps": 0, "padded": False, "wild": False, "room": 3}


def shoe(rgb, st, c, y, foot, up, tone, bright):
    """A slanted sole, thin at the toe, on a gold post for a spike."""
    u = st["shoes"][foot]
    sole = -1.3 + up + 2.0 * np.clip(1 - u / .62, 0, 1) ** 1.25
    upper = .22 + .45 * np.clip(u - .35, 0, .4)
    rgb += tone * (((y > sole - .06) & (y < sole + upper)) * bright)[:, None]
    rgb += c["gold"] * ((st["posts"][foot] & (y > -1.4 + up) & (y < sole)) * bright * 1.25)[:, None]


def dials(rgb, st, c, xyz, thick, bright):
    """Two rotary dials through each other, white where they cross."""
    rings = []
    for way in (1, -1):
        p = turned(xyz, yaw=way * st["turn"], pitch=.95 * way)
        hole = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 10 + way * st["turn"] * 2) % 1 > .72
        rings.append((donut(p, 1.72, thick) < 0) & ~hole)
    a, b = rings
    rgb[a] = c["gold"] * bright
    rgb[b] = c["pink"] * bright
    rgb[a & b] = c["white"]


def rooms(rgb, st, c, corners, size, tones, bright):
    """Hard-sided corner offices with gold walls."""
    for corner, tone in zip(corners, tones):
        d = st["far"][:, corner] - size
        rgb[d < 0] = tone * bright
        rgb[np.abs(d - .05) < .06] = c["gold"] * 1.15


def slam(rgb, st, c, y, act, age, bright):
    """The first four beats of a drop under a heel: the floor floods from the spike, then breaks up."""
    foot = st["foot"]
    u, front = st["shoes"][foot], min(1.0, .35 + age / .4)
    broken = (u * 6 + .2 * np.sign(np.sin(y * 9))) % 1 < min(.75, .22 * max(0.0, age - .4))
    floor = (y < -.92) & ~broken
    if act == "shoe":
        rgb[floor & (u < front)] = c["pink"] * bright
    else:  # two of them, with a black seam where they meet
        rgb[floor & (u < .47 * front)] = c["pink"] * bright
        rgb[floor & (u > 1 - .47 * front)] = c["violet"] * bright * 1.2
    for i, post in enumerate(st["posts"]):
        if i == foot or act != "shoe" and i == (foot + 2) % 4:
            rgb[post & (y < 1.4 - .35 * max(0.0, age - 1))] = c["gold"] * bright
        else:  # the crack runs up the other posts
            top = -1.0 + 1.1 * age
            rgb[post & (y < top) & (y > top - .8) & ((y * 5 + i * .3) % 1 < .6)] = c["gold"] * bright


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["beads"].clear()
        st["worn"][:] = 0
        st["snap"] = st["stamp"] = st["crack"] = 9.0
    alive = min(1.0, 3 * f.energy)
    storm = s.storm
    y, cube = g.y * 1.3, f.cube
    for name in ("snap", "stamp", "crack", "clap"):
        st[name] += beats
    if s.scene != st["scene"] or s.drop:
        st["scene"] = s.scene
        st["phone"] = (st["phone"] + 1) % 4
    # The deck knows a breakdown at once, the ear later: this half-time beat leaves long holes
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    st["rest"] = st["rest"] + beats if (kind == "down" or s.calm > 10) and s.since > 8 else 0.0
    calm = min(1.0, st["rest"] / 2)
    dark = s.light < .5 and s.togo < 1.5  # the breath before a drop
    build = 1 - .4 * np.clip(1 - s.togo / 24, 0, 1)

    if kind:
        st["wild"] = kind == "chorus" and (s.drops > 0 or storm > .6) or s.since < 20
    else:
        st["wild"] = storm > (.3 if st["wild"] else .6)
    chorus = st["wild"] and not calm
    acts = ACTS[max(0, s.drops - 1) % 5]
    act = acts[s.scene % len(acts)] if chorus else ""
    if f.pad["stamp"].pressed:
        st["padded"] = True
    elif st["stamp"] >= 1 or s.drop:
        st["padded"] = False
    if st["padded"] and act not in ("pair", "roof"):  # the pad's shoe stays for a whole beat
        act = "shoe"

    # fingers snapped: a corner, never the same one twice running
    if (ear.snap and st["clap"] > 1.5 and alive > .3) or f.pad["snap"].pressed:
        st["clap"] = st["snap"] = 0.0
        st["snaps"] += 1
        st["corner"] ^= (7, 6, 7, 3)[st["snaps"] % 4]  # all eight before one comes back
        st["room"] = st["corner"]
        st["goal"] += .75  # and the dials click on
    # the shoe comes down
    if s.drop or f.pad["stamp"].pressed or ear.kick and st["stamp"] > 1.5 and storm > .5:
        st["stamp"] = 0.0
        if s.drop:
            st["crack"], st["foot"] = 0.0, (st["phone"] + 2) % 4
            st["goal"] += 2.4
        elif act in ("pair", "roof"):
            st["foot"] = (st["foot"] + 2) % 4
        elif ear.beats % 16 < 2:
            st["foot"] = (st["foot"] + 1) % 4

    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / .4))
    st["turn"] += .03 * beats
    st["goal"] += .03 * beats

    # --- heels round the table
    st["worn"] *= np.exp(-beats / 1.5)
    verse = s.scene % 3 if s.drops else 0
    if ear.beat and s.drive > .15 and alive > .2 and not calm:
        st["step"] = (st["step"] + 1) % 16
        st["worn"][st["step"] + 16 * (verse == 1)] = 1.0
        if s.drops and verse == 0 or not s.drops and s.opened > 32:
            st["worn"][(st["step"] + 8) % 16] = 1.0  # someone keeps pace on the far side
    # a carpet one edge long rolls ahead of her, solid, and a violet one keeps pace on the far side
    st["roll"] += ((st["step"] + 1 - st["roll"] + 8) % 16 - 8) * (1 - np.exp(-beats / .15))
    laid = not calm and (s.drops > 0 or s.opened > 16)
    st["laid"] += (laid - st["laid"]) * (1 - np.exp(-beats / .5))
    if not act:
        if st["laid"] > .02:
            shine = (.75 + .25 * ear.thump) * st["laid"] * alive * k["heels"] * build
            wall = verse == 1
            with np.errstate(invalid="ignore"):
                mine = (st["roll"] - st["carpets"][wall]) % 16 < 4
                far = (st["roll"] + 8 - st["carpets"][2 if wall else 0]) % 16 < 4
            rgb[mine] = c["pink"] * .8 * shine
            rgb[far] = c["violet"] * .95 * shine
        for i in np.flatnonzero(st["worn"] > .04):
            idx, heel = st["steps"][i]
            v = st["worn"][i] * alive * k["heels"] * 1.1 * build
            rgb[idx] += np.where(heel[:, None], c["gold"] * 1.3, c["pink"] * 1.15) * v
        if verse == 2 and not calm:  # an empty office, only its outline
            d = np.abs(st["far"][:, st["room"]] - 1.15 * (1 - .7 * np.exp(-st["snap"] / .15)))
            rgb += c["gold"] * ((d < .07) * .9 * build * alive)[:, None]
            rgb += c["violet"] * ((st["far"][:, st["room"]] < .32) * 1.0 * build * alive)[:, None]

    # --- the chorus: what she slammed keeps stamping, clicking or changing rooms
    age, pound = st["crack"], .75 + .35 * ear.thump
    if act in ("shoe", "pair", "roof"):
        yy = -y if act == "roof" else y
        if age < 4:
            slam(rgb, st, c, yy, act, age, 1.15)
        else:
            lift = .75 * np.clip((st["stamp"] - .7) / 1.1, 0, 1) ** 2  # up again, ready to stamp
            hit = np.exp(-st["stamp"] / .6)
            shoe(rgb, st, c, yy, st["foot"], lift, c["pink"], .7 + .45 * hit)
            if act != "shoe":  # one down, one up
                shoe(rgb, st, c, yy, (st["foot"] + 2) % 4, .75 - lift, c["violet"], .75)
            if st["stamp"] < 1.0:  # the floor cracks away from the spike
                u = st["shoes"][st["foot"]]
                rgb[(yy < -1.0) & (np.abs(u - st["stamp"] * 1.1) < .06)] = c["white"] * (1 - st["stamp"])
    elif act == "dials":
        # they stand on a solid violet floor, two sides of it, on one whole pink post
        rgb[(y < -.92) & (st["shoes"][st["foot"]] < .49)] = c["violet"] * 1.15 * max(pound, .9)
        rgb[st["posts"][st["foot"]]] = c["pink"] * max(pound, .9)
        dials(rgb, st, c, cube.xyz, .30 + .22 * np.exp(-age / 2) + .05 * ear.thump, max(pound, 1.15 * (age < 3)))
    elif act in ("office", "rooms"):
        size = 1.2 * (.35 + .65 * (1 - np.exp(-st["snap"] / .12))) * (1 + .12 * ear.thump)
        both = (st["room"], st["room"] ^ 7)[:1 if act == "office" else 2]
        rooms(rgb, st, c, both, size, (c["pink"], c["violet"] * 1.3), pound)
        if act == "office":  # across the cube, the empty one she'll take next
            rgb[np.abs(st["far"][:, st["room"] ^ 7] - 1.0) < .08] = c["gold"] * pound
    elif act == "four":  # they trade places every two beats
        swap, t = divmod(s.since, 2)
        four = np.array([0, 3, 5, 6]) ^ (st["foot"] % 2) ^ (int(swap) % 2)
        size = .92 * (1 - .75 * np.exp(-t / .12) * (swap > 0)) if s.since < 900 else .9
        rooms(rgb, st, c, four, size, (c["pink"], c["pink"], c["violet"] * 1.3, c["pink"]), max(pound, 1.15 * (age < 3)))

    # --- breakdown: the rotary dial and the skyline. The intro has only a few windows
    if calm or not s.drops and s.calm > 3:
        rest = max(st["rest"], s.calm)
        glow = (calm if s.drops else .8) * alive
        if s.drops:
            turn = (rest / 8) % 1.0
            wind = turn / .7 if turn < .7 else (1 - turn) / .3  # pulled round, then let go
            p = turned(cube.xyz, yaw=2.4 * wind + rest * .02, pitch=.95)
            ang = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 10 % 1.0
            rgb += c["gold"] * ((donut(p, 1.62, .23) < 0) * (ang < .62) * .7 * glow)[:, None]
        on = st["pane"] & ((st["key"] + .012 * np.floor(rest / 2)) % 1.0 < min(.22, .05 + .008 * rest) * (1 if s.drops else .5))
        rgb += np.where((st["key"] * 7 % 1 < .3)[:, None], c["pink"], c["violet"]) * (on * .7 * glow)[:, None]

    # --- everything makes way for the voice
    rgb *= (1 - .3 * h.shine * min(1.0, age / 4)) * s.light * (not dark)

    if dark:  # one heel tip, raised in the dark
        rgb += c["gold"] * ((st["posts"][(st["phone"] + 3) % 4] & (y > .95)) * .6)[:, None]

    if st["snap"] < 1.2 and not dark:
        arm = g.gaps[:, st["corner"]]
        reach = .10 + .34 * min(1.0, st["snap"] / .2)
        flick = (arm < .13) * np.exp(-st["snap"] / .3) + ((arm < reach) & (arm > reach - .12)) * np.exp(-st["snap"] / .45)
        rgb += c["white"] * (flick * 1.05 * s.light)[:, None]

    # --- the gold phone
    talk = s.hero_light * alive * k["voice"] * (not dark) * (.8 + .2 * build)
    if h.note and len(st["beads"]) < 9:
        st["beads"].append([0.0, st["phone"], .5 + .5 * h.level])
    post = st["posts"][st["phone"]]
    ends = np.abs(y) > .92
    ringing = .25 + .75 * h.shine
    rgb += c["gold"] * (post * ends * ringing * talk * .9)[:, None]
    rgb += c["white"] * (post * (np.abs(y - 1.1 * (h.pitch - .5)) < .1 + .4 * h.level) * h.shine * talk * 1.0)[:, None]
    for idx, along in st["cords"][st["phone"]][:2 if not chorus else 1]:
        rgb[idx] += c["gold"] * ((along * 14 % 1 < .3) * .28 * h.shine * talk)[:, None]
    for bead in st["beads"]:
        bead[0] += beats * 1.1
        leg = int(bead[0])
        if leg < 3:
            idx, along = st["cords"][bead[1]][leg]
            on = np.abs(along - bead[0] % 1) < .055 * f.size
            rgb[idx] += (c["white"] * 1.3 * on[:, None]) * bead[2] * talk
    st["beads"] = [b for b in st["beads"] if b[0] < 3]
