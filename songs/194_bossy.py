"""A boss's corner office in hot pink. Stiletto prints (long toe, gap, sharp heel) click round the
floor a step at a time, a clap is a pair of fingers snapping: one laced corner goes white and flicks
three short arms out. The voice is on a gold phone: one post is the handset, and every syllable runs
away as a white bead down its coiled cord.
Breakdowns stop walking: a gold rotary dial turns and springs back through the frame while office
windows come on across the skyline. The drop is one giant stiletto, a gold post for its spike and a
slanted hot pink sole, stamping on the kick and cracking the floor open. Then the corner office itself:
a pink room that jumps to another corner at each snap. From the second drop on she wears both shoes,
stamping in turn from opposite corners, and the room has a violet rival across the cube."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned, donut, box, inside
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Bossy", "artist": "Kelis/Too $hort", "bpm": 168, "seconds": 273}
SWATCHES = {"pink": "#ff0a78", "gold": "#ffa018", "white": "#fff0e4", "violet": "#7a20ff"}
KNOBS = {"voice": Knob(1.0, 0, 1.4), "heels": Knob(1.0, 0, 1.4)}
PADS = {"snap": Pad("fire", "white"), "stamp": Pad("fire", "pink")}
FLOOR = (0, 1, 5, 4)  # corners round the floor. The ceiling is the same + 2


def setup(cube):
    at, half = Place(cube), 1.3
    steps = []  # sixteen prints round the floor
    for i in range(4):
        idx, along = cube.route(FLOOR[i], FLOOR[(i + 1) % 4])
        for j in range(4):
            p = along * 4 - j
            print_ = ((p > .38) & (p < .92)) | ((p > .10) & (p < .20))
            steps.append((idx[print_], (p[print_] < .3)))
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
    return {"hero": Hero("voice", 280, 1000), "score": Score(), "at": at, "steps": steps, "cords": cords,
            "shoes": shoes, "posts": posts, "key": key, "pane": pane & (at.up > .3) & ~at.corner,
            "worn": np.zeros(16), "step": 0, "snap": 9.0, "corner": 7, "stamp": 9.0, "foot": 0,
            "beads": [], "phone": 0, "scene": -1, "dial": 0.0, "crack": 9.0, "clap": 9.0, "room": 3}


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
    storm, calm = s.storm, (1 - s.drive) * np.clip((s.calm - 3) / 4, 0, 1)
    y, cube = g.y * 1.3, f.cube
    pair = s.drops >= 2 or s.drops and s.scene >= 6  # a long run of choruses earns the second shoe
    for name in ("snap", "stamp", "crack", "clap"):
        st[name] += beats
    if s.scene != st["scene"] or s.drop:
        st["scene"] = s.scene
        st["phone"] = (st["phone"] + 1) % 4

    # fingers snapped: a corner, never the same one twice running
    if (ear.snap and st["clap"] > 1.5 and alive > .3) or f.pad["snap"].pressed:
        st["clap"] = st["snap"] = 0.0
        st["corner"] ^= (7, 6, 7, 3)[ear.beats % 4]
        st["room"] = st["corner"]
    # the shoe comes down
    if s.drop or f.pad["stamp"].pressed or ear.kick and st["stamp"] > 1.5 and storm > .5:
        st["stamp"] = 0.0
        if s.drop:
            st["crack"], st["foot"] = 0.0, (st["phone"] + 2) % 4
        elif pair:
            st["foot"] = (st["foot"] + 2) % 4
        elif ear.beats % 16 < 2:
            st["foot"] = (st["foot"] + 1) % 4

    chorus = storm > .6
    act = 0 if s.since < 32 else s.scene % 3  # stiletto, corner office, walk
    shoe, office = chorus and act == 0 or st["stamp"] < 1 and f.pad["stamp"].pressed, chorus and act == 1

    # --- heels round the table
    st["worn"] *= np.exp(-beats / 1.5)
    if ear.beat and s.drive > .15 and alive > .2:
        st["step"] = (st["step"] + 1) % 16
        st["worn"][st["step"]] = 1.0
        if chorus and act == 2:
            st["worn"][(st["step"] + 8) % 16] = 1.0  # someone keeps pace on the far side
    if not shoe and not office:
        for i in np.flatnonzero(st["worn"] > .04):
            idx, heel = st["steps"][i]
            v = st["worn"][i] * alive * k["heels"] * 1.2
            rgb[idx] += np.where(heel[:, None], c["gold"] * 1.3, c["pink"] * 1.15) * v

    # --- one giant stiletto, or a pair
    if shoe:
        fall = min(1.0, st["stamp"] / .28) if s.since < 1 else 1.0
        lift = .75 * np.clip((st["stamp"] - .7) / 1.1, 0, 1) ** 2  # up again, ready to stamp
        if s.since < 1:
            lift = 1.6 * (1 - fall)
        feet = (st["foot"], (st["foot"] + 2) % 4) if pair else (st["foot"],)
        for n, foot in enumerate(feet):
            up = lift if n == 0 else .75 - lift  # one down, one up
            bright = (.62 + .5 * np.exp(-st["stamp"] / .6)) if n == 0 else .50
            u = st["shoes"][foot]
            sole = -1.3 + up + 2.0 * np.clip(1 - u / .62, 0, 1) ** 1.25
            upper = .22 + .45 * np.clip(u - .35, 0, .4)
            band = (y > sole - .06) & (y < sole + upper)
            rgb += (c["pink"] if n == 0 else c["violet"]) * (band * bright)[:, None]
            spike = st["posts"][foot] & (y > -1.4 + up) & (y < sole)
            rgb += c["gold"] * (spike * bright * 1.25)[:, None]
        # where it lands, the floor cracks away from the spike
        age = st["stamp"]
        if age < 1.0:
            u = st["shoes"][st["foot"]]
            rgb += c["white"] * ((y < -1.12) * (np.abs(u - age * 1.1) < .05) * (1 - age) * 1.3)[:, None]
        if st["crack"] < 2.5:  # the drop: it splits the walls too, as jagged gold slivers
            u, reach = st["shoes"][st["foot"]], st["crack"] / 1.8
            jag = np.abs(((u * 5 + .22 * np.sign(np.sin(y * 9)) + st["crack"] * .3) % 1) - .5) < .13
            rgb += c["gold"] * (jag * (np.abs(u - reach) < .22) * (y > -1) * 1.1 * (1 - st["crack"] / 2.5))[:, None]

    # --- the corner office: a hard-sided room, gold where its walls cut the frame
    if office:
        grow = 1 - np.exp(-st["snap"] / .12)
        rooms = ((st["room"], c["pink"]), (st["room"] ^ 7, c["violet"])) if pair else ((st["room"], c["pink"]),)
        for n, (corner, tone) in enumerate(rooms):
            size = (1.2 if n == 0 else .85) * (.35 + .65 * grow) * (1 + .12 * ear.thump)
            p = turned(cube.xyz, at=cube.corner_xyz[corner])
            d = box(p, size, size, size)
            rgb += tone * (inside(d) * (.55 + .4 * ear.thump) * (1 if n == 0 else 1.5))[:, None]
            rgb += c["gold"] * ((np.abs(d - .05) < .05) * 1.15)[:, None]

    # --- breakdown: the rotary dial and the skyline
    if calm > .02:
        turn = (s.calm / 8) % 1.0
        wind = turn / .7 if turn < .7 else (1 - turn) / .3  # pulled round, then let go
        yaw = 2.4 * wind + s.calm * .02
        p = turned(cube.xyz, yaw=yaw, pitch=.95)
        ring = inside(donut(p, 1.62, .23))
        ang = np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) * 10 % 1.0
        rgb += c["gold"] * (ring * (ang < .62) * .75 * calm * alive)[:, None]
        on = st["pane"] & ((st["key"] + .012 * np.floor(s.calm / 2)) % 1.0 < min(.22, .05 + .008 * s.calm))
        rgb += np.where((st["key"] * 7 % 1 < .3)[:, None], c["pink"], c["violet"]) * (on * .55 * calm * alive)[:, None]

    # --- everything makes way for the voice
    rgb *= (1 - .35 * h.shine) * s.light

    if st["snap"] < 1.2:
        arm = g.gaps[:, st["corner"]]
        reach = .10 + .34 * min(1.0, st["snap"] / .2)
        flick = (arm < .13) * np.exp(-st["snap"] / .3) + ((arm < reach) & (arm > reach - .12)) * np.exp(-st["snap"] / .45)
        rgb += c["white"] * (flick * 1.05 * s.light)[:, None]

    # --- the gold phone
    talk = s.hero_light * alive * k["voice"]
    if h.note and len(st["beads"]) < 9:
        st["beads"].append([0.0, st["phone"], .5 + .5 * h.level])
    post = st["posts"][st["phone"]]
    ends = np.abs(y) > .92
    ringing = .25 + .75 * h.shine
    rgb += c["gold"] * (post * ends * ringing * talk * .9)[:, None]
    rgb += c["white"] * (post * (np.abs(y) < .92 * h.level * h.shine) * talk * .9)[:, None]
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
