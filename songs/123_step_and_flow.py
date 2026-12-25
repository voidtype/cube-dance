"""A dancer's footwork chart, danced faster than you can learn it.

STEP: every kick, snare and note sets down the next footprint, a long sole and a small heel with a
gap between, red for the left foot and jade for the right, walking the edges of the cube. Pale
outlines show where the next steps go. FLOW: a ribbon of light glides along the same path, always
catching the feet up, and it swells with the melody.
The intro is one dancer on a black floor, one step a kick, then the dashed chart, then a partner.
In a breakdown the shoes come off and the chart goes out: two long slides pass each other over a thin
blue floor between two pale legs that stretch and sink on opposite posts, and the notes leave soft prints that melt away.
Every drop is giant shoes dancing the two-step (kick, snare, kick-snare), slanted soles that land solid
with a pale rim, turn on the heel and go hollow while the rest is black. Drop one stamps LEFT, then
RIGHT, in red and jade. Drop two is the night class: violet on the FLOOR, lemon on the CEILING. On drop
three both classes jump: red and jade land together on opposite corners, then violet and lemon on the others,
and between stamps a whole post stays lit under each standing foot.
Between stamps the dance is solid: two sheets that pivot against each other, or a couple of round bodies
that circle, part and meet, or one thick two-tone sole that tumbles, a notch per footfall, and changes
colour where bodies cross. The lead is always the spark: each note flicks a pale dot off the toe that
runs along the frame, faster for higher notes. Figures change every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, slab, tube, turned
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Step & Flow", "artist": "S.P.Y", "bpm": 173.01, "seconds": 382}
SWATCHES = {"left": "#ff2a12", "right": "#00d08a", "chalk": "#ffe6bd", "violet": "#8a1cff",
            "lemon": "#ffd000", "floor": "#101c78"}
KNOBS = {"flow": Knob(1.0, 0, 1.5), "chart": Knob(1.0, 0, 2)}
PADS = {"stamp": Pad("fire", "left"), "new figure": Pad("fire", "right")}

# Corners walked, each a neighbour of the last. A dancer's place in the formation flips some bits.
FIGURES = ((0, 4, 5, 1), (0, 4, 6, 7, 3, 1), (0, 4, 6, 2), (0, 4, 5, 1, 3, 7, 6, 2))
TROUPE = (0, 7, 5, 2)


def setup(cube):
    at = Place(cube)
    legs, prints, far = {}, {}, {}
    for a in range(8):
        for b in (a ^ 1, a ^ 2, a ^ 4):
            idx, along = cube.route(a, b)
            legs[a, b] = idx, along.astype(np.float32)
            for half in (0, 1):
                u = along - 0.5 * half
                heel = np.clip((0.045 - np.abs(u - 0.09)) * 60, 0, 1)
                sole = np.clip((0.125 - np.abs(u - 0.315)) * 60, 0, 1)
                w = np.maximum(heel, sole)
                rim = np.maximum(heel * (np.abs(u - 0.09) > 0.02), sole * (np.abs(u - 0.315) > 0.085))
                on = w > 0
                prints[a, b, half] = idx[on], w[on].astype(np.float32), rim[on].astype(np.float32)
                spot = cube.corner_xyz[a] + (cube.corner_xyz[b] - cube.corner_xyz[a]) * (0.27 + 0.5 * half)
                far[a, b, half] = (np.linalg.norm(cube.xyz - spot, axis=1) / 2.6).astype(np.float32)
    charts = {}
    for i, fig in enumerate(FIGURES):
        for many in (1, 2, 4):
            path = np.full(cube.n, -1.0, np.float32)
            for mask in TROUPE[:many][::-1]:
                for k, a in enumerate(fig):
                    idx, along = legs[a ^ mask, fig[(k + 1) % len(fig)] ^ mask]
                    path[idx] = k + along
            charts[i, many] = path, path >= 0
    column = np.minimum(np.abs(cube.xyz[:, 0]), np.abs(cube.xyz[:, 2])) > 0.85
    columns = [np.flatnonzero(column & (at.quarter == q)) for q in range(4)]
    return {"columns": columns, "taught": 9.0, "hero": Hero("lead", 290, 800), "score": Score(), "at": at, "legs": legs, "prints": prints,
            "far": far, "charts": charts, "xyz": cube.xyz.astype(np.float32), "turn": 0.0, "face": 0.0, "steps": [], "n": 0, "pos": 0.0, "wait": 0.0,
            "giants": [], "due": [], "scene": 0, "extra": 0, "sparks": [], "slide": 0.0, "dash": 0.0, "swell": 0.0}


def render(f, rgb):
    st, h, g, c, k = f.state, f.state["hero"], f.state["at"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["steps"].clear(), st["giants"].clear(), st["due"].clear(), st["sparks"].clear()
        st["pos"] = st["n"] / 2
    storm, drive, calm = s.storm, s.drive, 1 - min(1.0, s.drive * 1.6)
    style = (max(s.drops, 1) - 1) % 3  # how the giants stamp: the sides, floor and ceiling, or both feet
    ball = style == 2  # both classes share the floor and take turns to lead
    night = style == 1 or ball and s.scene % 2 == 1
    classes = (c["left"], c["right"]), (c["violet"], c["lemon"])
    left, right = classes[int(night)]
    if f.pad["new figure"].pressed:
        st["extra"] += 1
        st["taught"] = 0.0

    # --- which figure, and how many dance it
    act = s.opened // 32
    turn = s.scene if s.drops else 0 if act < 3 else 1
    which = (int(turn) + st["extra"] + (2 if night else 0)) % 4
    fig = FIGURES[which]
    many = 4 if storm > 0.6 and s.drops > 1 and which in (1, 3) else 1 if calm > 0.6 else 2 if s.drops or act >= 2 else 1
    size = len(fig)

    def leg(e, d):
        mask = TROUPE[d]
        if night and d % 2:  # the follower dances it backwards
            e = -e
            return fig[e % size] ^ mask, fig[(e - 1) % size] ^ mask
        return fig[e % size] ^ mask, fig[(e + 1) % size] ^ mask

    # --- steps: what's heard puts the next foot down
    st["wait"] -= beats
    hit = ear.beat or ear.kick or ear.snap
    if s.drops == 0 and act < 1:
        hit = ear.beat
    if way and (hit and drive > 0.3 or h.note) and st["wait"] <= 0 and alive > 0.3:
        st["wait"] = 0.4
        st["n"] += way
        st["face"] += way * np.pi / 8  # the pivoting sheets turn with the feet
        n = st["n"]
        spots = [(*leg(n // 2, d), n % 2) for d in range(many)]
        st["steps"] = st["steps"][-6:] + [[0.0, n % 2, spots, 1.0 if hit else 0.75, calm > 0.5,
                                         np.minimum.reduce([st["far"][p] for p in spots])]]
    if way and h.note and alive > 0.3 and (s.drops or act >= 1):  # the lead flicks a spark off the toe
        e, start = st["n"] // 2, 0.3 + 0.5 * (st["n"] % 2)
        trips = [[leg(e + j, d) for j in range(4)] for d in range(min(many, 2) if storm > 0.6 else 1)]
        st["sparks"] = st["sparks"][-4:] + [[start, 0.8 + 0.8 * float(np.clip(h.pitch, 0, 1)), 0.0, trips]]

    # --- the ribbon glides after the feet and never quite stops
    goal = st["n"] / 2 + 0.35
    if calm > 0.5:
        st["pos"] += way * beats * 0.18
        st["n"] = int(st["pos"] * 2)
    else:
        st["pos"] += (goal - st["pos"]) * (1 - np.exp(-beats / 0.7))
    st["slide"] += way * beats * 0.125
    st["dash"] += way * beats * 0.5
    st["swell"] += (h.level - st["swell"]) * (1 - np.exp(-beats / 0.5))

    # --- the floor and the dashed chart
    path, drawn = st["charts"][which, many]
    lit = (0.0 if s.drops == 0 and act < 1 else 1.0) * k["chart"] * alive
    dashes = drawn * ((path * 9 - st["dash"]) % 1.0 < 0.22)
    rgb += c["chalk"] * (dashes * lit * (0.12 - 0.115 * storm) * (1 - calm))[:, None]
    if calm > 0.02:  # a thin blue floor, in slabs that drift under the slides
        planks = (g.up < 0.1) & ((g.around * 4 + st["slide"]) % 1.0 < 0.6)
        rgb += c["floor"] * (planks * calm * alive * (0.55 + 0.45 * ear.rumble))[:, None]

    # --- the dance made solid: a notch per footfall, and another colour where two bodies cross
    st["turn"] += (st["face"] - st["turn"]) * (1 - np.exp(-beats / 0.12))
    if storm > 0.4:
        a, move = st["turn"], (s.scene + max(s.drops, 1) - 1 + st["extra"]) % 3
        x, y, z = st["xyz"].T
        power = min(1.0, (storm - 0.4) / 0.4) * alive * (0.68 + 0.32 * ear.thump) * (1 - 0.2 * h.shine)
        wide = 0.11 if ball else 0.2  # slimmer beside the standing posts
        if move == 0:  # two leaning sheets pivot opposite ways
            lean = 0.75 if night else 0.4
            one = np.abs(x * np.cos(a) + z * np.sin(a) + lean * y) - wide
            two = np.abs(x * np.cos(a + 0.8) - z * np.sin(a + 0.8) - lean * y) - wide
        elif move == 1:  # a couple circles, parts and meets
            apart = np.pi * (0.62 + 0.38 * np.cos(a * 0.5))
            spots = [(1.25 * np.cos(v), 0.0, 1.25 * np.sin(v)) for v in (a * 0.5, a * 0.5 + apart)]
            one = tube(turned(st["xyz"], roll=0.18, at=spots[0]), 0.54 + wide)
            two = tube(turned(st["xyz"], roll=-0.18, at=spots[1]), 0.54 + wide)
        else:  # one thick sole tumbles, a colour on each face
            q = turned(st["xyz"], yaw=0.5 + a * 0.25, roll=a)
            one = slab(q - np.array([0, 0.27, 0], np.float32), 0.04 + wide)
            two = slab(q + np.array([0, 0.27, 0], np.float32), 0.04 + wide)
        first, second = inside(one), inside(two)
        both = first * second
        rgb += left * ((first - both) * power)[:, None] + right * ((second - both) * power)[:, None]
        rgb += c["chalk"] * (both * power)[:, None]
        if ball and storm > 0.6 and s.since > 6:  # the last dance never leaves the ground: a whole post for each standing foot
            for foot, tone in enumerate((left, right)):
                idx = st["columns"][(st["n"] // 8 + 2 * foot) % 4]
                rgb[idx] = tone * (1.25 * power)

    # --- breakdown: shoes off, two long slides that pass each other
    if calm > 0.02:
        for foot, tone in ((0, left), (1, right)):
            spin = st["slide"] * 0.5 * (1 if foot else -1)
            behind = (g.around - spin) * (1 if not foot else -1) % 1.0
            height = 0.5 + 0.42 * np.sin(6.283 * (g.around + 0.5 * foot) + 0.9 * st["slide"])
            track = inside(np.abs(g.up - height) - 0.11)
            rgb += tone * (track * np.maximum(0, 1 - behind / 0.32) ** 1.2 * calm * alive * (0.65 + 0.5 * h.shine))[:, None]

        for half in (0, 2):  # two pale legs stand across from each other: one stretches up, one sinks
            idx = st["columns"][(int(st["slide"] // 1) + half) % 4]
            lift = st["slide"] % 1.0 if half else 1 - st["slide"] % 1.0
            on = np.abs(g.up[idx] - 0.25 - 0.5 * lift) < 0.2
            rgb[idx[on]] = np.maximum(rgb[idx[on]], c["chalk"] * (0.8 * calm * alive))

    # --- the drop: two giant soles stamp, left and then right
    fresh = s.drop or f.pad["stamp"].pressed
    if fresh:
        st["due"] = [(0.0, 0, 1.0), (1.0, 1, 1.0), (2.5, 0, 0.8), (3.0, 1, 0.9), (4.0, 0, 0.9), (5.0, 1, 0.9)]
    elif s.scene != st["scene"] and storm > 0.7:
        st["due"] = [(0.0, 0, 0.8), (1.0, 1, 0.8)]
    st["scene"] = s.scene
    for one in [d for d in st["due"] if d[0] <= 0]:
        st["giants"].append([0.0, one[1], one[2], style])
    st["due"] = [(d[0] - beats, d[1], d[2]) for d in st["due"] if d[0] > 0]
    big = 0.0
    rgb *= s.light
    if st["giants"]:
        rgb *= 1 - 0.93 * max(p * np.exp(-a / 1.2) for a, _, p, _ in st["giants"])
    for giant in st["giants"]:
        age, foot, power, how = giant
        sign = 1 if foot else -1
        twist = 0.6 * (1 - np.exp(-max(0.0, age - 0.4) / 0.4)) * sign  # lands square, then turns on the heel
        solid = np.exp(-max(0.0, age - 0.7) / 0.15)
        press = min(1.0, max(0.0, 1.9 - age) / 1.4) * power
        rim = np.exp(-age / 0.5)
        big = max(big, press)
        if how == 0:
            soles = [((sign * 1.2, 0.0, 0.0), 0.0, 0.24 * sign, 1, (right if foot else left))]
        elif how == 1:
            soles = [((0.0, sign * 1.15, 0.0), 0.0, 0.2, 0, (right if foot else left))]
        else:
            r = 0.785 * (3 if foot else 1)
            soles = [((v * 1.65 * np.cos(r), 0.0, v * 1.65 * np.sin(r)), -r, 0.2 * v, 1, classes[foot][int(v > 0)])
                     for v in (-1, 1)]
        for spot, yaw, roll, long, tone in soles:
            q = turned(st["xyz"], yaw=yaw + twist, roll=roll, at=spot)
            bulk = (0.6, 1.7, 1.9) if long else (1.9, 0.6, 1.9)
            sole = np.maximum(box(q, *bulk), 0.15 - np.abs(q[:, long] + 0.4))  # the arch cut out
            edge = skin(sole, 0.07)
            rgb += tone * (np.maximum(inside(sole) * solid, edge) * press * 1.35)[:, None]
            rgb += c["chalk"] * (edge * rim * press)[:, None]
        giant[0] += beats
    st["giants"] = [x for x in st["giants"] if x[0] < 1.9]

    # --- a new figure is shown once around, in solid legs of red and jade, the moment it's asked for
    if st["taught"] < 5:
        path, drawn = st["charts"][which, 1]
        head = 1 + st["taught"] * size / 4
        on = drawn & (path <= head) & (path > head - 2)
        lead = on & (path > head - 0.12)
        odd = path.astype(int) % 2 == 1
        for part, tone in ((on & ~odd, left), (on & odd, right), (lead, c["chalk"])):
            rgb[part] = tone * (1.2 * s.hero_light)
        st["taught"] += beats

    # --- the flow
    show = k["flow"] * alive * (0.15 + 0.85 * st["swell"]) * s.hero_light * (0.0 if s.drops == 0 and act < 1 else 1.0)
    show *= (1 - 0.6 * big) * (1 - 0.5 * storm)
    if show > 0.02:
        here, tail = st["pos"], 0.22 + 0.5 * st["swell"]
        for d in range(many):
            for e in range(int(here) - 1, int(here) + 1):
                idx, along = st["legs"][leg(e, d)]
                behind = here - e - along
                glow = np.where(behind >= 0, np.exp(-np.maximum(behind, 0) / tail), 0) * show
                rgb[idx] += c["chalk"] * (glow * 0.45)[:, None]

    # --- the feet, last and brightest
    ready = drive * alive * s.hero_light * k["chart"] * (0.0 if s.drops == 0 and act < 1 else 1.0)
    for ahead in (1, 2):  # the outlines of what's next
        n = st["n"] + ahead
        for d in range(many if ready > 0.02 else 0):
            idx, _, rim = st["prints"][(*leg(n // 2, d), n % 2)]
            rgb[idx] += (right if n % 2 else left) * (rim * ready * (0.42 - 0.3 * storm) / ahead)[:, None]
    for step in st["steps"]:
        age, foot, spots, power, soft, _ = step
        white = np.exp(-age / 0.2) * (0.4 if soft else 1.0)
        stay = max(0.0, 1 - age / (5.0 if soft else 2.4 - 0.9 * storm)) ** 1.6
        tone = (right if foot else left) * (1.15 * stay) + c["chalk"] * (1.2 * white)
        other = classes[int(not night)][foot] * (1.15 * stay) + c["chalk"] * (1.2 * white)
        for d, spot in enumerate(spots):
            idx, w, _ = st["prints"][spot]
            rgb[idx] = rgb[idx] * (1 - w * stay)[:, None] + (other if ball and d % 2 else tone) * (w * power * s.hero_light * (1 - 0.6 * big) * (0.7 if soft else 1.1))[:, None]
        step[0] += beats
    st["steps"] = [x for x in st["steps"] if x[0] < (5 if x[4] else 2.4)]

    # --- the lead's sparks, over everything
    for spark in st["sparks"]:
        start, speed, age, trips = spark
        head, glow = start + speed * age, 1.4 * s.hero_light * min(1.0, 2 * (2 - age))
        for trip in trips:
            for j in range(max(0, int(head) - 1), min(len(trip), int(head) + 1)):
                idx, along = st["legs"][trip[j]]
                on = np.abs(head - j - along - 0.09) < 0.09
                rgb[idx[on]] = c["chalk"] * glow
        spark[2] += beats
    st["sparks"] = [x for x in st["sparks"] if x[2] < 2]
    f.light("stamp", left, 0.2 + 0.8 * ear.thump)
    f.light("new figure", right, 0.2 + 0.8 * ear.crack)
