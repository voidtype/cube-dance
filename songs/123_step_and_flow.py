"""A dancer's footwork chart, danced faster than you can learn it.

STEP: every kick, snare and note sets down the next footprint, a long sole and a small heel with a
gap between, red for the left foot and jade for the right, walking the edges of the cube. Pale
outlines show where the next steps go. FLOW: a ribbon of light glides along the same path, always
catching the feet up, and it swells with the melody.
The intro is one dancer on a black floor, one step a kick, then the dashed chart, then a partner.
In a breakdown the shoes come off: no steps, just two long slides passing each other, and the notes
leave soft prints that melt away. On the drop two giant shoes stamp the cube, LEFT then RIGHT, a beat
apart: slanted solid soles that cut hard through one side, turn on the heel, and leave only their
hollow outline while the other side is black. Then two thin sheets, one red and one jade, pivot against
each other through the frame, an eighth of a turn per footfall, and burn pale only where they cross.
A couple sets off under them, one on the
floor and one on the ceiling. Every eight bars they learn a new figure
(box step, climb, wheel, grand tour). The second drop is the night class: violet and lemon shoes,
the giants stamp front and back, and a second couple joins for the long figures
and the followers dance backwards. From the
third, both classes share the floor, each couple in its own shoes.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, skin, turned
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
    return {"hero": Hero("lead", 290, 800), "score": Score(), "at": at, "legs": legs, "prints": prints,
            "far": far, "charts": charts, "xyz": cube.xyz.astype(np.float32), "turn": 0.0, "face": 0.0, "steps": [], "n": 0, "pos": 0.0, "wait": 0.0,
            "giants": [], "due": [], "scene": 0, "extra": 0, "slide": 0.0, "dash": 0.0, "swell": 0.0}


def render(f, rgb):
    st, h, g, c, k = f.state, f.state["hero"], f.state["at"], f.colour, f.knob
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["steps"].clear(), st["giants"].clear(), st["due"].clear()
        st["pos"] = st["n"] / 2
    storm, drive, calm = s.storm, s.drive, 1 - min(1.0, s.drive * 1.6)
    night = s.drops > 0 and s.drops % 2 == 0
    ball = s.drops > 2  # from the third drop on, both classes share the floor
    left, right = (c["violet"], c["lemon"]) if night else (c["left"], c["right"])
    if f.pad["new figure"].pressed:
        st["extra"] += 1

    # --- which figure, and how many dance it
    act = s.opened // 32
    turn = s.scene if s.drops else 0 if act < 3 else 1
    which = (int(turn) + st["extra"] + (2 if night else 0)) % 4
    fig = FIGURES[which]
    many = 4 if storm > 0.6 and s.drops > 1 and which in (1, 3) else 2 if s.drops or act >= 2 else 1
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
    rgb += c["chalk"] * (dashes * lit * (0.12 - 0.11 * storm + 0.05 * calm))[:, None]
    rgb += c["floor"] * ((0.10 * calm * np.maximum(0, np.sin(3 * g.x + 2 * g.z + 0.8 * st["slide"] * 6.28)))
                         * alive * (0.5 + 0.5 * ear.rumble + 0.4 * calm))[:, None]

    # --- two sheets pivot on the spot, opposite ways, and burn where they cross
    st["turn"] += (st["face"] - st["turn"]) * (1 - np.exp(-beats / 0.16))
    if storm > 0.4:
        a, lean = st["turn"], 0.75 if night else 0.4
        x, y, z = st["xyz"].T
        one = np.abs(x * np.cos(a) + z * np.sin(a) + lean * y)
        two = np.abs(x * np.cos(a + 0.8) - z * np.sin(a + 0.8) - lean * y)
        power = (storm - 0.4) / 0.6 * alive * (0.55 + 0.45 * ear.thump)
        rgb += left * (inside(one - 0.10) * power)[:, None] + right * (inside(two - 0.10) * power)[:, None]
        rgb += c["chalk"] * (inside(np.maximum(one, two) - 0.24) * power)[:, None]

    # --- breakdown: shoes off, two long slides that pass each other
    if calm > 0.02:
        for foot, tone in ((0, left), (1, right)):
            spin = st["slide"] * 0.5 * (1 if foot else -1)
            behind = (g.around - spin) * (1 if not foot else -1) % 1.0
            height = 0.5 + 0.42 * np.sin(6.283 * (g.around + 0.5 * foot) + 0.9 * st["slide"])
            track = np.exp(-np.square((g.up - height) / 0.10))
            rgb += tone * (track * np.maximum(0, 1 - behind / 0.32) ** 1.5 * calm * alive * (0.55 + 0.5 * h.shine))[:, None]

    # --- the drop: two giant soles stamp, left and then right
    fresh = s.drop or f.pad["stamp"].pressed
    if fresh:
        st["due"] = [(0.0, 0, 1.0), (1.0, 1, 1.0), (2.0, 0, 0.7), (2.5, 1, 0.7), (3.0, 0, 0.7), (3.5, 1, 0.9)]
    elif s.scene != st["scene"] and storm > 0.7:
        st["due"] = [(0.0, 0, 0.6), (1.0, 1, 0.6)]
    st["scene"] = s.scene
    for one in [d for d in st["due"] if d[0] <= 0]:
        st["giants"].append([0.0, one[1], one[2]])
    st["due"] = [(d[0] - beats, d[1], d[2]) for d in st["due"] if d[0] > 0]
    big = 0.0
    rgb *= s.light
    if st["giants"]:
        rgb *= 1 - 0.93 * max(p * np.exp(-a / 1.2) for a, _, p in st["giants"])
    for giant in st["giants"]:
        age, foot, power = giant
        # A leaning sole on one side, its arch cut out; it stamps solid, turns on the heel, goes hollow
        sign = 1 if foot else -1
        twist = 0.7 * (1 - np.exp(-age / 0.5)) * sign
        quarter = (np.pi / 4 if ball else np.pi / 2 if night else 0.0)
        reach = 1.65 if ball else 1.2
        spot = (sign * reach * np.cos(quarter), 0.0, sign * reach * np.sin(quarter))
        q = turned(st["xyz"], yaw=-quarter + twist, roll=0.24 * sign, at=spot)
        sole = np.maximum(box(q, 0.42, 1.6, 1.7), 0.17 - np.abs(q[:, 1] + 0.35))
        solid = np.exp(-max(0.0, age - 0.35) / 0.25)
        half = np.maximum(inside(sole) * solid, skin(sole, 0.09))
        press = max(0.0, 1 - age / 1.9) ** 1.2 * power
        white = 0.5 * np.exp(-age / 0.12)
        big = max(big, press)
        rgb += ((right if foot else left) * (1 - 0.7 * white) + c["chalk"] * 0.7 * white) * (half * press * 1.25)[:, None]
        giant[0] += beats
    st["giants"] = [x for x in st["giants"] if x[0] < 3]

    # --- the flow
    show = k["flow"] * alive * (0.15 + 0.85 * st["swell"]) * s.hero_light * (0.0 if s.drops == 0 and act < 1 else 1.0)
    show *= 1 - 0.6 * big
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
            rgb[idx] += (right if n % 2 else left) * (rim * ready * (0.42 - 0.2 * storm) / ahead)[:, None]
    for step in st["steps"]:
        age, foot, spots, power, soft, _ = step
        white = np.exp(-age / (0.8 if soft else 0.2))
        stay = max(0.0, 1 - age / (5.0 if soft else 2.4)) ** 1.6
        tone = (right if foot else left) * (1.15 * stay) + c["chalk"] * (1.2 * white)
        other = (c["lemon"] if foot else c["violet"]) * (1.15 * stay) + c["chalk"] * (1.2 * white)
        for d, spot in enumerate(spots):
            idx, w, _ = st["prints"][spot]
            rgb[idx] = rgb[idx] * (1 - w * stay)[:, None] + (other if ball and d % 2 else tone) * (w * power * s.hero_light * (0.7 if soft else 1.1))[:, None]
        step[0] += beats
    st["steps"] = [x for x in st["steps"] if x[0] < (5 if x[4] else 2.4)]
    f.light("stamp", left, 0.2 + 0.8 * ear.thump)
    f.light("new figure", right, 0.2 + 0.8 * ear.crack)
