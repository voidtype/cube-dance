"""An eighties platform game played on the frame. Everything snaps to fat square cells, each cell
holds one of the old home computer colours at a time, and it all moves in steps, never smoothly.

The bass is the miner: a white block that jumps along the ledges on every note, stretches while
the note growls and leaves a floor that crumbles behind him. Each corner he reaches is a key.
Take all eight and the doors open.
Intro: a tape loads, fat stripes jerking up one post, then across the top, then down the next. Breakdown: the air
supply, a bar round the top that runs out from green to red with one key blinking in the dark.
First drop: the giant boot stamps on a different side every bar. Second: the solar beam, a yellow
sheet that cuts across and bounces off at right angles. Third: the exit, a corridor of blue and yellow doorways.
Between them the drop's trick returns, and the caverns change every eight bars: conveyor belts, falling blocks, guards on patrol.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Serum - Serum's Gaff - 05 - Manic Miner", "artist": "", "bpm": 178, "seconds": 261}
SWATCHES = {"red": "#ff1408", "blue": "#1020ff", "magenta": "#ff10d0", "green": "#08e820",
            "cyan": "#00d8f0", "yellow": "#ffd000", "white": "#ffffff"}
KNOBS = {"miner": Knob(1.0, 0, 1.3), "cavern": Knob(1.0, 0, 1.5)}
PADS = {"boot": Pad("fire", "magenta"), "keys": Pad("fire", "yellow")}

G = 9  # cells along an edge, corners included
KEYS = ("yellow", "magenta", "cyan", "green")
SIDES = ((0, 0), (2, 8), (0, 8), (2, 0))  # axis and which end, for the boot


def setup(cube):
    q = cube.xyz01 * G
    cell = np.clip(q.astype(int), 0, G - 1)
    code = cell @ np.array([G * G, G, 1])
    codes, which = np.unique(code, return_inverse=True)
    grid = np.stack((codes // (G * G), codes // G % G, codes % G), 1)
    ends = (grid == 0) | (grid == G - 1)
    line = ends.sum(axis=1) >= 2                 # cells on the twelve edges, not the lacing
    part = np.abs(q - cell - 0.5)                # mortar between the bricks
    part[ends[which]] = 0
    face = np.where(part.max(axis=1) > 0.39, 0.12, 1.0).astype(np.float32)
    corners = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)]) * (G - 1)
    tours = []
    for order in ((0, 1, 2), (2, 1, 0), (1, 2, 0)):  # three ways past all eight corners
        path = []
        ring = [0, 1, 3, 2, 6, 7, 5, 4]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            for k in range(G - 1):
                path.append((corners[a] + (corners[b] - corners[a]) * k // (G - 1))[list(order)])
        tours.append(np.array(path))
    look = np.full((G, G, G), len(grid))
    look[tuple(grid.T)] = np.arange(len(grid))
    # The top ring in order, for the air supply
    air = [(k, 8, 0) for k in range(8)] + [(8, 8, k) for k in range(8)]
    air += [(8 - k, 8, 8) for k in range(8)] + [(0, 8, 8 - k) for k in range(8)]
    m = len(grid)
    return {
        "hero": Hero("bass"), "score": Score(), "which": which, "grid": grid, "line": line, "face": face,
        "post": line & ends[:, 0] & ends[:, 2], "tours": [look[tuple(t.T)] for t in tours],
        "air": look[tuple(np.array(air).T)],
        "corner": np.abs(grid[:, None] - corners[None]).max(axis=2) <= 1,
        "tape": cube.rng.random(64) > 0.5, "crumb": cube.rng.random(m).astype(np.float32),
        "shown": np.zeros((m, 3), np.float32), "age": np.full(m + 1, 99.0, np.float32),
        "tile": np.zeros((m + 1, 3), np.float32),
        "clock": 0.0, "at": 0.0, "goal": 0.0, "keys": np.ones(8, bool), "got": np.full(8, 99.0),
        "door": 99.0, "blocks": [], "stack": np.zeros(4, int), "next": 0, "boot": 99.0, "side": 0, "loaded": 0.0,
    }


def exits(ink, st, c, tick, bright):
    """A corridor of square doorways, blue and yellow, stepping towards you."""
    g = st["grid"]
    ring = (g[:, 0] + tick) % 8
    ink[ring < 2] = c["yellow"] * bright
    ink[(ring >= 4) & (ring < 6)] = c["blue"] * bright


def boot(ink, st, c, beats, side, bright):
    """It falls in under a beat, stands on the floor, and the floor either side breaks."""
    g = st["grid"]
    axis, end = SIDES[side % 4]
    near = np.abs(g[:, axis] - end)
    sole = max(0, 6 - int(beats * 8))
    # A leg, and a foot that sticks out along the floor
    shape = (near <= 1) & (g[:, 1] >= sole) | (near <= 5) & (g[:, 1] >= sole) & (g[:, 1] <= sole + 1)
    lift = max(0, int((beats - 2.5) * 6))        # then up it goes again
    if lift:
        shape = (near <= 1) & (g[:, 1] >= lift) | (near <= 5) & (g[:, 1] >= lift) & (g[:, 1] <= lift + 1)
    ink[shape] = c["magenta"] * bright
    ink[shape & (g[:, 1] == (lift or sole))] = c["yellow"] * bright
    if 0.75 < beats < 2.5:                        # rubble thrown up the far side
        high = int(4 * np.sin((beats - 0.75) / 1.75 * np.pi) * 1.9)
        ink[(near >= 7) & (g[:, 1] == high)] = c["red"] * bright


def render(f, rgb):
    st, c, h, dt = f.state, f.colour, f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    g, line, post = st["grid"], st["line"], st["post"]
    if f.discontinuity:
        st["blocks"].clear()
        st["stack"][:] = 0
        st["age"][:] = 99
        st["loaded"] = 0.0
        st["keys"][:] = True
        st["door"] = st["boot"] = 99.0
    step = 0.0 if f.freeze else dt / s.span
    st["clock"] += step * (-1 if f.reverse else 1)
    if s.ear.beat:
        st["clock"] = float(round(st["clock"]))
    tick, slow = int(st["clock"] * 2), int(st["clock"])
    ink = np.zeros((len(g), 3), np.float32)
    st["loaded"] += step * (f.energy > 0.08)     # beats of tape heard so far
    intro = s.drops == 0 and st["loaded"] < 128
    calm = s.drive < 0.5 and s.calm > 3 and not intro
    # The drop's own trick comes back for eight bars in every thirty-two
    raging = s.since < 32 or s.drops > 0 and s.storm > 0.6 and s.scene % 4 == 3
    alive = min(1.0, 4 * f.energy)

    # --- the cavern -----------------------------------------------------------
    w = f.knob["cavern"] * (0.4 + 0.5 * s.storm) * max(alive, 0.25)
    if calm or alive < 0.2 and not intro:
        left = np.clip(s.togo / max(s.togo + s.calm, 1), 0, 1) if s.togo < 90 else 1 - s.calm % 96 / 96
        left = int(np.ceil(32 * left))
        bar = st["air"][:left]
        ink[bar] = c["green" if left > 16 else "yellow" if left > 8 else "red"] * 0.6
        if left:
            ink[bar[-1]] = c["white"] * 0.9
        k = slow // 4 * 3 % 8                     # one key, blinking its colours
        ink[st["corner"][:, k]] = c[KEYS[slow // 2 % 4]] * 0.55
    elif intro:
        act = int(st["loaded"] // 24)
        tape = st["tape"][(g[:, 1] // 2 - tick) % 64]
        pair = ("red", "cyan") if act < 2 else ("blue", "yellow")
        x, y, z = g.T
        on = post & (x == 8) & (z == 8)
        if act >= 1:
            tape = np.where(post, tape, st["tape"][((8 - x) // 2 - tick) % 64])
            on |= line & (y == 8) & (z == 8)
        if act >= 2:
            on |= post & (x == 0) & (z == 8)
        if act >= 3:
            on = post                             # all four at once: nearly in
        ink[on & tape] = c[pair[0]] * 0.55
        ink[on & ~tape] = c[pair[1]] * 0.55
    elif raging:
        b = min(1.0, 0.75 + 0.25 * s.ear.thump)
        kind = (s.drops - 1) % 3
        if kind == 0:
            boot(ink, st, c, s.since % 4, int(s.since // 4), b)
        elif kind == 1:
            # The beam: one upright sheet, and what it throws off at right angles
            k = np.abs((tick + 8) % 16 - 8)
            turn = int(s.since // 8) % 2
            a, z = (0, 2) if turn else (2, 0)
            ink[(g[:, z] == 8 - k) & (g[:, a] >= 4)] = c["red"] * b
            ink[(g[:, a] == k) | (g[:, a] == k + 1)] = c["yellow"] * b
            ink[(g[:, 1] == 8 - k) & (g[:, a] < k)] = c["cyan"] * b
        else:
            exits(ink, st, c, tick, b)
    else:
        room = int(s.scene % 4 + s.drops) % 3
        if room == 0:     # two belts running against each other, and the ladders between
            belt = line & (g[:, 2] == 0) & (g[:, 1] == 8) | line & (g[:, 2] == 8) & (g[:, 1] == 0)
            run = np.where(g[:, 1] == 8, g[:, 0] - tick, g[:, 0] + tick) % 4
            ink[belt & (run < 2)] = c["green"] * w
            ink[belt & (run == 2)] = c["red"] * w
            ink[post & ((g[:, 1] - slow) % 3 == 0)] = c["yellow"] * w
        elif room == 1:   # a block falls down a post on each kick, and they pile up
            for i, (px, pz) in enumerate(((0, 0), (8, 0), (8, 8), (0, 8))):
                here = post & (g[:, 0] == px) & (g[:, 2] == pz)
                ink[here & (g[:, 1] < st["stack"][i])] = c["blue" if i % 2 else "red"] * w
                for b in st["blocks"]:
                    if b[0] == i:
                        ink[here & (np.abs(g[:, 1] - int(b[1])) < 1)] = c["cyan"] * min(1, 1.6 * w)
        else:             # guards pace their ledges, and turn as one
            k = np.abs(tick % 14 - 7)
            for y, z, x, name in ((8, 0, k, "magenta"), (8, 8, 7 - k, "cyan"), (0, 0, 7 - k, "green"), (0, 8, k, "red")):
                ledge = line & (g[:, 1] == y) & (g[:, 2] == z)
                ink[ledge & (g[:, 0] >= x) & (g[:, 0] <= x + 1)] = c[name] * min(1, 1.5 * w)
            gate = np.abs((tick + 4) % 16 - 8)
            ink[post & (g[:, 1] == gate)] = c["blue"] * w
    # Blocks keep falling whether or not we're in their room, so it's never empty
    if (s.ear.beat or s.ear.kick) and len(st["blocks"]) < 5:
        st["blocks"].append([st["next"] % 4, 8.9])
        st["next"] += 1
    for b in list(st["blocks"]):
        b[1] -= 4 * step
        if b[1] <= st["stack"][b[0]]:
            st["stack"][b[0]] += 1
            st["blocks"].remove(b)
    if st["stack"].max() > 5:
        st["stack"][:] = 0

    if f.pad["boot"].pressed:
        st["boot"], st["side"] = 0.0, st["side"] + 1
    st["boot"] += step
    if st["boot"] < 4:
        boot(ink, st, c, st["boot"], st["side"], 1.0)
    ink *= s.light

    # --- the miner, last --------------------------------------------------------
    quiet = 0.55 if calm else 1.0
    if h.note:
        st["goal"] = min(st["goal"] + 3, st["at"] + 6)
    if h.on:                                      # a long growl walks him along
        st["goal"] += 2 * step
    st["at"] = min(st["goal"], st["at"] + step * 12)
    lap, here = divmod(int(st["at"]), 64)
    tour = st["tours"][lap % 3]
    reach = 1 + int(round(2 * h.level))
    body = tour[(here - np.arange(reach + 1)) % 64]
    st["age"] += step
    fresh = st["age"][body] > 0.3
    st["tile"][body[fresh]] = c[KEYS[(here // 8 + s.drops) % 4]]
    st["age"][body] = 0.0
    see = s.hero_light * alive * f.knob["miner"] * quiet
    age = st["age"][:-1]
    floor = (age > 0) & (age < 1.2 + 2.2 * st["crumb"])  # each tile goes in its own time
    ink[floor] = st["tile"][:-1][floor] * (0.6 * see)
    # Keys: he takes one at each corner
    if f.pad["keys"].pressed:
        st["keys"][:] = False
        st["door"] = 0.0
    if here % 8 == 0:
        k = int(np.argmax(st["corner"][min(tour[here], len(g) - 1)]))
        if st["keys"][k]:
            st["keys"][k], st["got"][k] = False, 0.0
            if not st["keys"].any():
                st["door"] = 0.0
    st["got"] += step
    st["door"] += step
    for k in np.flatnonzero(st["got"] < 1.5):
        ink[st["corner"][:, k]] = c[KEYS[k % 4]] * see
    if st["door"] < 4:
        ink[st["corner"][:, [(slow + j) % 8 for j in (0, 3, 5, 6)]].any(axis=1)] = c["yellow"] * see
    elif not st["keys"].any():
        st["keys"][:] = True
    if h.shine > 0.05 or calm:
        real = body[body < len(g)]
        ink[real] = c["white"] * (see * (0.45 + 0.55 * h.level))

    shown = st["shown"]
    shown += (ink - shown) * (1 - np.exp(-dt / 0.025))
    rgb += shown[st["which"]] * st["face"][:, None]
