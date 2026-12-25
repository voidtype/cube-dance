"""An eighties platform game played on the frame. Everything snaps to fat square cells, each cell
holds one of the old home computer colours at a time, and it all moves in steps, never smoothly.

The bass is the miner: a white block that jumps along the ledges on every note, stretches while
the note growls and leaves a floor that crumbles behind him. Each corner he reaches is a key.
Take all eight and the doors open.
Intro: a tape loads, fat stripes jerking up one post, then across the top, then down the next. Breakdown: the air
supply, a bar round the top that runs out from green to red with one key blinking in the dark.
First drop: the giant boot, landing on a different side on every downbeat and cracking the floor. Second: the
solar beam, a yellow wall that slams from side to side and throws rays off at right angles. Third: the exit, a
tall cyan doorway with blue ones stepping up to it, flaring yellow as each arrives, turning every two bars. When a trick returns it comes doubled, and where
two things cross their colours clash, as they did on the old machine. Between them the caverns change every
eight bars: conveyor belts under a press, satellites crashing down the posts, two square monsters on patrol.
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
POSTS = ((0, 0), (8, 0), (8, 8), (0, 8))
# The corners in walking order: how many cells a monster moves in one step to get to the next
CAVE = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 1)])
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
        "door": 99.0, "blocks": [], "stack": np.zeros(4, int), "next": 0, "boot": 99.0, "cheat": 99.0, "side": 0, "loaded": 0.0, "zero": 0.0, "crash": np.full(4, 99.0),
    }


def clash(ink, one, first, two, second, both):
    """Two shapes, and a third colour in the cells they share."""
    ink[one] = first
    ink[two] = second
    ink[one & two] = both


def exits(ink, c, g, n, beats, twice, bright):
    """The way out stands lit at one end; doorways step up the corridor to it, and it flares when one arrives."""
    turn = int(beats // 8)                        # every two bars the corridor points another way
    along = g[:, (0, 2, 1)[turn % 3]]
    along = 8 - along if turn % 2 else along
    k = (0, 0, 1, 3, 5, 6, 8, 8)[n % 8]           # stands, walks, arrives on the last beat of the bar
    way_out = along >= (7 if beats < 2 else 8)
    ink[way_out] = c["yellow" if k == 8 else "cyan"] * bright
    if k < 8:
        ink[(along >= k) & (along < k + 2)] = c["blue"] * bright
    if twice:                                     # a second corridor crosses the first
        other = (g[:, (0, 2, 1)[(turn + 1) % 3]] + n + 4) % 12 < 2
        clash(ink, way_out, ink[way_out], other, c["magenta"] * bright, c["red"] * bright)


def beam(ink, c, g, n, beats, twice, bright):
    """A wall of light slams into one side on the downbeat, holds, and crosses to the other."""
    k = (8, 8, 8, 8, 8, 6, 4, 2, 0, 0, 0, 0, 0, 2, 4, 6)[n % 16]
    a, z = (0, 2) if int(beats // 8) % 2 else (2, 0)
    wall = np.abs(g[:, a] - min(max(k, 1), 7) - 0.5 * (1 if k > 4 else -1)) < 1
    ink[wall] = c["yellow"] * bright
    grow = n % 8
    if 1 <= grow <= 4:                            # what it throws off, longer each step
        ray = np.abs(g[:, a] - k) <= 1 + grow
        low, high = (0, 8) if n % 16 < 8 else (8, 0)
        ink[ray & (g[:, z] == low) & (g[:, 1] == 8)] = c["red"] * bright
        ink[ray & (g[:, z] == high) & (g[:, 1] == 0)] = c["cyan"] * bright
    if twice:                                     # a shutter runs through it, floor to roof
        bar = g[:, 1] == np.abs((n + 8) % 16 - 8)
        clash(ink, wall, c["yellow"] * bright, bar, c["blue"] * bright, c["red"] * bright)


def boot(ink, c, g, beats, side, bright, leg="magenta", big=False, stand=2.25):
    """It drops in just before the beat, lands on it, and the floor cracks away from the foot."""
    axis, end = SIDES[side % 4]
    near = np.abs(g[:, axis] - end)
    lift = int(np.ceil(-beats * 9)) if beats < 0 else max(0, int((beats - stand) * 8))
    if big:
        lift = max(0, int(np.ceil((0.25 - beats) * 12)))  # the first one is seen to land
    y = g[:, 1] - lift
    shape = (near <= 1) & (y >= 0) | (near <= 5) & (y >= 0) & (y <= 1)
    if big:
        shape |= (near <= 3) & (y >= 0) & (y <= 5)
    ink[shape] = c["yellow" if 0 <= beats < 0.5 and not big else leg] * bright
    ink[shape & (y == 0)] = c["yellow"] * bright
    if 0 <= beats < 2:                            # the crack runs out, then up the far side
        run = 6 + int(beats * 4)
        far = near + g[:, 1]
        ink[(near >= 6) & ((far == run) | (far == run + 1))] = c["red"] * bright
    return shape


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
        st["door"] = st["boot"] = st["cheat"] = 99.0
    step = 0.0 if f.freeze else dt / s.span
    st["clock"] += step * (-1 if f.reverse else 1)
    if s.ear.beat:
        st["clock"] = float(round(st["clock"]))
    if s.drop:
        st["zero"] = float(round(st["clock"]))
    since = st["clock"] - st["zero"]             # beats since the drop, on the grid
    if s.since < 1:
        since = max(since, 0.0)
    tick, slow, n = int(st["clock"] * 2), int(st["clock"]), int(np.floor(since * 2 + 0.01))
    ink = np.zeros((len(g), 3), np.float32)
    st["loaded"] += step * (f.energy > 0.08)     # beats of tape heard so far
    intro = s.drops == 0 and st["loaded"] < 128
    calm = s.drive < 0.5 and s.calm > 3 and not intro
    # The drop's own trick comes back for eight bars in every thirty-two
    raging = s.since < 32 or s.drops > 0 and s.storm > 0.6 and s.scene % 4 == 3
    alive = min(1.0, 4 * f.energy)

    # --- the cavern -----------------------------------------------------------
    w = f.knob["cavern"] * (0.5 + 0.5 * s.storm) * max(alive, 0.25)
    w = min(w, 1.0)
    if calm or alive < 0.2 and not intro:
        left = np.clip(s.togo / max(s.togo + s.calm, 1), 0, 1) if s.togo < 90 else 1 - s.calm % 96 / 96
        left = int(np.ceil(32 * left))
        bar = st["air"][:left]
        ink[bar] = c["green" if left > 16 else "yellow" if left > 8 else "red"] * 0.6
        if left:
            ink[bar[-1]] = c["white"] * 0.9
        k = slow // 4 * 3 % 8                     # one key, blinking its colours
        ink[st["corner"][:, k]] = c[KEYS[slow // 2 % 4]] * 0.8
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
        b = min(1.0, 0.8 + 0.2 * s.ear.thump) if s.since > 2 else 1.0
        kind, twice = (s.drops - 1) % 3, s.since >= 32
        if kind == 0:
            stamp, part = divmod(since + 0.75, 4)
            foot = boot(ink, c, g, part - 0.75, int(stamp), b, big=s.since < 2, stand=1.5 if twice else 2.25)
            if twice:                             # the other foot, two beats later on the far side
                stamp, part = divmod(since + 2.75, 4)
                other = boot(ink, c, g, part - 0.75, int(stamp) + 1, b, "cyan", stand=1.5)
                ink[foot & other] = c["green"] * b
        elif kind == 1:
            beam(ink, c, g, n, since, twice, b)
        else:
            exits(ink, c, g, n, since, twice, b)
    else:
        room = int(s.scene % 4 + s.drops) % 3
        if room == 0:     # two belts running against each other, ladders, and a press that lands on the bar
            press = g[:, 1] == (0, 0, 2, 4, 6, 8, 8, 4)[n % 8]
            rung = post & ((g[:, 1] - slow) % 3 == 0)
            clash(ink, press, c["blue"] * w, rung, c["yellow"] * w, c["magenta"] * w)
            belt = line & (g[:, 2] == 0) & (g[:, 1] == 8) | line & (g[:, 2] == 8) & (g[:, 1] == 0)
            run = np.where(g[:, 1] == 8, g[:, 0] - tick, g[:, 0] + tick) % 4
            ink[belt] = 0
            ink[belt & (run < 2)] = c["green"] * w
            ink[belt & (run == 2)] = c["red"] * w
        elif room == 1:   # satellites fall down the posts, pile up, and burst along the floor
            for i, (px, pz) in enumerate(POSTS):
                here = post & (g[:, 0] == px) & (g[:, 2] == pz)
                ink[here & (g[:, 1] < st["stack"][i])] = c["blue" if i % 2 else "red"] * w
                for b in st["blocks"]:
                    if b[0] == i:
                        high = g[:, 1] - int(b[1])
                        ink[here & (high >= 3) & (high <= 4)] = c["red"] * w  # burning up
                        ink[here & (high >= 0) & (high <= 2)] = c["cyan"] * w
                if st["crash"][i] < 2:
                    gone = np.abs(g[:, 0] - px) + np.abs(g[:, 2] - pz) - int(st["crash"][i] * 4) - 1
                    ink[(g[:, 1] == 0) & (gone >= 0) & (gone <= 2)] = c["yellow"] * w
        else:             # two square monsters pace the cave in opposite directions and pass through each other
            leg, part = divmod(n, 4)
            one, two = CAVE[leg % 8], CAVE[(leg + 1) % 8]
            at = one * 4 + (two - one) * part
            one, two = CAVE[(3 - leg) % 8], CAVE[(2 - leg) % 8]
            to = one * 5 + (two - one) * (part * 5) // 4
            for a, b, tint in ((CAVE[leg % 8], CAVE[(leg + 1) % 8], "blue"), (one, two, "red")):
                ledge = ((g >= np.minimum(a, b) * 8) & (g <= np.maximum(a, b) * 8)).all(axis=1)
                ink[ledge] = c[tint] * w          # the whole ledge each one is pacing
            clash(ink, ((g >= at) & (g <= at + 4)).all(axis=1), c["magenta"] * w,
                  ((g >= to) & (g <= to + 3)).all(axis=1), c["cyan"] * w, c["yellow"] * w)
    # Blocks keep falling whether or not we're in their room, so it's never empty
    if (s.ear.beat or s.ear.kick) and len(st["blocks"]) < 5:
        st["blocks"].append([st["next"] % 4, 8.9])
        st["next"] += 1
    st["crash"] += step
    for b in list(st["blocks"]):
        b[1] -= 4 * step
        if b[1] <= st["stack"][b[0]]:
            st["stack"][b[0]] += 1
            st["crash"][b[0]] = 0.0
            st["blocks"].remove(b)
    if st["stack"].max() > 5:
        st["stack"][:] = 0

    if f.pad["boot"].pressed:
        st["boot"], st["side"] = 0.0, st["side"] + 1
    st["boot"] += step
    if st["boot"] < 4:
        boot(ink, c, g, st["boot"], st["side"], 1.0)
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
    see = min(1.0, s.hero_light * alive * f.knob["miner"] * quiet)
    age = st["age"][:-1]
    floor = (age > 0) & (age < 1.2 + 2.2 * st["crumb"])  # each tile goes in its own time
    ink[floor] = st["tile"][:-1][floor] * (0.6 * see)
    # Keys: he takes one at each corner
    if f.pad["keys"].pressed:
        st["keys"][:] = False
        st["door"] = st["cheat"] = 0.0
    if here % 8 == 0:
        k = int(np.argmax(st["corner"][min(tour[here], len(g) - 1)]))
        if st["keys"][k]:
            st["keys"][k], st["got"][k] = False, 0.0
            if not st["keys"].any():
                st["door"] = 0.0
    st["got"] += step
    st["door"] += step
    st["cheat"] += step
    for k in np.flatnonzero(st["got"] < 1.5):
        ink[st["corner"][:, k]] = c[KEYS[k % 4]] * see
    if st["cheat"] < 4:                           # the pad: the cave dims and four keys hop, a new colour each beat
        ink *= 0.3
        hop = int(st["cheat"])
        ink[st["corner"][:, [(hop + j) % 8 for j in (0, 3, 5, 6)]].any(axis=1)] = c[KEYS[(hop + 1) % 4]]
    elif st["door"] < 4:
        ink[st["corner"][:, [(slow + j) % 8 for j in (0, 3, 5, 6)]].any(axis=1)] = c["yellow"] * see
    elif not st["keys"].any():
        st["keys"][:] = True
    if h.shine > 0.05 or calm:
        real = body[body < len(g)]
        ahead = tour[(here + np.array([1, 2])) % 64]
        ink[ahead[ahead < len(g)]] *= 0.05  # a dark gap ahead, so he's never lost in the scenery
        ink[real] = c["white"] * (see * (0.45 + 0.55 * h.level))

    shown = st["shown"]
    shown += (ink - shown) * (1 - np.exp(-dt / 0.025))
    rgb += shown[st["which"]] * st["face"][:, None]
