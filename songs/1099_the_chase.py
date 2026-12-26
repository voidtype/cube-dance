"""A car racing the train above it. On the top edges dirty-green carriages rattle along an elevated line with
their windows lit, and on the floor one bronze car tears after them, blinking in and out between the shadows of
the iron legs. The strings are its throttle: every phrase makes it surge. Crates and a red light are missed by
inches. The drop takes the bend: the whole line tips over a corner and both race down posts and along rails on
one long loop, sparks off the wheels. When the beat goes, the train stands at a cream platform.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The Chase", "artist": "Keeno", "bpm": 175.0, "seconds": 207}
SWATCHES = {"green": "#2f7d3a", "window": "#ffe9a0", "bronze": "#ff7a1a", "lamp": "#fff6e0", "stop": "#ff0a14",
            "iron": "#1c3a5c", "platform": "#ffdca0"}
TOP, FLOOR = (2, 6, 7, 3), (0, 4, 5, 1)      # the four corners of each square, both the same way round
BEND = (2, 6, 4, 5, 1, 3)                    # one loop over six edges: across, down, along, across, up, back


def _loop(cube, corners):
    """How far round a closed route every light is, in edges, or -99 off it."""
    far = np.full(cube.n, -99.0, np.float32)
    gap = np.full(cube.n, 9.0, np.float32)
    for i, a in enumerate(corners):
        b = corners[(i + 1) % len(corners)]
        pixels, along = cube.route(a, b)
        p, q = cube.corner_xyz[a], cube.corner_xyz[b]
        spot = p + (q - p) * np.asarray(along)[:, None]
        off = np.linalg.norm(cube.xyz[pixels] - spot, axis=1)
        nearer = off < gap[pixels]
        hit = pixels[nearer]
        far[hit], gap[hit] = i + np.asarray(along)[nearer], off[nearer]
    return far


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": Place(cube), "y": y,
            "top": _loop(cube, TOP), "floor": _loop(cube, FLOOR), "bend": _loop(cube, BEND),
            "platform": (y > 1.0) & (z > 1.0), "train": 0.0, "car": 0.0, "speed": 0.0, "surge": 0.0,
            "things": [], "sparks": 0.0, "turn": 0.0, "count": 0, "flare": 0.0, "stop": 0.0}


def _behind(place, at, laps):
    """Edges behind something at ``at`` on a loop, and far away for lights that aren't on it."""
    return np.where(place < 0, 50.0, (at - place) % laps)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, y = st["hero"], st["at"], st["y"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["things"].clear()
        st["turn"], st["sparks"], st["surge"] = 0.0, 0.0, 0.0
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    drive = s.drive

    # The strings push the car, and the beat pushes them both
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 1.2)
    st["surge"] += (0.9 * h.level - st["surge"]) * (1 - np.exp(-beats / 1.5))
    goal = 0.09 + 0.24 * drive + 0.10 * s.storm * (s.drops > 0)
    st["speed"] += (goal - st["speed"]) * (1 - np.exp(-beats / 2.0))
    st["train"] = (st["train"] + beats * st["speed"]) % 12.0
    st["stop"] += ((drive < 0.3 and s.opened > 8) - st["stop"]) * (1 - np.exp(-beats / 3.0))
    st["sparks"] *= np.exp(-beats / 0.9)
    if s.drop:
        st["sparks"] = 1.0
        if s.drops == 1:
            st["train"] = 0.9  # into the corner on the beat
        st["things"].clear()

    # After the drop, every other scene is run on the long loop
    bend = s.drops > 0 and drive > 0.4 and s.scene % 2 == 0
    laps = 6.0 if bend else 4.0
    line = st["bend"] if bend else st["top"]
    road = st["bend"] if bend else st["floor"]
    train = float(st["train"])
    car = train + (-2.75 if bend else -0.75) + 0.95 * float(st["surge"])

    # --- the iron legs: hidden until a carriage is over them --------------------------------------------
    if not bend:
        tail = (train - np.array([0.0, 1.0, 2.0, 3.0])) % 4.0     # edges since the train reached each leg
        over = np.where(tail < 1.5, 0.65 + 0.35 * np.cos(TAU * tail / 0.5), 0.0)
        for i, corner in enumerate(TOP):
            leg = (g.gaps[:, corner] + g.gaps[:, FLOOR[i]] < 1.12) & g.post
            stripes = (y[leg] * 3.0) % 1.0 < 0.55                 # riveted, not solid
            rgb[leg] += c["iron"] * (stripes * (0.10 + 0.9 * over[i]) * alive * (0.4 + 0.6 * drive))[:, None]

    # --- the train --------------------------------------------------------------------------------------------
    back = _behind(line, train, laps)
    cars = 3 if not bend else 5
    unit = back % 0.5
    body = (back < 0.5 * cars) & (unit < 0.42)
    pane = body & ((unit % 0.14) > 0.05) & ((unit % 0.14) < 0.11)
    rattle = 0.75 + 0.25 * ear.crack
    rgb[body] += c["green"] * (0.75 * alive * rattle)
    rgb[pane] = c["window"] * (0.85 * alive * rattle)
    rgb[(back < 0.05)] = c["lamp"] * alive

    # --- in the way: crates, and a red light, come up out of the dark --------------------------------------------
    if ear.snap and drive > 0.5 and len(st["things"]) < 2:
        st["count"] += 1
        st["things"].append([(car + 0.95) % laps, st["count"] % 4 == 0, 0.0, laps])
    kept = []
    for thing in st["things"]:
        thing[2] += beats
        if thing[2] < 4 and thing[3] == laps:
            kept.append(thing)
            gap = np.where(road < 0, 9.0, np.abs((road - thing[0] + laps / 2) % laps - laps / 2))
            fade = np.clip((4 - thing[2]) * 1.2, 0, 1) * alive
            if thing[1]:
                rgb[gap < 0.13] += c["stop"] * fade
            else:
                rgb[(gap < 0.09) & (gap > 0.035)] += c["platform"] * (0.6 * fade)
    st["things"] = kept

    # --- sparks: off the rail above, and up from the road below ---------------------------------------------------
    if ear.beat and ear.beats % 4 == 0 and s.storm > 0.5 and s.drops:
        st["sparks"] = max(st["sparks"], 0.7)
    if st["sparks"] > 0.03:
        born = 1 - st["sparks"]
        flying = (g.grain + 1.7 * born) % 1.0 < 0.17
        for place, at in ((line, train), (road, car)):
            trail = _behind(place, at, laps)
            near = (trail > 0.05) & (trail < 0.25 + 1.6 * born)
            rgb[flying & near] += c["lamp"] * (1.2 * st["sparks"])
        rain = flying & g.post & (np.abs(np.abs(y) - (1.25 - 1.6 * born)) < 0.22)
        rgb[rain] += c["bronze"] * (1.1 * st["sparks"])

    # --- the platform -----------------------------------------------------------------------------------------------
    if st["stop"] > 0.02:
        rgb *= 1 - 0.55 * st["stop"]
        doors = (g.x * 2.5) % 1.0 < 0.6
        rgb[st["platform"] & doors] += c["platform"] * (0.30 * st["stop"] * alive)
    rgb *= s.light

    # --- the car, on top of everything ----------------------------------------------------------------------------------
    gone = _behind(road, car, laps)
    ahead = np.where(road < 0, 50.0, (road - car) % laps)
    shadow = (road * 5.0) % 1.0 < 0.30                             # the legs' shadows lie across the road
    lit = ~shadow | bend
    power = alive * s.hero_light
    beam = np.clip(1 - ahead / (0.40 + 0.5 * h.level), 0, 1) * lit
    rgb += c["lamp"] * (beam * (0.12 + 0.45 * h.level) * power)[:, None]
    hull = (gone < 0.46) & lit
    rgb[hull] = c["bronze"] * ((1.0 + 0.3 * st["flare"]) * power)
    rgb[(gone < 0.06)] = c["lamp"] * power
    streak = np.clip(1 - (gone - 0.46) / (0.25 + 1.1 * st["surge"]), 0, 1) * (gone >= 0.46) * lit
    rgb += c["stop"] * (streak * 0.75 * power)[:, None]
