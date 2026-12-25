"""Red alert in a sealed bunker. The cube is a blast door frame with a warning lamp bolted in each corner.

THE SIREN is the hero. Each note fires a corner lamp white, held for as long as the tone lasts, and throws
a hard sound-ring off it that runs away down the frame; low notes sound from the floor, high from the roof.
THE BEACON is a rotating lamp with solid wedges of red for beams. The intro has one small lamp sweeping
one corner and a guard's torch on patrol, and gains a lamp each act. The drops put a huge one in the middle.
THE BLAST DOORS are amber hazard-striped jaws with a hot seam. In the verse one jaw creeps in a clunk at a
time; in the chorus they bite from alternate ends. THE COUNTDOWN is eight bars on the posts (two posts for
the first drop, all four after): they stack up in the build, then go out one a beat to the last.
Breakdown: the power is out. A thin green scanner sheet feels its way through the dark over a few people
running for the exit, and each one it catches flares. After the last chorus the lamp goes green: all clear.
First drop: the shut doors are blown apart from the seam and the red beacon turns between them; then
the doors bite on the snare, then lamps relay corner to corner. Second drop: containment has failed.
Every edge splits open in the middle and the halves slam into the corners. The beacon has torn off its axle
and a green one tumbles against it, white-hot where they cross. The doors slam from floor and roof instead.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, turned

API = 1
SONG = {"title": "Alarm (feat. MC ID)", "artist": "Sub Focus/MC ID", "bpm": 174, "seconds": 187}
SWATCHES = {"alert": "#ff0a08", "hazard": "#ff8a00", "flare": "#fff1dc", "exit": "#00ff6a"}
RELAY = (0, 5, 3, 6)  # lamps that are never neighbours


def setup(cube):
    at = Place(cube)
    p = cube.xyz
    c = np.asarray(cube.corner_xyz)
    half = np.abs(c).max()
    # Bearing of every light from each corner lamp, and which of the eight countdown bars it's in
    bearing = np.arctan2(p[:, None, 2] - c[None, :, 2], p[:, None, 0] - c[None, :, 0]).astype(np.float32)
    foot, top = at.up[at.post].min(), at.up[at.post].max()
    cell = (at.up - foot) / (top - foot) * 8
    exit_way = np.zeros(cube.n, bool)
    low = [i for i in range(8) if c[i, 1] < 0]
    exit_way[cube.route(low[0], low[0] ^ 1)[0]] = True
    return {
        "hero": Hero("lead", 330, 1100), "score": Score(), "at": at, "half": float(half),
        "xyz": p.T.astype(np.float32).copy(), "round": np.arctan2(p[:, 2], p[:, 0]).astype(np.float32),
        "bearing": np.asfortranarray(bearing), "gap": np.asfortranarray(at.gaps.astype(np.float32)),
        "lamp": np.asfortranarray(at.gaps < 0.13), "bar": np.clip(cell.astype(int), 0, 7),
        "rung": at.post & (np.abs(cell % 1 - 0.5) < 0.36), "exit": exit_way,
        "pair": at.x * at.z > 0,
        "lows": low, "highs": [i for i in range(8) if c[i, 1] > 0],
        "people": Walkers(cube, 5), "rings": [], "fired": np.zeros(8), "count": 0,
        "turn": 0.0, "tumble": 0.0, "door": 0.0, "goal": 0.0, "bite": 0.0, "blast": 9.0, "step": 0,
        "jaw": 1, "bites": 0, "scan": 0.0, "last": 0,
    }


def wedge(angle, heads, width):
    """Solid beams, `width` radians each side, with hard edges."""
    off = np.abs((angle * heads / TAU + 0.5) % 1.0 - 0.5) * TAU / heads
    return np.clip((width - off) / 0.05, 0, 1)


def doors(along, side, shut, half, deep=0.46):
    """Two striped jaws, and the hot edge where they meet. The stripes ride on the jaws."""
    reach = np.abs(along) / half
    mouth = 1.02 - shut
    stripe = ((side + 1.15 * reach + 1.15 * shut) * 1.15 % 1.0) < 0.5
    return (reach > mouth) * (reach < mouth + deep) * stripe, np.abs(reach - mouth) < 0.045


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, half = s.ear, st["half"]
    beats = float(dt / s.span)
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["rings"].clear()
        st.update(door=0.0, goal=0.0, bite=0.0, blast=9.0)
        st["fired"][:] = 0
    x, y, z = st["xyz"]
    storm, second = s.storm, s.drops > 1
    playing = storm > 0.5
    scene = s.scene % 4 if playing else -1
    if s.drop:
        st.update(blast=0.0, bite=0.0, turn=0.0)
        st["rings"].clear()
    st["blast"] += beats
    red = np.zeros(g.n, np.float32)
    amber = np.zeros(g.n, np.float32)
    white = np.zeros(g.n, np.float32)
    green = np.zeros(g.n, np.float32)

    # --- lamps and beams. They turn like motors: steady, one sweep in four beats ---
    st["turn"] = (st["turn"] + beats * TAU / 8) % (4 * TAU)
    st["tumble"] = (st["tumble"] + beats * TAU / 16) % (4 * TAU)
    turn, calm = st["turn"], s.drive < 0.5
    if ear.beat:
        st["step"] += 1
    if playing and scene in (0, 3):
        # The great beacon. Broken loose, it tumbles, and a green one tumbles against it.
        if second:
            q = turned(f.cube.xyz, 0.4, st["tumble"], 0.55)
            angle = np.arctan2(q[:, 2], q[:, 0]) - turn
        else:
            angle = st["round"] - turn
        width = (0.44 if scene == 0 else 0.30) + 0.14 * ear.thump
        red += wedge(angle, 2, width) * (0.75 + 0.25 * ear.rumble) * storm
        if second:
            q = turned(f.cube.xyz, -0.7, 0.9, -st["tumble"])
            leak = wedge(np.arctan2(q[:, 2], q[:, 0]) + turn, 2, 0.25) * storm
            both = np.minimum(red, leak)
            green += leak - both
            red -= both
            white += both
    elif playing and scene == 2:
        # Relay: the lamps hand the alert across the room, two beats each
        on = RELAY[st["step"] // 2 % 4]
        for lamp, paint in ((on, red), (on ^ 7, green if second else red)):
            swing = st["bearing"][:, lamp] - turn * 2
            paint += wedge(swing, 2, 0.34) * (st["gap"][:, lamp] < 1.08) * storm
            paint += st["lamp"][:, lamp] * storm
    elif not calm:
        # The verse: small beacons, one more each act
        many = min(4, 1 + s.opened // 32) if not s.drops else 2
        for j in range(many):
            lamp = RELAY[j]
            way = -1 if j % 2 else 1
            swing = way * st["bearing"][:, lamp] - turn * 1.0
            red += wedge(swing, 2, 0.30) * (st["gap"][:, lamp] < 0.98) * (1 - storm) * alive
            red += st["lamp"][:, lamp] * (0.35 + 0.65 * ear.thump) * (1 - storm) * alive

    # --- blast doors ---
    if playing:
        if ear.snap and st["bite"] < 0.4:
            st["bite"] = 1.0
            st["bites"] += 1
            # Alternate ends. In the last scene every fourth bite is both at once.
            st["jaw"] = 0 if scene == 3 and st["bites"] % 4 == 0 else 1 - 2 * (st["bites"] % 2)
        st["bite"] *= np.exp(-beats / 0.75)
        if scene == 1:
            st["goal"] = 0.22 + 0.56 * st["bite"]
        elif scene == 3:
            st["goal"] = 0.5 * st["bite"]
        else:
            st["goal"] = 0.0
    else:
        # A clunk a bar, and home just as the lights go out
        st["goal"] = 0.92 if s.togo < 8 else 0.12 * (s.opened // 4 % 8) if not calm else 0.0
    quick = 0.08 if scene in (1, 3) else 0.22
    st["door"] += (st["goal"] - st["door"]) * (1 - np.exp(-beats / quick))
    along, side = (y, x + z) if second and playing else (z, x + y)
    if st["blast"] < 2.0:
        out = 1 - np.exp(-st["blast"] / 0.45)
        st["door"] = 1.0 - out
        fade = min(1.0, 2.0 - st["blast"])
        if second:  # the edges split in the middle and the halves slam into the corners
            split, slam = 1 - g.arm, 1 - np.exp(-st["blast"] / 0.8)
            cut = (split > 0.8 * slam - 0.05) & (split < 0.6 + slam)
            burst = cut * (~g.post | st["pair"]) * fade
            st["door"] = 0.0
            red = np.maximum(red, cut * g.post * fade) * (1 - burst)
            green *= 1 - burst
        else:  # blown apart from the seam
            burst = (np.abs(np.abs(along) / half - out) < 0.12) * fade
        white = np.maximum(white, burst)
    if st["door"] > 0.03:
        jaw, seam = doors(along, side, st["door"], half, 0.46 if playing else 0.17)
        # One jaw at a time, except when they blow, and when they meet
        if scene in (1, 3) or not playing and s.togo >= 8:
            one = along * (st["jaw"] if playing else 1) >= 0
            jaw, seam = jaw * one, seam * one
        level = (0.9 * storm if playing else 0.6) * alive
        hot = jaw * np.minimum(1, red + green) if scene == 3 else 0  # stripes the beam passes through glow
        amber += (jaw - hot) * level
        red *= 1 - jaw
        green *= 1 - jaw
        moving = min(1.0, 4 * abs(st["goal"] - st["door"]) + 0.3)
        white += seam * level * moving * 0.8 + hot * level

    # --- power out: the exit line and the runners ---
    if calm and not playing:
        dark = min(1.0, s.calm / 4) * alive
        st["people"].move(beats / 5)
        st["scan"] = (st["scan"] + beats / 32) % 1.0
        tired = wedge(st["bearing"][:, RELAY[1]] - turn * 0.5, 2, 0.18) * 0.8 + st["lamp"][:, RELAY[1]] * 0.6
        if s.drops:
            people = st["people"].light(0.16).max(axis=1)
            arrows = (x * 2.2 - st["scan"] * 16) % 1.0 < 0.45  # the exit line runs one way
            green += st["exit"] * arrows * dark * (0.45 + 0.3 * ear.voice)
            # The scanner: a tilted sheet, there and back in 32 beats
            where = 1.9 * (4 * abs(st["scan"] - 0.5) - 1)
            sheet = np.abs(x + 0.45 * y + 0.25 * z - where) < 0.10
            green += np.maximum(people * 0.8, sheet * 0.9) * dark
            white += people * (np.abs(x + 0.45 * y + 0.25 * z - where) < 0.3) * dark
            if second:
                green += tired * dark
            else:
                red += tired * dark
        else:  # nobody knows yet: one lamp, and one guard's torch
            red += tired * dark
            amber += st["people"].light(0.2)[:, 0] * dark

    paint = np.stack([c["alert"], c["hazard"], c["exit"], c["flare"]]) * np.float32(s.light * (1 - 0.35 * h.shine))
    rgb += np.stack([red, amber, green, white], axis=1) @ paint

    # --- the countdown outlives the lights ---
    if s.togo < 32:
        left = int(np.ceil(s.togo)) if s.togo < 8 else int((32 - s.togo) // 3) + 1
        rung = st["rung"] & (st["pair"] | (s.drops > 0))  # two posts count the first drop in, four the second
        on, top = rung & (st["bar"] < left), rung & (st["bar"] == left - 1)
        rgb[g.post] = 0  # the posts are the counter now, nothing else gets them
        rgb[on] = c["alert"] * 0.5
        rgb[top] = c["flare"]

    # --- the siren ---
    if h.note and alive > 0.2:
        rows = st["highs"] if h.pitch > 0.42 else st["lows"]
        st["count"] += 1
        lamp = rows[(0, 3, 1, 2)[st["count"] % 4]]
        st["fired"][lamp], st["last"] = 1.0, lamp
        st["rings"] = st["rings"][-2:] + [[lamp, 0.10]]
    st["fired"] *= np.exp(-beats / 0.7)
    if h.on:  # a held tone holds its lamp
        st["fired"][st["last"]] = max(st["fired"][st["last"]], 0.85 * h.level)
    siren = np.zeros(g.n, np.float32)
    # In the verse the sound dies inside one edge. In the drop it crosses the whole room.
    reach, thick = 0.75 + 0.85 * storm, 0.028 + 0.02 * storm
    for ring in st["rings"]:
        ring[1] += beats * 0.55
        far = st["gap"][:, ring[0]]
        siren = np.maximum(siren, (np.abs(far - ring[1]) < thick) * np.clip(1.5 * (reach - ring[1]), 0, 1))
    st["rings"] = [r for r in st["rings"] if r[1] < reach]
    for lamp in np.flatnonzero(st["fired"] > 0.05):
        siren = np.maximum(siren, (st["gap"][:, lamp] < 0.17) * st["fired"][lamp])
    siren *= s.hero_light * alive * (1 - g.post * (s.togo < 32))
    hot = np.flatnonzero(siren > 0)
    rgb[hot] += (c["flare"] - rgb[hot]) * siren[hot, None]
