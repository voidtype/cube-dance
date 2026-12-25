"""Tide on white sand, seen from above, with the sea coming in over one corner of the cube.

Four ideas. FOAM: a scalloped sheet of water slides up the beach in three beats and drains for five,
and only its hard white lip lights the frame. WET SAND: where the water has been the sand shines, then
dries out grain by grain, so every wave leaves a picture of how far it got. LACE: each sung note throws
its own thread of foam up the beach, high notes further, and it slides back as it fades; nothing else is
as white. PLANKTON: when the beat goes, the sea is black and the voice wakes blue sparks that drift.

The intro is one lip on one floor edge. Verses go from the floor, to a tilting tank of water, to a tide that
climbs the posts. Before a chorus the undertow sucks the sea out and leaves the beach black. Then a leaning
wall of foam breaks over one corner, a hollow barrel rolls through, and the
surf pours off the roof down two posts. The second time it is dusk: a white
sea and a coral sea charge from opposite corners and throw spray up the posts where they collide. After
that come two crossing seas, a whirlpool, the sun going down into the water, and two barrels at right angles.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, inside, skin

API = 1
SONG = {"title": "Pure Shores", "artist": "All Saints", "bpm": 100.6, "seconds": 269}
SWATCHES = {"foam": "#f4fff6", "lagoon": "#00b8a8", "deep": "#0038a0", "sand": "#ffc070", "coral": "#ff4a38",
            "plankton": "#1c6cff"}
KNOBS = {"voice": Knob(1.0, 0, 1.5), "wet sand": Knob(1.0, 0, 1.6), "reach": Knob(1.0, 0.5, 1.4)}
PADS = {"wave": Pad("fire", "foam"), "night": Pad("hold", "plankton")}
SWELL = 8  # beats from one wave to the next
DAY = ("barrel", "surf", "whirl", "sun")  # what a chorus goes through, eight bars each
DUSK = ("seas", "whirl", "sun", "across")


def setup(cube):
    g = Place(cube)
    # u runs up the beach from the sea's corner, v along the waterline
    u, v = -(g.x + g.z) / 1.45, (g.x - g.z) / 1.45
    edge, _ = cube.route(4, 5)
    shore = np.zeros(cube.n, bool)
    shore[edge] = True
    return {"hero": Hero("voice", 280, 1000), "score": Score(fade=False), "at": g, "u": u.astype(np.float32),
            "v": v.astype(np.float32), "floor": g.y < -0.86, "roof": g.y > 0.86, "shore": shore,
            "ends": (g.post | g.corner) & (np.abs(u) > 0.9), "sides": (g.post | g.corner) & (np.abs(v) > 0.9),
            "walkers": Walkers(cube, 7), "wet": np.zeros(cube.n, np.float32), "tide": 0.0, "notes": [],
            "spark": np.zeros(7), "next": 0, "wave": 99.0, "waves": 0, "roll": 0.0, "push": 0.0,
            "night": 0.0, "chorus": 0.0, "out": 0.0, "scene": "", "age": 0.0,
            "dry": 0.65 * g.lane + 0.35 * g.grain,  # strip by strip, with ragged ends
            "sc": [w(q * v).astype(np.float32) for q in (2.3, 7.0) for w in (np.sin, np.cos)]}


def reach(p):
    """How far up the beach the water is, 0-1: a quick run in, a pause, a long drain."""
    p = p % SWELL
    return 1 - (1 - p / 3) ** 2.5 if p < 3 else 0.5 + 0.5 * np.cos(np.pi * ((p - 3) / 5) ** 1.4)


def lip(d, wake):
    """Foam: a hard front at d = 0 and a wake thinning out to seaward (d < 0)."""
    return np.clip(1 - d / 0.03, 0, 1) * np.square(np.clip(1 + d / wake, 0, 1))


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    u, v, floor, roof = st["u"], st["v"], st["floor"], st["roof"]
    alive = min(1.0, 7 * f.energy)
    if f.discontinuity:
        st["notes"].clear()
        st["wet"][:] = 0
        st.update(wave=99.0, waves=0, tide=0.0, night=0.0, out=0.0)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    st["tide"] += beats * way
    st["wave"] += beats
    if s.drop or f.pad["wave"].pressed:
        st["wave"], st["tide"] = 0.0, 0.0
        st["waves"] += 1
        st["night"] = st["out"] = 0.0
        st["wet"][:] = 0
        st["notes"].clear()
    if ear.beat:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.35)
    ease("night", max((s.calm > 3 and s.opened >= 12) * 1.0, f.pad["night"].held), 2.0)
    ease("chorus", 1.0 if s.storm > 0.6 else 0.0, 1.0)
    night, storm = st["night"], st["chorus"]
    two = st["waves"] > 0 and st["waves"] % 2 == 0
    dusk = storm * two
    scene = (DUSK if two else DAY)[s.scene % 4] if storm > 0.5 else "beach"
    st["age"] = 0.0 if scene != st["scene"] else st["age"] + beats
    st["scene"] = scene
    # The undertow: three beats before a chorus the sea is sucked out and the beach goes black
    # (not while a wave from the pad is still breaking)
    pull = s.togo < 3.2 and st["wave"] > 7 and s.since > 19 and not getattr(s, "_looped", False)
    st["out"] += (pull - st["out"]) * (1 - np.exp(-beats / (0.45 if pull else 0.3)))
    out = st["out"]
    act = 0 if s.opened < 12 and not s.drops else 1 + (s.opened // 32) % 3

    # --- the beach: the water slides in, and the sand it leaves shines ---------------
    s2, c2, s7, c7 = st["sc"]
    slow, quick = 0.13 * st["tide"], -0.4 * st["tide"]
    cusps = (0.17 * np.abs(s2 * np.cos(slow) + c2 * np.sin(slow)) + 0.05 * (s7 * np.cos(quick) + c7 * np.sin(quick))).astype(np.float32)
    front = -1.35 + 2.1 * reach(st["tide"]) * k["reach"] * (0.8 + 0.25 * storm) + 0.07 * st["push"] - 1.2 * out
    slope = u + 0.55 * (g.y + 1)  # the beach climbs, so on the posts the lip is a waterline
    if act == 0:
        where = st["shore"] * 1.0
        d = -g.z + 0.65 - 1.45 * reach(st["tide"])  # a pool always stays at the near end
    elif scene == "surf":  # the roof is a second beach, and its sea is across from the first
        where = (floor | roof) * 1.0
        front = -0.45 + 1.35 * reach(st["tide"]) * k["reach"] + 0.07 * st["push"] - 1.2 * out  # never drains right away
        d = np.where(floor, u, -u) + cusps - front
    elif scene != "beach":  # the solids have the frame to themselves
        where = d = None
    elif act == 1:
        where = floor * 1.0
        d = u + cusps - front
    elif act == 2:  # the cube is a tank, and the water in it tips from corner to corner
        lean = TAU * st["tide"] / 16
        where = np.ones(f.cube.n, np.float32)
        d = g.y + 0.42 * (g.x * np.cos(lean) + g.z * np.sin(lean)) + 0.75 - 1.1 * reach(st["tide"]) + 1.3 * out
        d = d - 0.05 * st["push"]
    else:
        where = ~roof * 1.0
        d = slope + cusps - front
    if scene in ("beach", "surf"):
        under = (d < 0) * where
        wet = st["wet"]
        wet *= np.exp(-beats / (5.0 + 3 * storm))
        np.maximum(wet, under, out=wet)
        shine = np.clip((wet - 0.15 - 0.85 * st["dry"]) * 8, 0, 1) * (1 - under)
        fresh = np.clip(1.6 * wet - 0.5, 0, 1)[:, None]
        gleam = c["sand"] * (1 - 0.4 * fresh) + c["foam"] * 0.4 * fresh
        gleam = gleam * (1 - 0.9 * dusk) + c["coral"] * 0.9 * dusk
        rgb += gleam * (shine * (1 - 0.8 * storm) * (act != 2) * (0.30 + 0.35 * ear.crack) * k["wet sand"] * alive * (1 - 0.9 * night))[:, None]
        # behind the lip, bars of water with black between them, each thinner than the last
        lace = ((-d / 0.42) % 1.0 < 0.62 + 0.3 * d) * (d > -1.7) if scene != "surf" else (-d / 0.7) % 1.0 < 0.8
        rgb += c["lagoon"] * (under * lace * 0.95 * alive * (1 - 0.75 * night))[:, None]
        rgb += c["foam"] * (where * lip(d, 0.16) * (0.65 + 0.35 * st["push"]) * alive * (1 - 0.5 * night))[:, None]

    # --- the chorus: one solid at a time -------------------------------------------------
    if storm > 0.02 and scene != "beach":
        st["roll"] += beats * way
        roll, phase = st["roll"], (st["tide"] % SWELL) / SWELL
        push = st["push"]

        def barrel(w, turn, middle, r, width):
            """A hollow wave lying across w. Its lip pitches over once a bar; inside it's empty."""
            dw, dy = turn * w - middle, g.y + 0.15 + 0.2 * np.cos(TAU * phase)
            shell = np.abs(np.hypot(dw, dy) - r - 0.10 * push) < width
            on = np.flatnonzero(shell)
            curl = np.ones(f.cube.n, np.float32)
            curl[on] = (np.arctan2(dy[on], dw[on]) / TAU + turn * roll / 4) % 1.0
            return shell, shell * (curl < 0.70) * (1 - 0.4 * curl), shell * (curl < 0.08)

        if scene == "surf":  # the roof's sea pours off its edge: two solid falls, down the posts either side
            fall = (0.5 * g.y + roll / 4 + 0.5 * (v > 0)) % 1.0
            rgb += c["lagoon"] * (st["sides"] * (fall < 0.74) * storm)[:, None]
            rgb += c["foam"] * (st["sides"] * (fall < 0.12) * 0.9 * storm)[:, None]
        elif scene == "barrel":
            shell, body, crest = barrel(u, 1, -1.3 + 2.6 * phase, 0.95, 0.25)
            rgb += (c["lagoon"] * (body * storm)[:, None]) + c["foam"] * (crest * 0.9 * storm)[:, None]
        elif scene in ("seas", "across"):  # two of them, and they burn gold where they cross
            one = barrel(u, 1, -1.3 + 2.6 * phase, 0.90, 0.19)
            other = barrel(u, -1, -1.3 + 2.6 * phase, 0.90, 0.19) if scene == "seas" else \
                barrel(v, 1, 1.5 - 3.0 * ((phase + 0.5) % 1.0), 0.75, 0.22)
            both = one[0] & other[0]
            rgb += c["lagoon"] * (one[1] * ~both * storm)[:, None]
            rgb += c["coral"] * (other[1] * ~both * 1.1 * storm)[:, None]
            rgb += c["sand"] * (both * 1.2 * storm)[:, None]
            rgb += c["foam"] * (np.maximum(one[2], other[2]) * 0.8 * storm)[:, None]
            if scene == "seas":  # each sea stands in the post it came from, empties to meet the other, fills the far one
                top = -1.05 + 2.1 * min(1.0, 1.35 * abs(2 * phase - 1)) + 0.08 * push
                full = st["ends"] * (g.y < top) * ~(one[0] | other[0])
                blue = (u < 0) == (phase < 0.5)
                rgb += c["lagoon"] * (full * blue * storm)[:, None] + c["coral"] * (full * ~blue * 1.1 * storm)[:, None]
                rgb += c["foam"] * (full * (g.y > top - 0.14) * 0.8 * storm)[:, None]
        elif scene == "whirl":  # two funnels wound opposite ways, turning against each other
            wind = 0.13 * (g.y + 1)
            right = (2 * (g.around + wind) + roll / 8 + 0.04 * push) % 1.0 < 0.25
            left = (2 * (g.around - wind) - roll / 12) % 1.0 < 0.20
            rgb += c["lagoon"] * ((right & ~left) * 0.9 * storm)[:, None]
            rgb += (c["coral"] if two else c["deep"]) * ((left & ~right) * 1.0 * storm)[:, None]
            rgb += c["foam"] * ((right & left) * (0.7 + 0.5 * push) * storm)[:, None]
        elif scene == "sun":  # a big sun over one corner goes down into tilting water
            sink = min(1.0, st["age"] / 32)
            level = -0.42 + 0.22 * np.sin(TAU * phase) * v + 0.12 * push
            ball = np.sqrt((g.x - 1) ** 2 + (g.z + 1) ** 2 + (g.y - 1.0 + 1.7 * sink) ** 2) - 1.12 - 0.06 * push
            disc, above = inside(ball, 0.03), g.y > level
            glitter = (g.y * 5 + 0.5 * g.lane + roll / 2) % 1.0 < 0.4
            rgb += c["coral"] * (disc * above * 1.1 * storm)[:, None]
            rgb += c["sand"] * ((skin(ball, 0.10) * above + disc * ~above * glitter) * 0.9 * storm)[:, None]
            rgb += c["foam"] * (lip(g.y - level, 0.14) * 0.9 * storm)[:, None]
            bars = (((level - g.y) / 0.3 - roll / 4) % 1.0 < 0.4) & ~above
            rgb += c["lagoon"] * (bars * (1 - disc) * 0.75 * storm)[:, None]

    # --- the wave that brings the chorus in ----------------------------------------------
    since = st["wave"]
    if since < 7:
        rgb *= np.clip((since - 3.5) / 2.5, 0, 1)
        gone = np.clip((6 - since) / 2, 0, 1)
        slip = 1 - (1 - min(1.0, since / 2.5)) ** 2
        if not two:  # one leaning wall of foam breaks over the sea's corner and thins to a lip as it runs
            d = u - 0.42 * g.y + 0.5 * cusps - (1.75 * slip - 0.25)
            thick = 0.16 + 1.5 * np.clip(1 - since / 2, 0, 1)
            white = (d < 0) & (d > -thick)
            water = (d <= -thick) & ((-d / 0.46) % 1.0 < 0.45 - 0.05 * since)
            rgb += c["foam"] * (white * 1.15 * gone)[:, None] + c["lagoon"] * (water * gone)[:, None]
        else:  # a white sea and a coral one charge at each other, and spray goes up where they hit
            met = max(0.0, since - 1.0)
            line = 0.80 + 0.60 * min(1.0, since)
            far = 1.4 - np.abs(v) + 0.35 * g.y * (1 - min(1.0, since)) + 0.3 * cusps * (since < 1)
            tail = 0.95 * max(0.0, since - 0.7)
            sheet = (far < line) & (far > tail)
            comb = (far / 0.4) % 1.0 < 1.0 - 0.35 * np.clip(3 * since - 1.2, 0, 1)
            near = v < 0
            rgb += (c["foam"] * (1 - min(1.0, met)) + c["lagoon"] * min(1.0, met)) * (sheet * comb * near * 1.1 * gone)[:, None]
            rgb += c["coral"] * (sheet * comb * ~near * 1.2 * gone)[:, None]
            if met:
                top = -1 + 2.6 * (1 - (1 - min(1.0, met / 1.2)) ** 2) - 0.5 * max(0.0, met - 1.8)
                spray = (np.abs(v) < 0.34) & (g.y < top) & (g.y > top - 1.6 + 0.35 * met)
                rgb += c["foam"] * (spray * 1.2 * gone)[:, None]

    # --- no beat: black water, and sparks that the voice wakes ----------------------------
    walk = st["walkers"]
    riding = scene in ("surf", "whirl")  # in the surf the sparks are drops of spray that jump along on the beat
    walk.move(way * beats * (0.12 + 0.9 * st["push"] if riding else 0.10 + 0.25 * h.level))
    st["spark"] *= np.exp(-beats / 2.5)
    if h.note or ear.beat or ear.snap:
        st["spark"][st["next"]] = 1.0
        st["next"] = (st["next"] + 1) % 7
    if night > 0.02:
        spots = walk.light(0.42 * f.size)
        rgb += c["plankton"] * ((spots @ (0.35 + st["spark"]).astype(np.float32)) * 1.6 * night * alive)[:, None]

    elif riding:
        spots = walk.light(0.24 * f.size)
        rgb += (c["sand"] if two else c["foam"]) * (spots.max(axis=1) * storm * np.clip((since - 5) / 2, 0, 1))[:, None]

    rgb *= 1 - (0.45 - 0.2 * storm) * h.shine * (since > 6)
    rgb *= (1 - out) ** 2

    # --- the voice: each note throws a thread of lace up the sand --------------------------
    if h.note:
        st["notes"] = st["notes"][-2:] + [[0.0, float(np.clip(h.pitch, 0, 1)), len(st["notes"]) + st["next"]]]
    hush = (1 - 0.9 * out) * min(1.0, since / 3)  # the crash has the first bar's edge to itself
    for one in st["notes"]:
        newest = one is st["notes"][-1]
        one[0] += beats * (0.35 if h.on and newest else 1.0)
        age, pitch, n = one
        if age > 3.5:
            continue
        thrown = -0.75 + 1.7 * pitch + 0.22 * (1 - np.exp(-age / 0.15)) - 0.22 * age  # up, then back out
        scallop = 0.20 * np.abs(np.sin(2.3 * v + 1.9 * n))
        if act == 0:
            space, d = floor, u + scallop - thrown
        elif scene != "beach" or act == 2:  # a slanting ring round the frame, as high as the note
            space, d = True, g.y + (0.30 if n % 2 else -0.30) * u - 0.70 * thrown - 0.15
        else:
            space, d = ~roof if act > 1 else floor, u + scallop + 0.3 * (g.y + 1) - thrown
        glow = np.exp(-age / 0.9) * (0.7 + 0.6 * h.level * newest)
        tone = c["foam"] * (1 - 0.6 * night) + c["plankton"] * 0.6 * night
        rgb += tone * (lip(d, 0.30 * f.size) * space * glow * 1.35 * k["voice"] * alive * hush)[:, None]
    f.light("wave", c["foam"], 0.2 + 0.8 * reach(st["tide"]))
