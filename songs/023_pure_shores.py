"""Tide on white sand, seen from above, with the sea coming in over one corner of the cube.

Four ideas. FOAM: a scalloped sheet of water slides up the beach in three beats and drains for five,
and only its hard white lip lights the frame. WET SAND: where the water has been the sand shines, then
dries out grain by grain, so every wave leaves a picture of how far it got. LACE: each sung note throws
its own thread of foam up the beach, high notes further, and it slides back as it fades; nothing else is
as white. PLANKTON: when the beat goes, the sea is black and the voice wakes blue sparks that drift.

The intro is one lip on one floor edge. Verses keep to the floor, then the slope climbs the posts. The
chorus is a set wave: a hollow barrel rolls through the frame, trailing lines of foam and leaving it all
gleaming. The second time two seas come from opposite corners at dusk and burn coral where they cross.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, skin

API = 1
SONG = {"title": "Pure Shores", "artist": "All Saints", "bpm": 100.6, "seconds": 269}
SWATCHES = {"foam": "#f4fff6", "lagoon": "#00b8a8", "deep": "#0038a0", "sand": "#ffc070", "coral": "#ff4a38",
            "plankton": "#1c6cff"}
KNOBS = {"voice": Knob(1.0, 0, 1.5), "wet sand": Knob(1.0, 0, 1.6), "reach": Knob(1.0, 0.5, 1.4)}
PADS = {"wave": Pad("fire", "foam"), "night": Pad("hold", "plankton")}
SWELL = 8  # beats from one wave to the next


def setup(cube):
    g = Place(cube)
    # u runs up the beach from the sea's corner, v along the waterline
    u, v = -(g.x + g.z) / 1.45, (g.x - g.z) / 1.45
    edge, _ = cube.route(4, 5)
    shore = np.zeros(cube.n, bool)
    shore[edge] = True
    return {"hero": Hero("voice", 280, 1000), "score": Score(fade=False), "at": g, "u": u.astype(np.float32),
            "v": v.astype(np.float32), "floor": g.y < -0.86, "roof": g.y > 0.86, "shore": shore,
            "walkers": Walkers(cube, 7), "wet": np.zeros(cube.n, np.float32), "tide": 0.0, "notes": [],
            "spark": np.zeros(7), "next": 0, "wave": 99.0, "waves": 0, "roll": 0.0, "push": 0.0,
            "night": 0.0, "chorus": 0.0,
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
        st.update(wave=99.0, waves=0, tide=0.0, night=0.0)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    st["tide"] += beats * way
    st["wave"] += beats
    if s.drop or f.pad["wave"].pressed:
        st["wave"], st["tide"] = 0.0, 0.0
        st["waves"] += 1
    if ear.beat:
        st["push"] = 1.0
    st["push"] *= np.exp(-beats / 0.35)
    ease("night", max((s.calm > 3 and s.opened >= 12) * 1.0, f.pad["night"].held), 2.0)
    ease("chorus", 1.0 if s.storm > 0.6 else 0.0, 1.0)
    night, storm = st["night"], st["chorus"]
    dusk = storm * (st["waves"] % 2 == 0)
    scene = s.scene % 4
    act = 0 if s.opened < 12 and not s.drops else 1 + (s.opened // 32) % 3

    # --- the beach: the water slides in, and the sand it leaves shines ---------------
    s2, c2, s7, c7 = st["sc"]
    slow, quick = 0.13 * st["tide"], -0.4 * st["tide"]
    cusps = (0.17 * np.abs(s2 * np.cos(slow) + c2 * np.sin(slow)) + 0.05 * (s7 * np.cos(quick) + c7 * np.sin(quick))).astype(np.float32)
    front = -1.35 + 2.1 * reach(st["tide"]) * k["reach"] * (0.8 + 0.25 * storm) + 0.07 * st["push"]
    slope = u + 0.55 * (g.y + 1)  # the beach climbs, so on the posts the lip is a waterline
    if act == 0:
        where = st["shore"] * 1.0
        d = -g.z + 0.95 - 1.75 * reach(st["tide"])
    elif storm > 0.5 and scene % 2 == 1:  # the roof is a second beach, and its sea is across from the first
        where = (floor | roof) * 1.0
        d = np.where(floor, u, -u) + cusps - front
    elif act == 1:
        where = floor * 1.0
        d = u + cusps - front
    else:
        where = ~roof * 1.0
        d = slope + cusps - front
    under = (d < 0) * where
    wet = st["wet"]
    wet *= np.exp(-beats / (5.0 + 3 * storm))
    np.maximum(wet, under, out=wet)
    shine = np.clip((wet - 0.15 - 0.85 * st["dry"]) * 8, 0, 1) * (1 - under)
    fresh = np.clip(1.6 * wet - 0.5, 0, 1)[:, None]
    gleam = c["sand"] * (1 - 0.4 * fresh) + c["foam"] * 0.4 * fresh
    gleam = gleam * (1 - 0.9 * dusk) + c["coral"] * 0.9 * dusk
    rgb += gleam * (shine * (1 - 0.4 * storm) * (0.30 + 0.35 * ear.crack) * k["wet sand"] * alive * (1 - 0.9 * night))[:, None]
    rgb += c["lagoon"] * (under * lip(d, 2.2) * 0.85 * alive * (1 - 0.75 * night))[:, None]
    rgb += c["foam"] * (where * lip(d, 0.16) * (0.65 + 0.35 * st["push"]) * alive * (1 - 0.5 * night))[:, None]

    # --- the chorus: a hollow wave rolls through ---------------------------------------
    if storm > 0.02:
        st["roll"] += beats * way
        seas = (1, -1) if dusk > 0.5 else (1,)
        shells = []
        for side in seas:
            # The barrel lies along the shore and crosses in a swell. Inside it's empty.
            middle = -1.5 + 3.0 * (st["tide"] % SWELL) / SWELL
            du, dy = side * u - middle, g.y + 0.15 + 0.2 * np.cos(TAU * st["tide"] / SWELL)
            r = 0.80 + 0.10 * st["push"]
            shell = skin(np.hypot(du, dy) - r, 0.30 if len(seas) == 1 else 0.20)
            on = np.flatnonzero(shell)
            curl = np.ones(f.cube.n, np.float32)  # the lip pitches over once a bar
            curl[on] = (np.arctan2(dy[on], du[on]) / TAU + side * st["roll"] / 4) % 1.0
            thrown = np.clip(1 - curl / 0.45, 0, 1)
            shells.append(shell)
            body = c["lagoon"] if side > 0 else c["coral"]
            rgb += body * (shell * (0.12 + 1.0 * thrown) * storm)[:, None]
            rgb += c["foam"] * (shell * (curl < 0.07) * 0.8 * storm)[:, None]
        if len(shells) == 2:  # two seas burn where they cross
            rgb += c["coral"] * (np.minimum(*shells) * 1.2 * storm)[:, None]

    # --- the set wave that brings the chorus in ------------------------------------------
    since = st["wave"]
    if since < 10:
        two = st["waves"] % 2 == 0
        run = 1.4 - np.abs(u) if two else u + 1.4  # the second comes from both corners to the middle
        length = 1.55 if two else 2.9
        head = length * min(1.0, (0.45 if two else 0.30) + since / 4)
        rgb *= min(1.0, 0.1 + (since / 6) ** 2)
        for i in range(4):  # lines of lace behind the lip, let go one by one
            line = head - i * 0.42 * (0.6 if two else 1) - 0.10 * max(0.0, since - 2.6) * (i + 1)
            fade = np.clip(1 - max(0.0, since - 3 - (3 - i)) / 2, 0, 1)
            d = run + 0.6 * cusps + (0.30 if two else 0.45) * (g.y + 1) - line
            tone = c["foam"] if i == 0 else c["coral"] if two and i % 2 else c["lagoon"]
            rgb += tone * (lip(d, 0.22 if i else 0.30) * fade * (1.25 - 0.1 * i))[:, None]
        np.maximum(wet, (run < head) * (0.36 if two else 0.5), out=wet)

    # --- no beat: black water, and sparks that the voice wakes ----------------------------
    walk = st["walkers"]
    walk.move(way * beats * (0.10 + 0.25 * h.level))
    st["spark"] *= np.exp(-beats / 2.5)
    if h.note or ear.beat or ear.snap:
        st["spark"][st["next"]] = 1.0
        st["next"] = (st["next"] + 1) % 7
    if night > 0.02:
        spots = walk.light(0.42 * f.size)
        rgb += c["plankton"] * ((spots @ (0.35 + st["spark"]).astype(np.float32)) * 1.6 * night * alive)[:, None]

    rgb *= 1 - 0.45 * h.shine * (since > 6)

    # --- the voice: each note throws a thread of lace up the sand --------------------------
    if h.note:
        st["notes"] = st["notes"][-4:] + [[0.0, float(np.clip(h.pitch, 0, 1)), len(st["notes"]) + st["next"]]]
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
        elif storm > 0.5:
            space, d = True, u + scallop + 0.55 * g.y * (1 if n % 2 else -1) - thrown
        else:
            space, d = ~roof if act > 1 else floor, u + scallop + 0.3 * (g.y + 1) - thrown
        glow = np.exp(-age / 0.9) * (0.7 + 0.6 * h.level * newest)
        tone = c["foam"] * (1 - 0.6 * night) + c["plankton"] * 0.6 * night
        rgb += tone * (lip(d, 0.30 * f.size) * space * glow * 1.35 * k["voice"] * alive)[:, None]
    f.light("wave", c["foam"], 0.2 + 0.8 * reach(st["tide"]))
