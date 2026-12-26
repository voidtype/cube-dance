"""The spiked ceiling in a tomb. A slab of dirty bronze with a row of long pale points hangs under the roof of the
frame, and torches burn along the floor. With every squelch of the bassline it grinds one notch lower on the posts and a
gear slips, so it sags at one corner and then at another, and the notches it has passed stay scratched on the posts.
The torchlight is squeezed into a strip. A hair above the floor it sticks, and shivers.

The drop kicks out the last cog: the slab bounces on its own points, up and down with the beat, and every landing
bites the torchlight and throws it up the posts as a ring of sparks. Then it rolls round on its corners like a coin that
won't lie down. In the end the floor has grown points of its own, and the two rows snap shut at the waist on
every squelch. Every other drop starts with those jaws."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dooms Night (Timo Mass RMX)", "artist": "Azzido Da Bass", "bpm": 131.98, "seconds": 377}
SWATCHES = {"bronze": "#a86f16", "point": "#a8ffd8", "torch": "#ff3a00", "spark": "#ffc04a", "scratch": "#2b7f66"}
LONG = 0.46  # metres from the slab to the end of a point
THICK = 0.24
ROOF, STUCK = 1.02, -0.80  # how high the underside of the slab can be
CORNERS = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]], float)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    x, y, z = xyz.T
    flat = np.abs(x) >= np.abs(z)
    along = np.where(flat, z, x)
    rail = np.abs(along) < 0.93
    # a saw-tooth round the frame: 0 between two points, 1 on the tip. The strips of a post each get their own length.
    tooth = 1 - np.abs(((along + 1.35) / 0.45) % 1 - 0.5) * 2
    lengths = np.where((np.abs(x) > 1.15) == (np.abs(z) > 1.15), 1.0, 0.45)
    tooth = np.where(rail, tooth, lengths).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x / 1.35, "y": y, "z": z / 1.35,
            "tooth": tooth * LONG, "post": np.asarray(cube.posts) | (np.asarray(cube.corners)),
            "along": along, "notch": np.abs((y + 1.35) / 0.17 % 1 - 0.5) < 0.13,
            "high": ROOF, "want": ROOF, "tilt": np.zeros(2), "lean": np.zeros(2), "slips": 0, "wait": 9.0,
            "jolt": 0.0, "bite": 0.0, "stuck": 0.0, "winch": False, "top": ROOF, "clock": 0.0, "sparks": 9.0,
            "gape": 0.62, "side": 0}


def ramp(v):
    return np.clip(v, 0, 1)


def to(now, goal, beats, slow):
    return now + (goal - now) * (1 - np.exp(-beats / slow))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["high"] = st["want"] = st["top"] = ROOF
        st["winch"], st["stuck"], st["sparks"] = False, 0.0, 9.0
    st["clock"] += beats
    st["wait"] += beats
    st["sparks"] += beats
    st["jolt"] *= np.exp(-beats / 0.4)
    st["bite"] *= np.exp(-beats / 0.35)
    loose = s.storm > 0.6 and s.drops > 0
    scene = (s.scene + 2 * ((s.drops - 1) % 2)) % 3 if loose else -1
    squelch = h.note and st["wait"] > 0.45
    if squelch:
        st["wait"], st["jolt"] = 0.0, 1.0
        st["slips"] += 1

    was = st["high"]
    if scene < 0:
        # --- a notch for every squelch, sagging at the corner whose gear slipped
        if st["winch"]:  # it came to nothing: wound back up
            st["want"] = min(ROOF, st["want"] + 0.35 * beats)
            st["winch"] = st["want"] < ROOF
        elif squelch and st["want"] > STUCK:
            st["want"] = max(STUCK, st["want"] - 0.055)
        st["stuck"] = st["stuck"] + beats if st["want"] <= STUCK else 0.0
        if st["stuck"] > 40 and s.togo > 32:
            st["winch"] = True
        if squelch:
            sag = 0.24 * ramp((st["want"] - STUCK) / 0.4 + 0.15)
            st["lean"] = CORNERS[st["slips"] % 4] * sag
        st["high"] = to(st["high"], st["want"], beats, 0.10)
        shiver = 0.025 * np.sin(38 * st["clock"]) * (st["stuck"] > 0) * (0.3 + st["jolt"])
        st["tilt"] = to(st["tilt"], st["lean"], beats, 0.16)
        high, tilt = st["high"] + shiver, st["tilt"]
        st["top"] = max(st["top"], high)
    else:
        st["want"], st["stuck"], st["winch"] = ROOF, 0.0, False
        if scene == 0:  # bouncing on its points, landing on every second beat
            p = s.since % 2 / 2
            high = STUCK - 0.08 + 1.75 * 4 * p * (1 - p) * (1.0 if (s.since // 2) % 4 != 3 else 0.6)
            tilt = CORNERS[int(s.since // 2) % 4] * 0.22 * np.sin(np.pi * p) ** 0.7
            if s.since % 2 < beats:
                st["bite"], st["sparks"] = 1.0, 0.0
        elif scene == 1:  # rolling round on its corners
            a = np.pi / 2 * s.since * (1 if s.scene < 3 else -1)
            high, tilt = -0.05 + 0.10 * ear.thump, np.array([np.cos(a), np.sin(a)]) * 0.62
            if ear.beat:
                st["bite"] = 1.0
        else:  # jaws
            if squelch or ear.beat and h.since > 1.2 * s.span:
                st["gape"], st["bite"], st["sparks"] = 0.0, 1.0, 0.0
                st["side"] += 1
            st["gape"] = to(st["gape"], 0.72, beats, 0.45)
            high, tilt = LONG * 0.55 + st["gape"], CORNERS[st["side"] % 4] * 0.12
        st["high"], st["tilt"] = float(high), np.array(tilt, float)
        st["top"] = ROOF
    if scene < 0 and was - st["high"] > 0.5:
        st["sparks"] = 9.0

    # --- how far every light is above the underside of the slab
    sway = st["x"] * float(tilt[0]) + st["z"] * float(tilt[1])
    d = y - float(high) - sway
    thick = THICK if scene < 0 else 0.36  # loose, it shows its whole weight
    slab = ramp(d * 40) * ramp((thick - d) * 40)
    points = ramp(-d * 40) * ramp((d + st["tooth"]) * 40)
    tips = points * ramp((0.13 - d - st["tooth"]) * 40)
    free = d + st["tooth"] < -0.02  # still open air under the points

    # --- the torches: flames along the floor, never higher than the points let them be
    flame = 0.5 + 0.28 * np.sin(5.3 * st["along"] + 2.1 * st["clock"]) + 0.22 * np.sin(11 * st["along"] - 3.4 * st["clock"])
    if scene == 2:
        low = -float(high) + sway
        e = low - y
        jaw = ramp(e * 40) * ramp((thick - e) * 40)
        teeth = ramp(-e * 40) * ramp((e + st["tooth"]) * 40)
        slab, points = np.maximum(slab, jaw), np.maximum(points, teeth)
        tips = np.maximum(tips, teeth * ramp((0.13 - e - st["tooth"]) * 40))
        heat = ramp((0.16 + 0.12 * st["bite"] - np.abs(y)) * 30) * st["bite"]
        rgb += heat[:, None] * c["spark"]
    else:
        reach = -1.12 + 0.62 * flame * (0.75 + 0.45 * ear.thump)
        room = ramp((float(high) + 1.3) / 1.6)
        fire = ramp((reach - y) * 14) * free * (flame > (0.64 if scene < 0 else 0.45))
        fire = fire * ((0.34 + 0.4 * (1 - room) + 0.2 * ear.thump) if scene < 0 else 0.7 + 0.3 * ear.thump)
        rgb += fire[:, None] * c["torch"]
    if st["sparks"] < 1.6 and scene == 0:  # the torchlight thrown up the posts
        ring = np.abs(y + 1.20 - 1.7 * st["sparks"])
        rgb += (ramp((0.17 - ring) * 30) * free * (1 - st["sparks"] / 1.7))[:, None] * c["spark"]
    if scene < 0:  # scratches where it has been
        rgb += (st["post"] * st["notch"] * (d > THICK + 0.05) * (y < 0.95) * 0.21)[:, None] * c["scratch"]
    rgb *= s.light

    # --- the slab and its points, brightest on the squelch
    hit = max(st["jolt"], st["bite"])
    loud = s.hero_light
    big = 0.32 if scene >= 0 else 0.0
    rgb += (slab * (0.50 + big + 0.45 * hit) * loud)[:, None] * c["bronze"]
    rgb += (points * (0.34 + big + 0.45 * hit) * loud)[:, None] * c["point"]
    rgb += (tips * (0.25 + 0.55 * hit) * loud)[:, None]
