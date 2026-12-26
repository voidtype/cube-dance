"""A line that always needs more line. One frost-white stroke lies along the bottom front edge, all else black.
Every snare kicks its middle up into a point, and each piece grows its own points: one, three, nine, twenty-seven.
When the weight lands it runs out of small and goes big: on the kick the jagged line rips up both front posts and
bites shut across the top, on the snare it comes back down from above in chemical lilac, and between hits it always
snaps flat to the plain stroke it began as, wanting another.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Do Coke", "artist": "Kill The Noise", "bpm": 107, "seconds": 226}
SWATCHES = {"frost": "#e4f2ff", "lilac": "#b030ff", "bruise": "#3a08b0"}


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    full = np.abs(cube.xyz).max()
    thick = 0.30
    ax, ay = np.abs(x), np.abs(y)
    floor, roof = y < -(full - thick) - 0.01, y > full - thick + 0.01
    upright = ~floor & ~roof & (ax > full - thick - 0.02)
    face = (z > full - thick - 0.02)
    back = (z < -(full - thick - 0.02))
    # How far the line has to travel to get here: along the floor, up both posts, then in along the top
    trip = np.where(floor, 0.0, np.where(upright, at.up, 1 + (1 - np.abs(at.x))))
    trip = np.where(floor & (ax > full - thick), 0.04, trip)
    # Along each side of the square, and how deep into the square from its outer edge
    along = np.where(upright, at.up, 0.5 + at.x / 2)
    deep = np.where(upright, full - ax, full - ay) / thick
    loop = np.where(upright | floor, np.where(x < 0, 0.67 * at.up, 2 - 0.67 * at.up), 1 + 0.33 * at.x)
    rail = ~face & ~back & ~(upright)
    row = 0.5 * (full - ax) / thick + 0.5 * (full - ay) / thick
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at,
            "trip": trip.astype(np.float32), "along": along.astype(np.float32), "deep": np.clip(deep, 0, 1).astype(np.float32),
            "loop": loop.astype(np.float32), "face": face, "back": back, "rail": rail, "jut": ((1 - at.z) / 2 + 0.16 * row).astype(np.float32),
            "floor": floor, "roof": roof, "mid": np.abs(at.x),
            "reach": 0.0, "fall": 0.0, "stab": 0.0, "size": 0, "grind": 0.0, "side": 1, "snares": 0}


def teeth(along, count, slide):
    """A row of points: 0 in the notches, 1 at the tips."""
    return 1 - np.abs(2 * ((along * count + slide) % 1.0) - 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(reach=0.0, fall=0.0, stab=0.0, size=0, snares=0)
    alive = min(1.0, 3 * f.energy)
    big = s.drops > 0 and s.drive > 0.5
    scene = (s.scene + (s.drops - 1)) % 4 if big else 0
    frost, lilac = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)

    if s.drop:
        st.update(reach=2.3, fall=0.0, stab=1.0, size=1, snares=0)
    if ear.snap:
        st["snares"] += 1
        st["size"] = st["snares"] % 4 if big else min(3, st["snares"] // 2 % 4)
        st["stab"] = 1.0
        if big:
            st["fall"] = 2.2
    if ear.kick:
        st["side"] = -st["side"]
        if s.drive > 0.4:
            st["reach"] = 2.3 if big else 0.6
    # It rips out at once, hangs there for a moment and then is snatched back
    st["reach"] = max(0.0, st["reach"] - beats * (1.2 + 1.8 * (st["reach"] < 2.0)))
    st["fall"] = max(0.0, st["fall"] - beats * (1.2 + 1.8 * (st["fall"] < 1.9)))
    st["stab"] *= np.exp(-beats / 0.8)
    st["grind"] += beats * (0.10 + 0.9 * h.level * s.drive) * st["side"]
    count = 3 ** st["size"]
    tooth = teeth(st["along"], count, 0.0 if count == 1 else st["grind"])
    small = teeth(st["along"], 27, -2 * st["grind"])

    # --- the plain stroke, always there, shrinking to its middle as a drop comes near
    length = np.clip((s.togo - 0.5) / 12, 0.33, 1.1) if s.togo < 13 else 1.1
    stroke = st["floor"] & st["face"] & (st["mid"] < length)
    frost += stroke * (st["deep"] < 0.35) * (0.8 if not big else 0.6)
    # its points stand up out of it on every snare, with tiny ones grinding along their backs
    spike = stroke * (st["deep"] > 0.35) * (tooth > 1.05 - 0.75 * max(st["stab"], 0.5 * h.level))
    lilac += spike * (0.35 + 0.65 * st["stab"]) * alive

    # --- in a breakdown it wants more: the line feels its way up the posts, one breath at a time
    if not big:
        want = 0.12 + 0.75 * h.level + 0.5 * ear.lift + 0.12 * min(4, st["snares"] // 4)
        climb = st["face"] & ~st["floor"] & (st["trip"] < want * (0.55 + 0.45 * tooth))
        lilac += climb * (0.30 + 0.5 * (small > 0.5)) * alive * min(1.0, s.togo / 4)

    # --- going big: the same tooth right round the front
    else:
        half = np.ones(g.n, np.float32)
        if scene == 2:  # one half at a time, always the other one next
            half = np.where(g.x * st["side"] > -0.1, 1.0, 0.12).astype(np.float32)
        copies = st["face"] * 1.0 + st["back"] * (0.75 if scene == 3 else 0.28)
        # wide at the foot and narrow at the tip, so every tooth is a step you can see from far away
        jag = tooth > 0.46 + 0.42 * st["deep"] - 0.16 * h.level
        trip = st["trip"]
        if scene == 1:  # one long run round the square, from the left, then from the right
            trip = st["loop"] if st["side"] > 0 else 2 - st["loop"]
        lit = trip + 0.30 * (1 - tooth) < st["reach"]
        frost += lit * jag * copies * half
        # the snare answers from the top down
        down = 2.0 - st["trip"]
        fell = (down + 0.30 * tooth < st["fall"]) & (tooth < 0.12 + 0.24 * st["deep"])
        lilac += fell * copies * (1.1 if scene != 2 else 1.1 * (1.12 - half))
        # what's left between hits is fine sharp dust, grinding along the edges with the bass
        lilac += (small > 0.62) * (st["deep"] < 0.35) * copies * h.level * 0.30
        # points shoot out of the picture, away from the crowd
        shot = max(st["reach"] / 2.3, 0.0) if scene in (1, 3) else 0.45 * h.level
        lilac += (st["rail"] & (st["jut"] < shot)) * (0.65 if scene in (1, 3) else 0.4)
        tip = st["rail"] & (np.abs(st["jut"] - shot) < 0.05)
        frost += tip * (0.9 if scene in (1, 3) else 0.4)

    lilac *= 1 - 0.85 * np.clip(frost, 0, 1)
    low = np.clip(lilac, 0, 0.5) * 0.3
    rgb += np.stack((frost, lilac, low), 1).astype(np.float32) @ np.stack((c["frost"], c["lilac"], c["bruise"]))
    # The stroke is the last thing to go before a drop
    dim = np.where(stroke, s.hero_light, s.light).astype(np.float32)
    rgb *= dim[:, None]
