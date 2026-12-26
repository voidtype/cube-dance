"""The room below a stage, looking up. The top square is planks, almost black, and every stamp on them knocks a
thin blade of dusty yellow light down through one crack: slanted sheets that cut across the black props and slowly
swing as the lamps above move about.

Intro: one crack, one blade, then more feet. Breakdown: a single blade swings through drifting dust while the trap
in the corner is wound up, a notch a beat. Drop: the square lift shoots up its corner in one beat, the boards burst
into limelight and a grubby orange imp is fired out; from then on it leaps about the roof with each note, every
landing cracking the boards. Second drop: the furnace is open. The floor is a red grate, the blades come up from
below and the imp is chased down the props. Third: two traps in opposite corners, two imps, all in green limelight.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Underground", "artist": "Opiuo/Ashez", "bpm": 180.0, "seconds": 282}
SWATCHES = {"dust": "#ffb832", "wood": "#5a2408", "imp": "#ff4a05", "eye": "#ffe08a", "lime": "#74ff4a", "grate": "#e01204"}
CRACKS = np.array([-0.62, -0.22, 0.20, 0.60])
SPOTS = 12  # where an imp can land: corners and rail middles of the roof, then half way down each prop


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    roof = y > 0.8
    seams = np.abs(x[:, None] - CRACKS.astype(np.float32))
    ring = [(-1, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 0), (1, 1, -1), (0, 1, -1), (-1, 1, -1), (-1, 1, 0)]
    down = [(-1, -0.1, 1), (1, -0.1, 1), (1, -0.1, -1), (-1, -0.1, -1)]
    return {"hero": Hero("stab", 300, 1200), "score": Score(), "at": at, "x": x, "y": y, "z": z, "roof": roof,
            "plank": np.searchsorted(CRACKS, x), "seam": (seams.min(axis=1) < 0.028) & roof & (np.abs(z) > 0.8),
            "rough": (0.10 * np.sin(at.lane * 71) + 0.08 * (at.grain - 0.5)).astype(np.float32),
            "spots": np.array(ring + down, np.float32), "rng": cube.rng,
            "blade": np.zeros(4), "fell": np.full(4, 9.0), "swing": 0.0, "crack": 0, "stamp": np.zeros(5),
            "lift": 99.0, "corner": 2, "notch": 0.0, "dust": 0.0, "floor": 0.0, "act": 0,
            "imp": np.array([2, 6]), "was": np.array([2, 6]), "leap": np.array([9.0, 9.0]), "hot": np.zeros(2), "beat": 0, "burn": np.zeros(cube.n, np.float32)}


def stamp(st, plank, force=1.0):
    st["stamp"][plank] = force
    k = int(np.clip(plank - (st["crack"] % 2), 0, 3))
    st["crack"] += 1
    st["blade"][k], st["fell"][k] = force, 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    x, y, z, roof = st["x"], st["y"], st["z"], st["roof"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["blade"][:] = 0
        st["leap"][:] = 9
        st["lift"] = 99.0
    alive = min(1.0, 3 * f.energy)
    far = (f.track.progress if f.track else None) or 0
    if s.drop:
        st["act"] = max(s.drops, 1 + (far > 0.3) + (far > 0.55))
        st["act"] = (st["act"] - 1) % 3 + 1
        st["lift"], st["corner"] = 0.0, 2
    act = st["act"] if s.drops else 0
    loose = act > 0 and s.storm > 0.35 and s.since >= 0.9  # an imp is out
    imps = 2 if act == 3 else 1
    furnace = act == 2 and s.storm > 0.35
    st["floor"] += (furnace - st["floor"]) * (1 - np.exp(-beats / (0.5 if furnace else 3)))
    lamp = c["lime"] if act == 3 else c["grate"] * 0.35 + c["imp"] * 0.65 if furnace else c["dust"]

    # --- feet on the boards
    if ear.beat:
        st["beat"] += 1
        n = st["beat"]
        if s.drive > 0.4 and alive > 0.3:
            step = (2, 0, 3, 1, 4, 2, 0, 4)[n % 8]
            if loose or s.opened >= 32 or n % 2 == 0:
                stamp(st, step if s.opened >= 16 or loose else 2)
            if loose and s.scene % 2 == 1:
                stamp(st, 4 - step, 0.8)  # the crowd joins in
        elif n % 8 == 0:
            stamp(st, 1, 0.7)
        if s.togo < 32:
            st["notch"] = min(1.0, st["notch"] + 1 / 30)
        if loose and s.since > 30 and n % 32 == 0:  # the trap goes again, one corner on
            st["lift"], st["corner"] = 0.0, (st["corner"] + 2) % 8
    if s.togo > 40 or s.since < 2:
        st["notch"] = 0.0
    st["blade"] *= np.exp(-beats / (2.2 if s.drive > 0.4 else 5.0))
    st["stamp"] *= np.exp(-beats / 0.5)
    st["fell"] += beats
    st["swing"] += beats / 24
    st["dust"] = (st["dust"] + beats / 24) % 1.0

    # --- boards: thin slits of light, and the plank that was hit
    rgb += (roof * (0.10 + 0.55 * st["stamp"][st["plank"]]))[:, None] * (c["wood"] * 0.4 + c["imp"] * 0.6 if loose else c["wood"]) * alive
    light = st["seam"] * np.float32(0.35 + 0.65 * min(1, st["stamp"].max()))

    # --- blades of light through the cracks
    from_y = -y if furnace else y  # the furnace shines upwards
    drop_y = 1 - from_y
    for k in range(4):
        force = st["blade"][k]
        if force < 0.05:
            continue
        lean = 1.15 * np.sin(TAU * (st["swing"] + k * 0.19))
        turn = 0.45 * np.cos(TAU * (st["swing"] * 0.7 + k * 0.31))
        gap = np.abs(x - np.float32(CRACKS[k]) - (np.float32(lean) + np.float32(turn) * z) * drop_y)
        reach = min(2.2, st["fell"][k] * 4)  # it falls to the floor in half a beat
        wide = 0.05 + 0.08 * drop_y
        shine = (gap < wide) & (drop_y < reach) & (drop_y > 0.1)
        light = np.maximum(light, shine * np.float32(force))
        if s.drive < 0.4 and s.storm < 0.4:  # dust hanging in the light
            mote = ((st["at"].grain * 9 + st["dust"] + 0.3 * y) % 1.0 < 0.10) & (gap < 0.5) & ~roof
            light = np.maximum(light, mote * np.float32(force * 0.7))
    rgb += light[:, None] * lamp * alive

    # --- a prop creaks: a splinter of light in one of them
    if ear.crack > 0.1 and s.storm < 0.4:
        q = st["beat"] % 4
        prop = (x * (1, 1, -1, -1)[q] > 0.8) & (z * (1, -1, -1, 1)[q] > 0.8)
        rgb += (prop & (np.abs((y * 2.3 + st["beat"] * 0.37) % 1.0 - 0.5) < 0.05))[:, None] * c["wood"] * (1.4 * ear.crack * alive)

    # --- the furnace below: a red grate
    if st["floor"] > 0.02:
        bars = (y < -0.8) & (((x + z) * 3.2 + 0.25 * s.ear.beats) % 1.0 < 0.5)
        rgb += (bars * st["floor"] * (0.30 + 0.45 * ear.thump))[:, None] * c["grate"] * alive

    # --- the trap: a square platform in one corner, on a steel ram
    st["lift"] += beats
    going = st["lift"] < 8
    if going or st["notch"] > 0:
        t = st["lift"]
        if going:
            high = -1 + 2.05 * min(1.0, t / 0.9) ** 1.6 if t < 4 else 1 - 2.1 * (t - 4) / 4
            power = 1.0
        else:
            high, power = -1 + 0.8 * st["notch"], 0.6
        for k in range(imps):
            cx, _, cz = st["spots"][(st["corner"] + 4 * k) % 8]
            shaft = np.maximum(np.abs(x - cx), np.abs(z - cz)) < 0.62
            plate = shaft & (np.abs(y - high) < 0.075)
            ram = shaft & (y < high) & ((y * 5 - high * 5) % 1.0 < 0.55)
            rgb += (plate * 1.0 + ram * 0.45)[:, None] * c["eye"] * (power * alive)
            if going and 0.8 < t < 4:  # the boards burst: light runs out from the hole along the roof
                run = np.abs(x - cx) + np.abs(z - cz)
                burst = roof & (run < 3.2 * (t - 0.8) ** 0.6) & (run > 1.5 * (t - 0.8)) & ((run * 4) % 1.0 < 0.6)
                rgb += (burst * np.exp(-(t - 0.8) / 1.2))[:, None] * c["lime"]
    rgb *= s.light

    # --- the imp
    st["leap"] += beats
    if s.drop:
        st["imp"][:] = st["was"][:] = 2, 6
        st["hot"][:] = 0
        st["burn"][:] = 0
    if loose:
        for k in range(imps):
            if h.note and st["leap"][k] > 0.4 or st["leap"][k] > 4:
                st["was"][k] = st["imp"][k]
                here = st["imp"][k]
                low = (furnace or s.scene % 4 == 2) and here < 8 and st["rng"].random() < 0.6
                if here >= 8:
                    there = 2 * (here - 8)  # back up its prop
                elif low and here % 2 == 0:
                    there = 8 + here // 2
                else:
                    there = (here + (1, 2, 3, -2)[st["rng"].integers(0, 4)] * (1 - 2 * k)) % 8
                st["imp"][k], st["leap"][k] = there, 0.0
                stamp(st, int(np.clip(round((st["spots"][there][0] + 1) * 2), 0, 4)), 0.9)
            st["hot"][k] += (1 - st["hot"][k]) * (1 - np.exp(-beats / 0.15))
    else:
        st["hot"] *= np.exp(-beats / 1.5)
    # the boards smoulder where it has just been
    st["burn"] *= np.float32(np.exp(-beats / 0.7))
    if loose or st["hot"].max() > 0.03:
        rgb += (st["burn"] * (0.5 * s.hero_light))[:, None] * c["grate"]
    for k in range(imps):
        if st["hot"][k] < 0.03:
            continue
        go = min(1.0, st["leap"][k] / 0.35)
        go = go * go * (3 - 2 * go)
        a, b = st["spots"][st["was"][k]], st["spots"][st["imp"][k]]
        px, py, pz = (a + (b - a) * np.float32(go)).astype(np.float32)
        squash = 0.10 * np.exp(-st["leap"][k] / 0.5) if go >= 1 else 0.0
        gap = np.sqrt((x - px) ** 2 + ((y - py) * np.float32(1 + 3 * squash)) ** 2 + (z - pz) ** 2) + st["rough"]
        size = 0.58 + 1.6 * squash
        glare = st["hot"][k] * s.hero_light * (0.8 + 0.2 * h.level)
        flesh = np.clip((size - gap) / 0.05, 0, 1)
        core = np.clip((0.22 - gap) / 0.05, 0, 1)
        st["burn"] = np.maximum(st["burn"], flesh * np.float32(st["hot"][k]))
        rgb *= (1 - 0.9 * flesh * st["hot"][k])[:, None]  # it stands in front of the light
        rgb += (flesh * (1 - core) * glare)[:, None] * c["imp"] + (core * glare)[:, None] * c["eye"]
    np.minimum(rgb, 1.0, out=rgb)
