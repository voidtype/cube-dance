"""Battle ropes. Two heavy ropes, one tar black with a white edge and one hazard yellow, are whipped from the middle of
the top front rail. Each beat a fat hump races out along the top, down a front post and away over the floor to the back,
left, right, left, right, and cold sweat flies off every snare and spatters the floor in front. The harder the track
goes, the shorter and wilder the humps. In the break the ropes hang thin and dim with small slow
humps in them, and the longer it lasts the taller, brighter and further those get, until a riser takes up the slack and
both ropes shiver from the hands down. The drop is both hands at once: a huge double wave that climbs the back posts and cracks over the roof, back to the hands that threw it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - I Go Hard, I Go Home (Club Mix)", "artist": "", "bpm": 131.0, "seconds": 416}
SWATCHES = {"white": "#f4f6ff", "tar": "#1a2a5a", "hazard": "#ffd400", "burn": "#ff2a00", "sweat": "#38d8ff"}
LIFT = 4.0    # how late in a break the humps do most of their growing
END = 11.7   # metres of rope: top rail, front post, floor, back post, roof


def put(rgb, lights, where, tint, power=1.0, fresh=False):
    """Light some of ``lights``. ``fresh`` blacks them out first, for a hard edge."""
    i = lights[where]
    if fresh:
        rgb[i] = tint * np.asarray(power, np.float32)
    else:
        rgb[i] += tint * np.asarray(power, np.float32)


def setup(cube):
    x, y, z = np.array(cube.xyz, np.float32).T
    rail, side = np.abs(x) < 0.96, np.abs(z) < 1.0
    front = z > 0.98
    rope = np.where(rail, np.abs(x), 2.6 - y)                                       # top front rail and front posts
    rope = np.where(side, np.where(y < 0, 5.2 - z, 10.4 + z), rope)                 # floor, then roof
    rope = np.where(~front & ~side, np.where(rail, np.where(y > 0, 10.4 - np.abs(x), 5.2 + np.abs(x)), 7.8 + y), rope)
    mat = front & rail & (y < 0)                                                    # the floor in front of the hands
    rope = np.where(mat, -9.0, rope).astype(np.float32)
    hand = [np.flatnonzero(((x > 0) == bool(k)) & (rope > -1)) for k in (0, 1)]
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": Place(cube), "hand": hand, "rope": [rope[i] for i in hand],
            "mat": np.flatnonzero(mat), "mat_x": x[mat],
            "humps": [], "sweat": [], "n": 0, "half": 9.0, "work": 0.7, "slide": 0.0, "crack": 0.0, "slow": 0.0, "heard": 0.0, "slam": 999.0, "land": 0.0, "hiss": 0.0, "usual": 0.0, "shake": 0.0,
            "rest": 0.0, "tick": 0.0, "jerk": [0.0, 0.0], "rng": cube.rng}


def render(f, rgb):
    m, c, h = f.state, f.colour, f.state["hero"]
    s = m["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        m["humps"].clear(), m["sweat"].clear()
        m.update(slow=0.0, heard=0.0, slam=999.0, land=0.0, hiss=0.0, usual=0.0, shake=0.0, rest=0.0)
    alive, go = min(1.0, 3 * f.energy), s.drive
    # How hard the track is going, next to its loudest so far
    full = getattr(ear, "_full", 0.0)
    hard = np.clip((getattr(ear, "_loud", 0.0) / full - 0.62) / 0.28, 0, 1) if full > 1e-3 else 0.5
    m["work"] += (hard - m["work"]) * (1 - np.exp(-beats / 4))
    work = m["work"] * go

    # The drop: the score's own, or the sound jumping well above the last few bars
    loud = getattr(ear, "_loud", 0.0)
    m["heard"] += beats
    m["slam"] = min(999.0, m["slam"] + beats)
    jump = ear.beat and m["heard"] > 24 and loud > 1.3 * m["slow"] and loud > 0.55 * full and m["slam"] > 48
    m["slow"] += (loud - m["slow"]) * (1 - np.exp(-beats / (2 if m["heard"] < 8 else 12)))
    now = (s.drop or jump) and m["slam"] > 16
    if now:
        m["slam"], m["land"] = 0.0, 1.0
    slam = m["slam"] < 24
    m["land"] *= np.exp(-beats / 3)

    # How long the ropes have hung slack: 32 bars from next to nothing to as much as slack ropes can do
    slack = 1 - np.clip((go - 0.2) / 0.3, 0, 1)
    m["rest"] = 0.0 if now else max(0.0, m["rest"] + beats * (1 if go < 0.4 else -6))
    grow = min(1.0, m["rest"] / 128)
    lift = grow**LIFT
    dim = 1 - slack * (1 - 0.45 - 0.05 * lift)
    was_tick = m["tick"]
    m["tick"] = max(was_tick, was_tick + beats + 0.08 * ((f.audio.beat - was_tick + 0.5) % 1.0 - 0.5) * (beats > 0))

    # --- whip. A hump is [side, metres along, length, speed in metres a beat, how far it gets, how bright]
    far = END if slam or s.storm > 0.6 and work > 0.6 else 6.6
    long, fast = 1.25 - 0.35 * work, 3.0 + 1.5 * work
    if now:
        m["humps"] = [[k, 0.6, 4.2, 3.6, END + 3, 1.0] for k in (0, 1)]
        m["n"], m["half"] = 0, 9.0
    elif ear.beat:
        m["n"] += 1
        m["half"] = 0.0
        if go > 0.4:
            both = slam and m["n"] % 2 == 0 or work > 0.6 and m["n"] % 2 == 0
            for k in (0, 1) if both else (m["n"] % 2,):
                m["humps"].append([k, 0.0, 3.0 if slam and both else long, fast, far, 1.0])
    if go <= 0.4 and m["slam"] > 8 and int(m["tick"]) > int(was_tick):  # slack: a slow heave, left, right
        m["humps"].append([int(m["tick"]) % 2, 0.0, 0.55 + 1.2 * lift, 1.3, 2.6 + 3.2 * grow, 0.36 + 0.24 * lift])
    was, m["half"] = m["half"], m["half"] + beats
    if was < 0.5 <= m["half"] < 0.9 and work > 0.45:  # going hard: the other hand on the off-beat
        m["humps"].append([1 - m["n"] % 2, 0.0, 0.55, fast, far, 1.0])
    for one in m["humps"]:
        one[1] += beats * one[3]
    m["humps"] = [one for one in m["humps"] if one[1] - one[2] < one[4]][-14:]

    # --- the ropes themselves: twisted strands, drawn tight by the work
    m["slide"] += beats * (0.15 + 1.2 * go)
    m["jerk"] = [j * np.exp(-beats / 0.4) for j in m["jerk"]]
    if ear.snap and go < 0.4:
        m["jerk"][int(m["rng"].integers(2))] = 1.0
    body = (0.24 + 0.16 * ear.rumble) * alive * dim
    thin = 0.22 - 0.13 * slack * (1 - lift)
    for k in (0, 1):
        rope, hand = m["rope"][k], m["hand"][k]
        lay = (rope * 1.6 - m["slide"]) % 1.0
        reach = rope < (END if far > 7 else 6.6)
        put(rgb, hand, reach & (lay < thin), c["hazard" if k else "tar"], np.where(rope[reach & (lay < thin)] < 4.0, 1.0, 0.35)[:, None] * body * (1.0 if k else 1.6))
        if not k:
            put(rgb, hand, reach & (lay > 0.24) & (lay < 0.32) & (rope < 4.0), c["white"], 0.45 * alive * dim)
        j = m["jerk"][k]
        if j > 0.02:
            put(rgb, hand, np.abs(rope - 2.6 - 1.2 * (1 - j)) < 0.35, c["hazard" if k else "white"], 0.8 * j * alive * dim)

    # --- in the break, a riser: the hands take up the slack and both ropes shiver, faster and faster, before the drop
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64 and f.dt > 0:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        top = float(np.sqrt(np.square(np.diff(mono, 2)).mean()))             # only what's high up
        m["hiss"] += (top - m["hiss"]) * (1 - np.exp(-beats / 0.7))
        m["usual"] += (m["hiss"] - m["usual"]) * (1 - np.exp(-beats / (4 if m["heard"] < 12 else 28)))
    rising = np.clip(2.5 * (m["hiss"] / max(m["usual"], 1e-4) - 1.12), 0, 1) if go < 0.5 and not slam else 0.0
    m["shake"] += (rising - m["shake"]) * (1 - np.exp(-beats / (0.3 if go < 0.5 else 0.1)))
    if m["shake"] > 0.04:
        for k in (0, 1):
            rope, hand = m["rope"][k], m["hand"][k]
            shiver = (rope * 2.2 - m["slide"] * 6) % 1.0 < 0.30 + 0.25 * m["shake"]
            put(rgb, hand, shiver & (rope < 4.0 * m["shake"]), c["hazard" if k else "white"], (0.10 + 0.25 * lift + 0.40 * (1 - slack)) * m["shake"] * alive)

    # --- the humps, white-hot at the crest with the rope's own colour behind
    glow = (0.75 + 0.35 * h.level) * alive
    for k, at, size, _, stop, power in m["humps"]:
        rope, hand = m["rope"][k], m["hand"][k]
        back = at - rope
        on = (back > 0) & (back < size) & (rope < stop)
        crest = back < 0.22 + 0.10 * size
        put(rgb, hand, on, c["white"], 0.0, fresh=True)
        put(rgb, hand, on & crest, c["white"], 1.1 * alive * power)
        if k:
            put(rgb, hand, on & ~crest, c["hazard"], glow * power)
        else:
            put(rgb, hand, on & ~crest & (back % 0.36 < 0.24), c["white"], 0.85 * glow * power)

    # --- the mat: each hump that comes down the post lands on it
    mx, mat = m["mat_x"], m["mat"]
    for k, at, size, _, _, power in m["humps"]:
        gone = at - 3.9
        if 0 < gone < 2.4:
            way = 1.3 - mx * (1 if k else -1)     # metres in from that corner
            hit = np.abs(way - gone * 0.55) < 0.16 + 0.12 * size
            put(rgb, mat, hit, c["burn"], (1 - gone / 2.4) * 1.2 * alive * power)

    if m["land"] > 0.03:                          # both hands down: the whole mat glows, and shakes
        put(rgb, mat, (np.abs(mx) * 3 + m["slam"]) % 1.0 < 0.35 + 0.6 * m["land"], c["burn"], 1.1 * m["land"])
        for k in (0, 1):
            put(rgb, m["hand"][k], np.abs(m["rope"][k] - 2.6) < 1.3 * m["land"], c["hazard" if k else "white"], 0.5 * m["land"])

    # --- sweat, off the crests. [across, height, sideways, up]
    if ear.snap and go > 0.4:
        for one in m["humps"][-2:]:
            for _ in range(5 if slam else 3):
                a, b, d = m["rng"].random(3)
                m["sweat"].append([one[0], min(one[1], 3.4) + 0.3 * a, 3.5 + 4.5 * b, 0.0, 0.05 + 0.05 * d])
    for drop in m["sweat"]:
        drop[1] += beats * drop[2]
        drop[3] += beats
    m["sweat"] = [d for d in m["sweat"] if d[3] < 1.3][-20:]
    for k, at, _, age, size in m["sweat"]:
        if at < 3.9:
            put(rgb, m["hand"][k], np.abs(m["rope"][k] - at) < size, c["sweat"], alive, fresh=True)
        else:
            put(rgb, mat, np.abs(1.3 - mx * (1 if k else -1) - (at - 3.9)) < size, c["sweat"], alive, fresh=True)

    # --- the crack, when the big wave gets all the way round to the hands
    if any(size > 2 and at > END - 0.3 and at - beats * v <= END - 0.3 for _, at, size, v, _, _ in m["humps"]):
        m["crack"] = 1.0
    if m["crack"] > 0.02:
        for k in (0, 1):
            put(rgb, m["hand"][k], np.abs(m["rope"][k] - 2.6 * (1 - m["crack"])) < 0.25, c["burn"], 1.2 * m["crack"])
        m["crack"] *= np.exp(-beats / 0.6)
    rgb *= max(s.light, 0.0)
