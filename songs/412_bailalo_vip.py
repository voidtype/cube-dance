"""A bird of paradise dances for its life. The floor is littered with copper leaves; a bird that
is only a black oval with one turquoise slash hops from corner to corner and sweeps its stage
clean, its violet skirt flaring on every hit. When the singer calls, the slash burns and two
fine tail wires curl up the posts.

The drop snaps the oval open into a full ruff: a hard fan of violet feathers with turquoise tips
round a black face, cracking round the cube a quarter turn at a time. Each call runs out through
the feathers as a ring. Later a rival turns up on the far side, turning the other way, and the
second drop starts with both of them. While the drums play the whole clearing dances: kicks blow copper leaves
up the posts in a whirl, snares crack a violet ruffle out of the bird and right round the cube, and the bass
spreads its skirt over the floor.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
CROWD_TURN = 3  # its best side faces the crowd
SONG = {"title": "Bailalo VIP", "artist": "A-Cray & Zigi SC", "bpm": 174.96, "seconds": 207}
SWATCHES = {"slash": "#00ffd0", "violet": "#6a10ff", "plum": "#c0108a", "leaf": "#c8560c"}
FLOOR = (0, 1, 5, 4)  # the floor corners in the order they're walked


def front(corner):
    """The same corner once CROWD_TURN has gone round: everything here is written as the crowd sees it."""
    return 4 * (1 - (corner & 1)) + (corner & 2) + (corner >> 2)


def setup(cube):
    xyz = np.stack((cube.xyz[:, 2], cube.xyz[:, 1], -cube.xyz[:, 0]), 1).astype(np.float32)
    at = Place(cube)
    return {
        "hero": Hero("voice", 350, 1200), "score": Score(), "at": at,
        "p": xyz, "u": xyz / np.linalg.norm(xyz, axis=1, keepdims=True),
        "feet": np.asarray(cube.corner_xyz)[list(FLOOR)],
        "litter": (at.grain > 0.72) * (xyz[:, 1] < -0.95) * (0.35 + 0.65 * at.lane),
        "posts": np.flatnonzero(at.post | at.corner), "floor": np.flatnonzero(xyz[:, 1] < -0.95),
        "gusts": [], "cracks": [], "bass": 0.0, "whirl": 0.0,
        "swept": np.zeros(cube.n, np.float32),
        "here": 3, "there": 3, "hop": 1.0, "hops": 0, "open": 0.0, "speed": 0.0,
        "yaw": 0.0, "aim": 0.0, "call": 9.0, "flare": 0.0, "wires": 0.0, "rival": 0.0, "beat": 0,
    }


def facing(foot):
    return float(np.arctan2(foot[2], foot[0]))


def ruff(f, rgb, m, yaw, wide, power, s, lean):
    """The fan: everything within an angle of where the bird is looking, cut into feathers."""
    c, u, everything = f.colour, m["u"], rgb
    ahead = u[:, 0] * np.cos(yaw) + u[:, 2] * np.sin(yaw)
    on = np.flatnonzero(ahead > np.cos(min(3.1, 1.14 * wide + 0.05)))  # only what the fan can reach
    if not on.size:
        return
    u, ahead, rgb = u[on], ahead[on], rgb[on]
    side = u[:, 2] * np.cos(yaw) - u[:, 0] * np.sin(yaw)
    up = u[:, 1]
    away = np.arccos(np.clip(ahead, -1, 1)) / 1.0  # radians from the middle of the face
    rim = 1.14 * wide
    seen = np.clip((rim - away) * 30, 0, 1) * np.clip((away - 0.30) * 30, 0, 1)
    feather = (np.arctan2(up, side) / TAU * 16 + lean) % 1.0 < 0.66
    out = np.clip(away / max(rim, 0.05), 0, 1)
    tip = np.clip((out - 0.86) * 25, 0, 1)
    fan = seen * feather * power
    body = (0.48 + 0.42 * m["flare"]) * (1 - tip) * (0.35 + 0.65 * out)
    rgb += c["violet"] * (fan * body * 1.5)[:, None]
    rgb += c["plum"] * (fan * body * np.clip(1 - np.abs(out - 0.62) * 7, 0, 1))[:, None]
    rgb += c["slash"] * (np.maximum(fan, 0.55 * seen * power) * tip)[:, None]
    ring = np.clip(1.4 - np.abs(away - 0.3 - 1.5 * m["call"]) * 11, 0, 1) * seen
    rgb += (c["slash"] * 0.9 + 0.15) * (ring * power * np.clip(1.3 - 2 * m["call"], 0, 1))[:, None]
    face = (away < 0.30) * (np.abs(up - 0.55 * side) < 0.085)
    rgb += (c["slash"] + 0.1) * (face * power * (0.55 + 0.6 * m["hero"].shine) * s.hero_light)[:, None]
    everything[on] = rgb


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, p, beats = s.ear, m["p"], dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        m.update(open=0.0, speed=0.0, call=9.0, hop=1.0, rival=0.0)
        m["swept"][:] = 0
        m["gusts"], m["cracks"] = [], []
    m["call"] = 0.0 if h.note else m["call"] + beats * 0.5
    m["flare"] = max(m["flare"] * np.exp(-beats / 0.45), ear.thump)

    # --- the hop: a quick jump on every other beat, side to side, then on to a new corner
    if ear.beat:
        m["beat"] += 1
        if m["beat"] % 2 == 0 and s.drive > 0.3 or m["beat"] % 8 == 0:
            m["hops"] += 1
            # Side to side along the front for the crowd, and once in eight hops all the way round
            way = -1 if m["hops"] % 8 < 5 and m["there"] == 2 else 1
            m["here"], m["there"], m["hop"] = m["there"], (m["there"] + way) % 4, 0.0
        if m["beat"] % 2 == 0:
            m["aim"] = TAU / 4 + (TAU / 8 if m["beat"] % 4 else -TAU / 8) if (s.scene + (s.drops > 1)) % 3 == 0 else m["aim"] + TAU / 4
    m["hop"] = min(1.0, m["hop"] + beats / 0.9)
    go = m["hop"] * m["hop"] * (3 - 2 * m["hop"])
    mid = m["feet"][m["here"]] * (1 - go) + m["feet"][m["there"]] * go
    mid = mid * np.array([0.98, 1, 0.98]) + np.array([0, 0.74 + 0.55 * np.sin(np.pi * go), 0])

    # --- the ruff springs open, overshoots and settles
    if s.drop:
        m["yaw"] = m["aim"] = TAU / 4  # straight at the crowd
        m["beat"] = 0
        m["open"], m["speed"] = 0.15, 14.0
        m["rival"] = 0.0
    # between the choruses it struts with the ruff half up, over whichever corner it's in
    full = s.storm > 0.62 and s.drops > 0
    want = 1.0 if full else 0.62 if s.drops and s.drive > 0.5 else 0.0
    step = min(dt, 0.03)
    m["speed"] += ((want - m["open"]) * 190 - m["speed"] * 15) * step
    m["open"] = float(np.clip(m["open"] + m["speed"] * step, 0, 1.25))
    fan = m["open"]
    scene = (s.scene + (s.drops > 1)) % 3
    if not full:
        turn = facing(m["feet"][m["there"]]) - m["yaw"]
        m["yaw"] += ((turn + np.pi) % TAU - np.pi) * (1 - np.exp(-beats / 0.3))
        m["aim"] = m["yaw"]
    elif scene == 1:  # one long pirouette in place of the quarter turns
        m["yaw"] += beats * TAU / 8
        m["aim"] = m["yaw"]
    else:
        m["yaw"] += (m["aim"] - m["yaw"]) * (1 - np.exp(-beats / 0.22))
    m["rival"] += ((scene != 0) * (s.drops > 0) - m["rival"]) * (1 - np.exp(-beats / 0.5))

    # --- the stage: leaves, and where they've been swept away
    gap = np.hypot(p[:, 0] - mid[0], p[:, 2] - mid[2])
    m["swept"] = np.maximum(m["swept"] * np.exp(-beats / 22), (gap < 0.85) * 1.0)
    leaves = m["litter"] * (1 - m["swept"]) * alive * (1 - 0.75 * min(1, fan))
    rgb += c["leaf"] * (leaves * (0.65 + 0.6 * ear.crack))[:, None]

    # --- the drums and the bass, for as long as they play, all of it out from under the bird
    go = s.drive * alive * (1.0 if full else 0.8)
    m["bass"] += (ear.rumble - m["bass"]) * (1 - np.exp(-beats / (0.06 if ear.rumble > m["bass"] else 0.25)))
    if go > 0.1:
        m["whirl"] += beats / 5
        k = m["floor"]
        spread = 0.45 + 2.1 * m["bass"]
        pleat = (gap[k] * 3.2 - 0.5 * m["whirl"]) % 1 < 0.55
        rgb[k] += (c["violet"] * 0.5 + c["plum"] * 0.7) * ((gap[k] < spread) * pleat * (0.35 + 0.55 * m["bass"]) * go)[:, None]
        if ear.kick:
            m["gusts"] = m["gusts"][-1:] + [0.0]
        if ear.snap:
            m["cracks"] = m["cracks"][-1:] + [[0.0, np.linalg.norm(p - mid.astype(np.float32), axis=1)]]
        k = m["posts"]
        leaf = (m["at"].around[k] * 2 + 0.42 * p[k, 1] - m["whirl"] + 0.12 * m["at"].lane[k]) % 0.5 < 0.30
        for a in m["gusts"]:
            behind = -1.3 + 2.7 * (1 - (1 - min(1.0, a / 1.6)) ** 2) - p[k, 1]
            lift = np.clip(behind * 12, 0, 1) * np.clip(1 - behind / 1.1, 0, 1) * np.clip((1.9 - a) * 2, 0, 1)
            rgb[k] += c["leaf"] * (lift * (0.13 + 1.3 * leaf) * go)[:, None]
        for a, far in m["cracks"]:
            behind = 0.7 + 2.6 * a - far
            frill = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.42, 0, 1) * np.clip(1.5 - a, 0, 1) * go
            hem = np.clip(1 - np.abs(behind - 0.07) * 14, 0, 1) * np.clip(1.5 - a, 0, 1) * go
            on = np.flatnonzero(frill + hem)
            rgb[on] += c["violet"] * (1.5 * frill[on])[:, None] + c["slash"] * (0.7 * hem[on])[:, None]
    m["gusts"] = [a + beats for a in m["gusts"] if a < 1.9]
    m["cracks"] = [[a + beats, far] for a, far in m["cracks"] if a < 1.5]

    # --- the bird: a black oval with one slash, a thin violet edge and a skirt
    small = float(np.clip(1.9 - 2.2 * fan, 0, 1)) * alive
    if small > 0.01:
        q = p - mid.astype(np.float32)
        egg = np.sqrt((q[:, 0] / 0.62) ** 2 + (q[:, 1] / 0.86) ** 2 + (q[:, 2] / 0.62) ** 2)
        look = facing(mid)
        along = q[:, 2] * np.cos(look) - q[:, 0] * np.sin(look)
        rgb *= (egg > 1.12)[:, None]
        rgb += c["violet"] * ((np.abs(egg - 1.06) < 0.07) * small * (0.8 + 0.4 * m["flare"]))[:, None]
        reach = 0.85 + 0.85 * m["flare"] * (0.4 + 0.6 * s.drive)
        skirt = (p[:, 1] < -1.05) * (gap > 0.5) * (gap < reach) * ((gap * 6.5) % 1 < 0.6)
        rgb += (c["violet"] * 0.5 + c["plum"] * 0.6) * (skirt * small)[:, None]

    # --- a breakdown: two tail wires curl up from the bird and over the roof
    m["wires"] += ((1 - s.drive) * (fan < 0.2) * alive - m["wires"]) * (1 - np.exp(-beats / 3))
    if m["wires"] > 0.02:
        foot = FLOOR[m["there"]]
        long = 0.25 + 1.6 * m["wires"] * (0.6 + 0.4 * h.level)
        for turn in (4, 1):
            for k, (a, b) in enumerate(((foot, foot ^ 2), (foot ^ 2, foot ^ 2 ^ turn))):
                idx, far = f.cube.route(front(a), front(b))
                far = far + k
                line = (far > 0.45) * (far < long) * 0.10 + np.clip(1 - np.abs(far - long) / 0.06, 0, 1)
                rgb[idx] += c["plum"] * (line * m["wires"] * (0.4 + 0.6 * h.shine))[:, None]

    if fan > 0.05:
        power = min(1.0, 1.4 * fan) * alive
        lean = 0.12 * np.sin(TAU * f.audio.beat) * m["flare"]
        ruff(f, rgb, m, m["yaw"], fan, power, s, lean)
        if m["rival"] > 0.03:
            other = np.pi - m["yaw"] if scene == 1 else m["yaw"] + np.pi
            ruff(f, rgb, m, other, 0.62 * m["rival"] * fan, power * 0.8, s, -lean)
    rgb *= s.light

    # --- the slash, last, so it's always the clearest thing
    if small > 0.01:
        cut = (egg < 1.0) * (np.abs(q[:, 1] - 0.10 - 0.55 * along) < 0.11)
        rgb += (c["slash"] + 0.12 * h.shine) * (cut * small * (0.55 + 0.65 * h.shine) * s.hero_light)[:, None]
