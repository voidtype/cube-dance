"""Je te veux: a passionflower tendril that wants the far post. A thin green corkscrew gropes out along the
frame from one foot, sways at its tip in slow waltz time, falls short, slips back and tries again another way
and longer. At the drop it catches hold and something answers: green winds up the two left posts at full height, violet
winds down the two right ones, and along the top beams the pair of them reach for each other and meet in the middle on
every downbeat, with a passionflower flash, over a floor lit in both colours. In the second drop the violet turns hot
magenta, they meet twice as often, and every eight bars they change sides."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Je Te Veux", "artist": "KillSonik", "bpm": 128, "seconds": 322}
SWATCHES = {"vine": "#1fd12e", "tip": "#d8ff4a", "trellis": "#6a4a20", "violet": "#7a18ff", "magenta": "#ff1290",
            "cream": "#fff0d8", "stamen": "#c8ff20"}

# Every way from the foot (corner 5) to the post it wants (corners 2 and 0)
WAYS = [(5, 7, 3, 2, 0), (5, 4, 6, 2, 0), (5, 7, 6, 2, 0), (5, 1, 3, 2, 0)]
GOALS = (1.45, 1.9, 2.35, 2.75)


def setup(cube):
    xyz = cube.xyz
    ways = []
    for way in WAYS:
        along, turn = np.full(cube.n, 99.0, np.float32), np.zeros(cube.n, np.float32)
        for leg, (a, b) in enumerate(zip(way, way[1:])):
            index, far = cube.route(a, b)
            new = along[index] > 90
            index, far = index[new], far[new]
            axis = (4, 2, 1).index(a ^ b)
            u, v = (k for k in range(3) if k != axis)
            # how far round its own beam each light sits, so a line can wind about it
            turn[index] = np.arctan2(xyz[index, v] - 1.15 * np.sign(xyz[index, v]),
                                     xyz[index, u] - 1.15 * np.sign(xyz[index, u])) / TAU
            along[index] = leg + far
        on = np.flatnonzero(along < 90)
        ways.append((on, along[on], turn[on]))
    flowers = []
    for k, c in enumerate(cube.corner_xyz):
        out = xyz - c * 0.9
        axis = -c / np.linalg.norm(c)
        side = np.cross(axis, (0.0, 1.0, 0.0))
        side /= np.linalg.norm(side)
        r = np.linalg.norm(out, axis=1)
        on = np.flatnonzero(r < 1.2)
        ang = np.arctan2(out[on] @ np.cross(axis, side), out[on] @ side)
        flowers.append((on, r[on].astype(np.float32), ang.astype(np.float32)))
    at = Place(cube)
    lane = (at.run * 0.37) % 1.0
    half = np.where(at.x < 0, 0, 1)
    beam = np.flatnonzero((at.up > 0.86) & (np.abs(at.x) < 0.93))
    posts = [np.flatnonzero((at.post | (np.asarray(cube.corners) & (np.abs(at.y) < 0.99))) & (half == k)) for k in (0, 1)]
    sides = [np.flatnonzero((at.up > 0.86) & ~at.post & (half == k) & (np.abs(at.x) > 0.90)) for k in (0, 1)]
    post = np.flatnonzero(cube.posts & (at.x < -0.93) & (at.z < -0.93))
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "ways": ways, "flowers": flowers, "post": post, "at": at, "lane": lane.astype(np.float32), "beam": beam,
            "sides": posts, "tops": sides, "floor": np.flatnonzero(at.up < 0.14),
            "reach": 0.5, "mode": "grow", "hang": 0.0, "try": 0, "wind": 0.0, "blooms": [], "next": 0,
            "waltz": 0.0, "kick": 0.0, "pop": 0.0}


def strand(along, turn, reach, twist, spin, wide):
    """A thread wound round the beams up to ``reach``."""
    off = np.abs((along * twist - turn + spin) % 1.0 - 0.5)  # 0.5 on the thread
    return np.clip((off - (0.5 - wide)) * 14, 0, 1) * np.clip((reach - along) * 12, 0, 1)


def embrace(f, rgb, st, s):
    """The drop: one colour climbs the left, the other comes down the right, and they meet over the top on the one."""
    c, g, h = f.colour, st["at"], st["hero"]
    second = s.drops > 1
    p = s.since
    round_ = 2.0 if second else 4.0
    q = p % round_  # beats since they met
    met = np.exp(-q / (0.35 if second else 0.55))
    other = c["magenta"] if second else c["violet"] * 1.0 + 0.10
    pair = [c["vine"], other]
    flip = second and s.scene % 2
    if flip:
        pair.reverse()
    pulse = 0.72 + 0.35 * st["kick"]
    for k in (0, 1):
        # a thick coil, always the full height: up on the green side, down on the other
        idx, way = st["sides"][k], -1.0 if (k == 0) != bool(flip) else 1.0
        coil = (g.up[idx] * 2.0 + st["lane"][idx] * 0.45 + way * p * 0.5) % 1.0
        body = np.where(coil < 0.50, pulse, 0.08)
        body = np.maximum(body, met)
        rgb[idx] += pair[k] * body[:, None]
        rgb[idx] += c["cream"] * ((np.abs(coil - (0.04 if way > 0 else 0.46)) < 0.035) * 0.9)[:, None]
        rgb[st["tops"][k]] += pair[k] * (0.06 + 0.94 * met)
    # Along the two front-to-front beams they reach in from the ends and touch on the downbeat
    idx = st["beam"]
    x = g.x[idx]
    reach = 0.06 + 0.94 * np.clip((q - 0.9) / (round_ - 0.95), 0, 1) ** 1.6
    if q < 0.9:
        reach = max(0.06, 1 - max(0.0, q - 0.4) * 2.2)
    in_ = 0.93 * (1 - reach)
    side = (x > 0).astype(int)
    lit = np.abs(x) > in_
    rgb[idx] += np.array(pair)[side] * (lit * 0.95)[:, None]
    rgb[idx] += c["tip"] * ((np.abs(np.abs(x) - in_ - 0.05) < 0.05) * (0.6 + 0.4 * h.level))[:, None]
    bloom = np.abs(x) < 0.42 * (1 - np.exp(-q / 0.15)) + 0.06
    rgb[idx] = np.where((bloom * met > 0.12)[:, None], c["cream"] * met, rgb[idx])
    # The whole floor, green meeting the other colour in the middle
    idx = st["floor"]
    x = g.x[idx]
    light = 0.06 + 0.99 * np.exp(-(p % 4) / 0.8)
    rgb[idx] = np.array(pair)[(x > 0).astype(int)] * light
    # and each stab runs round the four corners as a small flower
    if s.drop:
        st["next"], st["pop"] = 0, 1.0
    elif h.note:
        st["next"], st["pop"] = st["next"] + 1, 1.0
    st["pop"] *= np.exp(-f.dt / s.span / 0.5)
    on, r_, ang = st["flowers"][(7, 3, 5, 2, 7, 6, 1, 3)[st["next"] % 8]]
    near = on[r_ < 0.34]
    rgb[near] += (c["stamen"] * 0.4 + c["cream"] * 0.6) * st["pop"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["blooms"].clear()
        st.update(reach=0.5, mode="grow", hang=0.0)
    alive = min(1.0, 3 * f.energy)
    st["waltz"] = (st["waltz"] + beats / 3) % 1.0
    st["kick"] = 1.0 if s.ear.beat else st["kick"] * np.exp(-beats / 0.35)
    caught = s.storm > 0.5
    if caught:
        embrace(f, rgb, st, s)
        rgb *= max(0.6, alive) * max(s.light, 0.0)
        st["mode"], st["hang"], st["reach"] = "back", 0.0, 2.4  # after, it lets go and slips back
        st["blooms"].clear()
        return

    goal = GOALS[st["try"] % 4]
    if st["mode"] == "grow":
        st["reach"] += beats * (0.05 + 0.14 * h.level * alive) + (0.07 if h.note else 0)
        if st["reach"] >= goal:
            st["reach"], st["mode"], st["hang"] = goal, "hang", 0.0
    elif st["mode"] == "hang":
        st["hang"] += beats
        if st["hang"] > 6:
            st["mode"] = "back"
    else:
        st["reach"] -= beats * 0.75
        if st["reach"] < 0.45:
            st["mode"], st["try"], st["reach"] = "grow", st["try"] + 1, 0.45
    twist = 1.7
    st["wind"] = (st["wind"] + beats * 0.06) % 1.0
    legs = [st["ways"][st["try"] % 4]]
    wide, glow = 0.20, 0.7 + 0.3 * h.level

    # The post it wants, only just there until it's caught
    rgb[st["post"]] += c["trellis"] * (0.62 + 0.20 * np.sin(TAU * st["waltz"]))
    sway = 0.13 * np.sin(TAU * st["waltz"])
    reach = st["reach"] + sway
    for on, along, turn in legs:
        line = strand(along, turn, reach, twist, -st["wind"], wide)
        near = np.clip(1 - (reach - along) / 2.2, 0.35, 1)
        rgb[on] += (line * near * glow)[:, None] * c["vine"]
    rgb *= s.light

    # The hero: the tip, and one shy flower
    on, along, turn = legs[0]
    curl = np.clip(1 - np.abs(reach - 0.07 - along) / 0.10, 0, 1) ** 0.6
    rgb[on] += (curl * (0.45 + 0.55 * h.level) * s.hero_light)[:, None] * c["tip"]
    if h.note and h.held > 0.2 and alive > 0.3 and st["mode"] == "hang" and not st["blooms"]:
        st["blooms"].append([WAYS[st["try"] % 4][int(reach)], 0.0])  # one shy bud behind the tip
    petal = c["violet"]
    for bloom in st["blooms"]:
        bloom[1] += beats
    st["blooms"][:] = [b for b in st["blooms"] if b[1] < 3.2][-4:]
    for site, age in st["blooms"]:
        on, r, ang = st["flowers"][site]
        size = 0.5 * (1 - np.exp(-age / 0.22))
        fade = np.clip((3.2 - age) / 1.8, 0, 1) * s.hero_light
        q = r / max(size, 0.05)
        rays = np.clip(0.9 + 2.2 * np.cos(ang * 10 + age * 0.7), 0, 1)
        heart = np.clip((0.30 - q) * 12, 0, 1)
        band = np.clip(1 - np.abs(q - 0.42) / 0.06, 0, 1)
        outer = np.clip((q - 0.49) * 12, 0, 1) * np.clip((1.0 - q) * 12, 0, 1) * rays
        rgb[on] *= (1 - 0.85 * np.clip((1.05 - q) * 8, 0, 1) * fade)[:, None]
        rgb[on] += (heart * fade)[:, None] * c["stamen"] + (band * fade)[:, None] * c["cream"] + (outer * fade)[:, None] * petal
