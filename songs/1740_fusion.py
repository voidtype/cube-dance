"""Two heroes who can only win as one.

Quiet parts: a tangerine figure and an ultramarine one stand at opposite walls, each a hard bracket of leg,
back and arm. In mirror image they take three paces in, one a beat, swing their arms over, and lean until
only a sliver of dark is left between their fingertips, which flare with every note. The first time they're
an inch out, and it fizzles into something fat, pink and silly that wobbles on the floor.
Drop: exact. After one black beat all four posts burn as one body in white gold for a bar, with bolts running
the top and bottom rails. Then two opposite posts carry it and hop on together, the bolts trailing tangerine
on one rail and ultramarine on the other. It gathers balls of light overhead and lets them go. The second drop races those
balls round the rings, each post burning as one goes by; the third sends them opposite ways, to collide.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fusion", "artist": "Fusion", "bpm": 174.0, "seconds": 270}
SWATCHES = {"tangerine": "#ff6200", "ultramarine": "#1c38ff", "gold": "#ffb02e", "white": "#fff4d6",
            "silly": "#ff4f9a"}

POSTS = ((1, 1), (-1, 1), (-1, -1), (1, -1))  # x and z, going round


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    wall = np.flatnonzero(np.abs(z) > 0.72)  # the front and the back, where the two dance
    top, floor = y > 0.72, y < -0.72
    reach = 1 - np.abs(x)  # 0 at the wall, 1 in the middle
    # One line from the foot in the middle, up the back, and over to the fingertips: 0 to 3
    line = np.where(top, 2 + reach, np.where(floor, 1 - reach, 1.5 + 0.5 * y))
    near = [np.abs(x - px) + np.abs(z - pz) for px, pz in POSTS]  # 2 is one edge away
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "wall": wall, "left": x[wall] < 0,
            "line": line[wall].astype(np.float32), "reach": reach[wall].astype(np.float32),
            "spine": (np.abs(x[wall]) > 0.74) & (z[wall] > 0), "top": top[wall], "floor": floor[wall],
            "blob": np.stack((x[wall] / 0.85, (y[wall] + 1.0) / 0.75), 1),
            "near": np.array(near, np.float32), "post": [np.flatnonzero((np.abs(x - px) < 0.27) & (np.abs(z - pz) < 0.27)) for px, pz in POSTS],
            "rails": np.flatnonzero(top | floor), "tops": np.flatnonzero(top), "high": top[top | floor],
            "around": at.around[top | floor].astype(np.float32),
            "grain": at.grain, "lane": at.lane.astype(np.float32), "tint": {},
            "clock": 0.0, "fused": False, "flare": 0.0, "body": 0, "hop": 9.0, "bolts": np.zeros(0),
            "slot": -1}


def soft(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def dance(f, rgb, st, s):
    """The two of them, sixteen beats to a try."""
    c, clock = f.colour, st["clock"]
    phase = 16 - s.togo if s.togo < 16 else clock % 16
    turn = int(clock // 16)
    line, reach, left = st["line"], st["reach"], st["left"]
    wall = st["wall"]
    ones, others = ("tangerine", "ultramarine") if s.drops % 2 == 0 else ("ultramarine", "tangerine")
    if ones not in st["tint"]:
        st["tint"][ones] = np.where(left[:, None], c[ones], c[others]).astype(np.float32)
    tint = st["tint"][ones]

    if s.drops == 0 and turn % 4 == 2 and s.togo >= 16:  # an inch out: fat and silly
        d = np.hypot(st["blob"][:, 0], st["blob"][:, 1])
        wide = 1.0 + 0.10 * np.sin(np.pi * clock) + 0.10 * s.ear.thump
        size = wide * soft(phase * 1.5) * (1 - soft((phase - 11) / 5))
        fat = np.clip(1.5 - np.abs(d - size + 0.14) / 0.10, 0, 1)
        eyes = (d < size - 0.2) * (st["grain"][wall] > 0.90)
        rgb[wall] += ((0.75 * fat + 0.5 * eyes) * s.light)[:, None] * c["silly"]
        return

    paces = sum(soft((phase - k) * 3) for k in range(3)) * 0.24  # three quick steps
    back = 1 - soft((phase - 15) * 1.5) if s.togo >= 16 else 1.0
    lean = soft((phase - 8) / 5)
    leg = paces * back
    arm = (0.30 * soft((phase - 6.5) / 1.5) + 0.64 * lean) * back
    miss = 0.10 if s.drops == 0 and turn % 4 == 1 and s.togo >= 16 else 0.0
    arm -= miss * left  # one of them is short

    legs = st["floor"] & (reach < leg)
    spine = st["spine"]
    arms = st["top"] & (reach < arm)
    beat = 0.34 + 0.30 * s.ear.thump
    rgb[wall] += ((legs * 0.8 + spine * (1 - 0.45 * lean) * beat) * s.light)[:, None] * tint
    # their backs are only lit at the front, so most of the cube stays dark
    # the swing: a bright arc up the back and over
    if 3.5 < phase < 8:
        spot = 1.0 + 1.6 * soft((phase - 3.7) / 3.8)
        swing = np.clip(1.6 - np.abs(line - spot) / 0.10, 0, 1)
        rgb[wall] += (swing * s.light)[:, None] * (0.6 * tint + 0.4 * c["white"])
    # the arms and the fingertips, the last thing to go dark
    tips = arms * np.clip(1.5 - (arm - reach) / 0.09, 0, 1)
    rgb[wall] += (arms * (0.55 + 0.45 * st["flare"]) * s.hero_light)[:, None] * tint
    rgb[wall] += (tips * (0.25 + 0.75 * st["flare"]) * s.hero_light)[:, None] * c["white"]


def bolts(rgb, st, s, power, beats):
    """Bolts along the top and bottom rails: one body's drag a tangerine tail, the other's an ultramarine one."""
    if s.drop:
        st["bolts"] = np.zeros(1)
    elif s.ear.snap and len(st["bolts"]) < 3:
        st["bolts"] = np.append(st["bolts"], 0.2)
    st["bolts"] = st["bolts"] + 1.5 * beats
    st["bolts"] = st["bolts"][st["bolts"] < 3.4]
    rails, c, high = st["rails"], st["paint"], st["high"][:, None]
    for b in st["bolts"]:
        for body, up, down in ((st["body"], "tangerine", "ultramarine"), ((st["body"] + 2) % 4, "ultramarine", "tangerine")):
            d = st["near"][body][rails]
            behind = b - d
            tail = (behind > 0) * np.clip(1 - behind / 1.0, 0, 1) * (d < 2.1)
            head = np.clip(1.6 - np.abs(behind) / 0.12, 0, 1) * (d < 2.1)
            rgb[rails] += (tail * power)[:, None] * np.where(high, c[up], c[down]) + (head * power)[:, None] * c["white"]


def race(rgb, st, s, both, power):
    """Balls of light race round the rings, and each post burns as one goes by."""
    c, t = st["paint"], st["clock"]
    rails, around, high = st["rails"], st["around"], st["high"]
    top = t / 8 + 0.125
    low = 0.375 - t / 8 - 0.25 * int(t // 8) if both else top + 0.25
    ways = ((high, top, 1, "tangerine"), (~high, low, -1 if both else 1, "ultramarine"))
    heat = np.zeros(4)
    for part, at, way, name in ways:
        on = rails[part]
        behind = (way * (at - around[part])) % 0.5  # two balls on each ring, half a lap apart
        tail = np.clip(1 - behind / 0.24, 0, 1)
        rgb[on] += (tail * power)[:, None] * c[name]
        rgb[on] += ((behind < 0.05) * power)[:, None] * c["white"]
        late = (way * (at - (2 * np.arange(4) + 1) / 8)) % 0.5 * 8  # beats since one passed each post
        heat = np.maximum(heat, np.exp(-late / 0.9)) if not both else heat + 0.6 * np.exp(-late / 0.9)
    for k, h in enumerate(np.minimum(heat, 1.0)):
        if h > 0.06:
            rgb[st["post"][k]] = (h * (0.75 + 0.25 * s.ear.thump) * s.hero_light) * (c["gold"] + (c["white"] - c["gold"]) * 0.8 * h * h)


def fused(f, rgb, st, s, beats):
    """The one they become: all four posts for a bar, then two opposite ones that hop."""
    c, ear = f.colour, s.ear
    st["paint"] = c
    order = ((0, 1, 2), (3, 1, 3, 2), (4, 2, 4, 1))[(max(s.drops, 1) - 1) % 3]
    act = order[s.scene % len(order)]
    every = 2 if act == 1 else 8
    slot = int(st["clock"] // every)
    if s.drop:
        st["body"], st["slot"], st["hop"] = 0, slot, 0.0
    elif slot != st["slot"]:
        st["slot"] = slot
        st["body"] = (st["body"] + (1 if s.drops % 2 else -1)) % 4
        st["hop"] = 0.0
    st["hop"] += beats
    pair = (st["body"], (st["body"] + 2) % 4)
    power = max(0.5, s.storm) * s.light
    opening = s.since < 4
    if act > 2 and not opening:
        race(rgb, st, s, act == 4, power)
        return
    rails = st["rails"]
    d = np.minimum(st["near"][pair[0]], st["near"][pair[1]])[rails]

    if act == 1 and not opening:  # ghosts where they just were
        fade = np.exp(-st["hop"] / 0.9)
        for ghost, name in (((pair[0] + 1) % 4, "tangerine"), ((pair[1] + 1) % 4, "ultramarine")):
            rgb[st["post"][ghost]] += 0.9 * fade * power * c[name]
    if not opening:  # flames off the body: ragged ends that jump with the beat
        jag = (st["lane"][rails] * 7.3 + st["slot"] * 0.37 + ear.beats * 0.618) % 1.0
        long_ = 0.36 + 0.75 * jag * (0.4 + 0.6 * max(ear.thump, st["flare"]))
        aura = (d < long_) * (1 - 0.55 * np.clip(d / 2.0, 0, 1))
        rgb[rails] += (aura * (0.6 + 0.4 * ear.thump) * power).astype(np.float32)[:, None] * c["gold"]

    if act == 2 and not opening:  # each gathers a ball overhead, then lets it go both ways round the top
        t = st["clock"] % 8
        tops = st["tops"]
        dt_ = np.minimum(st["near"][pair[0]], st["near"][pair[1]])[tops]
        size = 0.25 + 0.85 * soft(t / 5.5)
        if t < 5.5:
            rgb[tops] += ((dt_ < size) * (0.45 + 0.5 * t / 5.5) * power)[:, None] * c["ultramarine"]
            rgb[tops] += (np.clip(1.5 - np.abs(dt_ - size) / 0.08, 0, 1) * power)[:, None] * c["white"]
        else:
            head = 4.4 * (t - 5.5) / 1.6
            beam = (dt_ < head) * np.clip(1 - (head - dt_) / 2.2, 0, 1)
            rgb[tops] += (beam * power)[:, None] * c["white"]
    else:
        bolts(rgb, st, s, power, beats)

    # the bodies, last: white where the note hits them, gold as they ring
    heat = max(st["flare"], np.exp(-(s.since if opening else st["hop"]) / 1.6))
    core = c["gold"] + (c["white"] - c["gold"]) * (0.10 + 0.70 * heat)
    for k in range(4) if opening else pair:
        rgb[st["post"][k]] = (0.62 + 0.38 * max(heat, ear.thump)) * s.hero_light * core


def render(f, rgb):
    st, h, a = f.state, f.state["hero"], f.audio
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, fused=False, bolts=np.zeros(0), slot=-1)
    st["clock"] += beats
    if a.bpm:  # stay on the beat
        st["clock"] = max(0.0, st["clock"] + 0.08 * ((a.beat - st["clock"] + 0.5) % 1.0 - 0.5))
    st["flare"] = max(st["flare"] * np.exp(-beats / 0.7), 1.0 if h.note else 0.0, 0.6 * h.level)
    if s.drop:
        st["fused"], st["clock"] = True, 0.0
    elif s.storm > 0.6:
        st["fused"] = True
    elif st["fused"] and s.storm < 0.3:  # two again
        st["fused"], st["clock"] = False, 0.0
    if st["fused"]:
        fused(f, rgb, st, s, beats)
    else:
        dance(f, rgb, st, s)
    if s.togo < 33 and not s.drop:  # hold it down for the last eight bars, and nothing at all on the last beat
        rgb *= 0.0 if s.togo < 1.05 else 0.5 + 0.5 * min(1.0, max(0.0, s.togo - 32))
