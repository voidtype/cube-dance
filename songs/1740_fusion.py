"""Two heroes who can only win as one.

Quiet parts: a tangerine figure and an ultramarine one stand at opposite walls, each a hard bracket of leg,
back and arm. In mirror image they take three paces in, one a beat, swing their arms over, and lean until
only a sliver of dark is left between their fingertips, which flare with every note. The first time they're
an inch out, and it fizzles into something fat, pink and silly that wobbles on the floor.
Drop: exact. Both are gone, everything they lit rushes into one post, and a single taller body burns there in
white gold, throwing bolts along the rails on the snare. Then it moves too fast to see, leaving a tangerine
and an ultramarine ghost where it just was. Then it gathers a ball of light overhead and lets it go both
ways round the top of the cube. The next buildup starts with the two on swapped sides, and gets it right.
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
            "rails": np.flatnonzero(top | floor), "tops": np.flatnonzero(top), "y": y,
            "grain": at.grain, "lane": at.lane.astype(np.float32), "tint": {},
            "clock": 0.0, "fused": False, "flare": 0.0, "body": 0, "was": [0, 0], "hop": 9.0, "bolts": np.zeros(0),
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


def fused(f, rgb, st, s, beats):
    """The one they become."""
    c, ear = f.colour, s.ear
    act = (s.scene + max(s.drops, 1) - 1) % 3
    way = 1 if s.drops % 2 else -1
    every = (8, 2, 8)[act]
    slot = int(st["clock"] // every)
    if s.drop:
        st["body"], st["was"], st["slot"], st["hop"] = 0, [2, 2], slot, 0.0
        st["bolts"] = np.zeros(0)
    elif slot != st["slot"]:
        st["slot"] = slot
        st["was"] = [st["body"], st["was"][0]]
        st["body"] = (st["body"] + way) % 4
        st["hop"] = 0.0
        st["bolts"] = np.zeros(0)
    st["hop"] += beats
    near, post, y = st["near"][st["body"]], st["post"][st["body"]], st["y"]
    power = max(0.4, s.storm) * s.light
    rails = st["rails"]
    d = near[rails]

    if act == 1:  # ghosts where it just was
        fade = np.exp(-st["hop"] / 2.2)
        for ghost, name, much in ((st["was"][0], "tangerine", 0.85), (st["was"][1], "ultramarine", 0.7)):
            if ghost != st["body"]:
                rgb[st["post"][ghost]] += much * (0.35 + 0.65 * fade) * power * c[name]
    # flames off the body: ragged ends that jump with the beat
    jag = (st["lane"][rails] * 7.3 + st["slot"] * 0.37 + ear.beats * 0.618) % 1.0
    long_ = 0.55 + 1.35 * jag * (0.4 + 0.6 * max(ear.thump, st["flare"]))
    if s.since < 2:  # all they had rushes in
        long_ = np.maximum(long_, 2.4 * (1 - s.since / 2))
    aura = (d < long_) * (1 - 0.55 * np.clip(d / 2.0, 0, 1))
    rgb[rails] += (aura * (0.6 + 0.4 * ear.thump) * power).astype(np.float32)[:, None] * c["gold"]

    if act == 2:  # gathers a ball overhead, then lets it go both ways round the top
        t = st["clock"] % 8
        tops = st["tops"]
        dt_ = near[tops]
        if t < 5.5:
            ball = dt_ < 0.25 + 0.85 * soft(t / 5.5)
            rgb[tops] += (ball * (0.45 + 0.5 * t / 5.5) * power)[:, None] * c["ultramarine"]
            rgb[tops] += (np.clip(1.5 - np.abs(dt_ - 0.25 - 0.85 * soft(t / 5.5)) / 0.08, 0, 1) * power)[:, None] * c["white"]
        else:
            head = 4.4 * (t - 5.5) / 1.6
            beam = (dt_ < head) * np.clip(1 - (head - dt_) / 2.2, 0, 1)
            rgb[tops] += (beam * power)[:, None] * c["white"]
    else:  # bolts on the snare
        if ear.snap and len(st["bolts"]) < 4:
            st["bolts"] = np.append(st["bolts"], 0.2)
        st["bolts"] = st["bolts"] + 2.6 * beats
        st["bolts"] = st["bolts"][st["bolts"] < 4.2]
        for b in st["bolts"]:
            bolt = np.clip(1.6 - np.abs(d - b) / 0.11, 0, 1)
            rgb[rails] += (bolt * power)[:, None] * c["white"]

    # the body, last: white where the note hits it, gold as it rings
    heat = max(st["flare"], np.exp(-st["hop"] / 1.2))
    core = c["gold"] + (c["white"] - c["gold"]) * (0.10 + 0.70 * heat)
    rgb[post] = (0.62 + 0.38 * max(heat, ear.thump)) * s.hero_light * core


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
