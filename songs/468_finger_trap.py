"""A woven finger trap round one single post. Criss-cross bands of wine red and straw wind up it from both
ends, and two bright ends pull apart. The harder the bass pulls, the thinner and tighter the weave goes, until
only a few hot threads are left. At the first drop it lets go: its two ends whip the whole length of the front, along
the roof and the floor and on into the opposite post until they meet, wine and white. The second drop is a second trap
snapping shut on the left post, with both ropes yanked tight between them. After that the ends whip up and down every
post and their slack cracks out along the edges. In the second half the trap has caught another finger, on the next
post along the front, and the pull goes from one to the other.
As soon as the drums play, looser traps hang on the other posts as well, the front one first, and slack thread sags
along the rails from their mouths. Eight beats before a drop they're gone, and a single post strains in the dark.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Vice", "artist": "Mat Zo", "bpm": 172, "seconds": 413}
SWATCHES = {"wine": "#b00a35", "straw": "#ffc65a", "white": "#fff3d8", "dregs": "#3a0418"}
AROUND = (0, 1, 5, 4)  # the floor corners in turn. 1 and 2 are the front


def setup(cube):
    at = Place(cube)
    posts = []
    for k in AROUND:
        cx, _, cz = cube.corner_xyz[k] / 1.3 * 0.865
        idx = np.flatnonzero((np.abs(at.x - cx) < 0.20) & (np.abs(at.z - cz) < 0.20))
        wind = np.arctan2(at.z[idx] - cz, at.x[idx] - cx) / TAU
        posts.append((idx, at.y[idx].astype(np.float32), wind.astype(np.float32)))
    # the four edges that meet each post, measured outwards from it
    slack = []
    for k in AROUND:
        for end in (k, k | 2):
            for d in (4, 1):
                idx, along = cube.route(end, end ^ d)
                keep = along > 0.13
                slack.append((idx[keep], along[keep].astype(np.float32)))
    # the way each end whips at the first drop: from the right post along the front, then half the left post
    lash = []
    for a, b, c in ((5, 1, 3), (7, 3, 1)):
        (rail, u), (post, v) = cube.route(a, b), cube.route(b, c)
        half = (v > 0.12) & (v < 0.52)
        lash.append((np.concatenate((rail, post[half])), np.concatenate((u, 0.88 + v[half])).astype(np.float32)))
    return {"lash": lash, "hero": Hero("bass", 45, 240), "score": Score(), "at": at, "posts": posts, "slack": slack,
            "more": np.zeros(4), "pull": 0.0, "slip": 0.0, "home": 2, "whips": [], "gone": 0, "jerk": 0.0, "creep": 0.0}


def weave(rgb, c, post, pull, slip, half, middle, bright, tug):
    """The trap on one post: ``half`` its length, ``pull`` how tight and thin."""
    idx, y, wind = post
    v = y - middle
    inside = np.abs(v) < half
    turns = 1.6 + 2.6 * pull                          # stretched, the bands lie steeper and closer
    # thick at the two mouths, thinnest in the waist when it's pulled
    waist = 1 - 0.55 * pull * (1 - np.minimum(1, np.abs(v) / max(half, 0.05)) ** 2)
    width = (0.33 - 0.17 * pull) * waist
    a = np.abs((wind + turns * v + slip) % 1.0 - 0.5)
    b = np.abs((wind - turns * v + slip) % 1.0 - 0.5)
    red, dry = inside & (a < width), inside & (b < width * 0.75)
    over = ((turns * v * 2 + 0.25) % 1.0) < 0.5       # which band is on top swaps at every crossing
    red &= ~(dry & over)
    dry &= ~(red & ~over)
    out = c["wine"] * (red * (bright * (0.55 + 0.55 * pull)))[:, None]
    out += c["straw"] * (dry * (bright * (0.60 + 0.50 * pull)))[:, None]
    ends = np.abs(np.abs(v) - half) < 0.06 + 0.04 * tug
    out += c["white"] * (ends * (bright * (0.65 + 0.55 * tug)))[:, None]
    rgb[idx] += out


def lash_out(rgb, c, st, t, alive):
    """The first drop: both ends fly off the right post, round the front, and meet on the left one."""
    hold = alive * float(np.clip((10 - t) / 2, 0, 1))
    for n, (road, u) in enumerate(st["lash"]):
        tip = 0.15 + 1.4 * (1 - np.exp(-2.4 * t)) if t < 2 else 1.55
        gone = u < tip
        coil = ((u * 5 - 1.5 * t + 0.5 * n) % 1.0) < 0.55  # the slack runs after the end, so it keeps moving
        end = np.clip(1.6 - np.abs(u - min(tip, 1.36)) / 0.09, 0, 1)
        rgb[road] += c["white"] * ((gone & coil) * (0.95 * hold))[:, None] + c["wine"] * ((gone & ~coil) * (1.25 * hold))[:, None]
        rgb[road] += c["white"] * (end * hold)[:, None]
    idx, y, wind = st["posts"][2]
    ripple = ((np.abs(y) * 2.5 + 1.5 * t) % 1.0) < 0.5
    rgb[idx] += c["wine"] * (~ripple * (1.25 * hold))[:, None] + c["white"] * (ripple * (0.85 * hold))[:, None]


def snap_shut(rgb, c, st, t, alive):
    """The second drop: a trap slams on to the left post, and the ropes between the two go taut."""
    hold = alive * float(np.clip((9 - t) / 2, 0, 1))
    idx, y, wind = st["posts"][1]
    shut = min(1.0, t / 0.45)                            # its two halves fly in from the ends
    jolt = 0.10 * np.exp(-t / 1.2) * np.cos(2 * np.pi * t)
    on = np.abs(y) > 1.0 - shut + (jolt if shut == 1 else 0.0)
    turns = 2.2
    a = np.abs((wind + turns * y + 0.25 * t) % 1.0 - 0.5) < 0.30
    b = np.abs((wind - turns * y + 0.25 * t) % 1.0 - 0.5) < 0.20
    rgb[idx] += (c["wine"] * ((on & a & ~b) * 1.3)[:, None] + c["straw"] * ((on & b) * 1.1)[:, None]) * hold
    clap = np.clip(1.5 - np.abs(np.abs(y) - (1.0 - shut)) / 0.12, 0, 1) * np.exp(-t / 1.5)
    rgb[idx] += c["white"] * (np.maximum(clap, np.abs(np.abs(y) - 0.93) < 0.09) * (1.2 * hold))[:, None]
    for n in (0, 2):                                      # the right post's floor and roof ropes, along the front
        road, along = st["slack"][2 * 4 + n]
        shiver = 0.5 * np.exp(-t / 2) * np.sin(TAU * 2 * t)
        rope = ((along * 6 + shiver + (0.5 if n else 0)) % 1.0) < 0.70
        rgb[road] += (c["straw"] if n else c["wine"]) * (rope * (1.15 * hold))[:, None]
        run = np.clip(1.5 - np.abs(along - (t % 2) / 1.6) / 0.10, 0, 1)
        rgb[road] += c["white"] * (run * hold)[:, None]
    weave(rgb, c, st["posts"][2], 1.0, -0.25 * t, 0.96, 0.0, 1.3 * hold, np.exp(-(t % 1) / 0.4))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, t = s.storm > 0.5, s.since
    floating = s.drive < 0.5
    if f.discontinuity:
        st.update(pull=0.0, whips=[], jerk=0.0)

    # --- how hard it's being pulled: the bass now, and the tension of what's coming
    strain = max(ear.lift * (1 - 0.4 * s.drive), 0.0)
    want = min(1.0, 0.95 * h.level * (0.45 + 0.55 * s.drive) + 0.75 * strain)
    st["pull"] += (want - st["pull"]) * (1 - np.exp(-beats / (0.10 if want > st["pull"] else 0.7)))
    st["jerk"] = 1.0 if h.note or ear.kick else st["jerk"] * np.exp(-beats / 0.4)
    st["creep"] += beats
    st["slip"] += beats * (0.03 + 0.10 * st["pull"] * (1 if storm else 0.5))
    pull = st["pull"]

    # --- which post: it lives on one, and only moves house at an eight-bar mark
    if s.drop:
        st["whips"] = []
        st["gone"] = 0
        if s.drops <= 2:
            st["home"] = 2
    two = s.drops >= 2 and storm
    big = s.drops in (1, 2) and t < 10  # these two have a move of their own
    lone = s.togo < 8.2                 # the last two bars: one post and nothing else
    home = st["home"]
    other = 3 - home
    if storm and ear.beat and ear.beats % 32 == 0 and t > 20:
        st["home"] = other

    # --- the trap: short and fat when slack, the length of the post when it's pulled
    act = min(3, s.opened // 32) if not s.drops else 3
    rest = (0.36, 0.48, 0.60, 0.68)[act]
    if floating:
        rest = 0.55 + 0.06 * np.sin(TAU * st["creep"] / 16)
    half = rest + (0.96 - rest) * pull
    middle = 0.0 if not floating else 0.10 * np.sin(TAU * st["creep"] / 32)
    knit = 1.0
    if storm and t < 8:  # let go: gone, then it winds itself back up from the middle
        knit = np.clip((t - 3) / 4, 0, 1)
        half *= knit
    swap = two and not lone and (ear.beats // 4) % 2 == 1
    if big and t < 9:
        knit = 0.0
    if knit > 0.02:
        glow = alive * (0.65 if floating else 1.0)
        weave(rgb, c, st["posts"][home], pull * (0.25 if swap else 1), st["slip"], half if not swap else rest * knit,
              middle, glow * (0.45 if swap else 1), st["jerk"])
        if two and not lone:  # the other finger, and the pull goes from one to the other
            weave(rgb, c, st["posts"][other], pull * (1 if swap else 0.25), -st["slip"], half if swap else rest * knit,
                  0.0, glow * (1 if swap else 0.45), st["jerk"])

    # --- the other posts: loose traps that knit themselves on while the drums play, and fall off before a drop
    for k in range(4):
        rank = 0 if k == other else 1 if k in (0, 3) and k % 2 == home % 2 else 2
        want = 1.0 if act >= rank and not (floating and rank) and s.togo > 10 - rank else 0.0
        if k == home or storm and t < 8 or two and k == other:
            want = 0.0
        if lone:
            st["more"][k] = want = 0.0
        st["more"][k] += (want - st["more"][k]) * (1 - np.exp(-beats / 0.8))
        m = st["more"][k]
        if m < 0.03:
            continue
        lean = 0.8 * pull if (ear.beats + k) % 2 else 0.35 * pull  # they're pulled in turn, a beat each
        weave(rgb, c, st["posts"][k], lean, -st["slip"] if k % 2 else st["slip"], (0.62 + 0.30 * lean) * m,
              0.0, alive * m * (0.50 if floating else 0.80 if storm else 0.66), st["jerk"] * (0.3 + 0.7 * ((ear.beats + k) % 2)))
        for n, (road, along) in enumerate(st["slack"][k * 4:k * 4 + 4]):
            rope = (along < (0.30 + 0.25 * pull) * m) & ((along * 7 - 0.5 * st["creep"]) % 1.0 < 0.62)
            rgb[road] += (c["wine"] if n % 2 else c["straw"]) * (rope * alive * m * (0.34 + 0.3 * st["jerk"]))[:, None]

    # --- the ends whip: at the drop hard, afterwards on every snare
    if s.drop:
        if not big:
            st["whips"] += [[0.0, k, 1.0] for k in range(4)]  # later on, all four let go
    elif storm and ear.snap and t > 7 and not big and not lone:
        st["whips"] = st["whips"][-3:] + [[0.0, other if swap else home, 0.45]]
    for w in st["whips"]:
        w[0] += beats
        age, where, hard = w
        life = 7.0 if hard == 1 else 1.6
        left = np.clip(1 - age / life, 0, 1)
        idx, y, wind = st["posts"][where]
        if hard == 1:
            # two ends let go from top and bottom, cross in the middle, and lash to and fro, dying down
            swing = np.cos(np.pi * age) * left**0.7
            flick = 0.10 * np.sin(TAU * (wind + 1.5 * age)) * left
            for sign, tone in ((1, c["white"]), (-1, c["straw"])):
                gap = np.abs(y - sign * swing - flick)
                trail = np.clip(1 - np.abs(y - sign * swing) / (0.55 + 0.65 * np.abs(np.sin(np.pi * age)) * left), 0, 1)
                rgb[idx] += tone * (np.clip(1.6 - gap / 0.07, 0, 1) * min(1.0, 2 * left))[:, None]
                rgb[idx] += c["wine"] * (trail * left * 0.9)[:, None]
        # the slack cracks out along the four edges: a loose thread that waves as it goes
        for n, (road, along) in enumerate(st["slack"][where * 4:where * 4 + 4]):
            if hard == 1:
                reach = 0.13 + 0.87 * np.abs(np.sin(np.pi * age / 2 + (0 if n < 2 else np.pi / 2 * min(1, age)))) * left
            else:
                reach = 0.13 + 0.45 * np.sin(np.pi * min(1, age / life)) * (1 if (n < 2) == (ear.beats % 4 < 2) else 0)
            tip = np.clip(1.6 - np.abs(along - reach) / 0.075, 0, 1)
            thread = (along < reach) & ((along * 7 - 2 * st["creep"]) % 1.0 < 0.72)
            rgb[road] += c["white"] * (tip * hard**0.5 * left**0.5)[:, None]
            rgb[road] += (c["wine"] if n % 2 else c["straw"]) * (thread * hard**0.5 * left**0.5 * 1.0)[:, None]
    st["whips"] = [w for w in st["whips"] if w[0] < (7.0 if w[2] == 1 else 1.6)]

    # --- at full stretch the pull shows at the far ends of the room: just the tips, straining
    if storm and t > 7 and s.scene % 2 == 1 and not lone:
        for n, (road, along) in enumerate(st["slack"][home * 4:home * 4 + 4]):
            taut = 0.98 - 0.70 * (1 - pull)
            line = np.abs(along - taut) < 0.035
            rope = (along < taut) & ((along * 12 + (1 if n < 2 else -1) * st["slip"] * 4) % 1.0 < 0.42 + 0.25 * pull)
            rgb[road] += c["straw"] * (line * alive)[:, None]
            rgb[road] += c["wine"] * (rope * alive * (0.35 + 0.6 * pull))[:, None]

    if big:
        (lash_out if s.drops == 1 else snap_shut)(rgb, c, st, t, alive)

    rgb *= s.light if not big else 1.0
    if s.light < 0.95 and (not storm or lone):  # before the drop only the two ends are left, straining
        idx, y, _ = st["posts"][home]
        shake = 0.015 * np.sin(70 * st["creep"])
        rgb[idx] += c["white"] * ((np.abs(np.abs(y - shake) - 0.93) < 0.05) * alive * s.hero_light * (1 - s.light))[:, None]
