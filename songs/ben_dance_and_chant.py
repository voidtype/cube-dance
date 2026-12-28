"""A clapping game in a playground, the kind with a chant that gets faster every time round.

Two players face each other: the front left post is one, in orange, and the front right post is the other, in
teal. Their hands are the two lights on the top bar between them. On each kick they do the next move of the
pattern. First they clap their own hands, and each player's light jumps at the top of their own post. Then they
clap each other's: the two lights run in along the bar and meet in the middle with a white spark. Then own, then
across again. Their feet keep time on the floor, a stamp that spreads from under each of them with the bass.
When the voice chants, the friends watching at the back join in, pink bands clapping on the back posts.

In the breakdown they get their breath back and only tap their feet. In the build the chant speeds up the way it
always does: the same moves twice as fast, then twice as fast again, hands blurring. The drop is the whole
playground in the game: four players, hands running round all four top bars and sparking in the middle of each
on the kick. Every eight bars the pattern changes: round the circle the other way, and then high and low, with
the same claps down on the floor.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dance and Chant (Original Mix)", "artist": "Yolanda Be Cool", "bpm": 124.0, "seconds": 189}
SWATCHES = {"one": "#ff7a18", "two": "#18d0c0", "clap": "#f8fbff", "friends": "#ff3a90"}
KNOBS = {"hands": Knob(1.0, 0.5, 1.6), "stamp": Knob(1.0, 0.0, 1.6)}
PADS = {"clap": Pad("fire", "clap"), "rest": Pad("hold", "friends")}
GLOW = 0.2
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (16, "groove"), (64, "build"), (80, "drop"), (240, "break"), (256, "build"), (272, "drop"))  # in beats
KINDS = [kind for _, kind in PLAN]
TAU = 2 * np.pi


def parts(cube):
    """The cube in half-sides, its posts, floor and top, how well each light faces the crowd, and its angle round."""
    x, y, z = (np.asarray(cube.xyz, np.float32) / 1.3).T
    post = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    turn = np.arctan2(z, x).astype(np.float32)
    global WAVE  # where each light sits along this song's wave: round the cube, up it, through it, or out from its heart
    WAVE = (turn / np.pi, y * 0.7, z * 0.7, (np.abs(x) + np.abs(y) + np.abs(z)) * 0.5)[SWELL].astype(np.float32)
    return x, y, z, post, y < -0.8, y > 0.8, np.where(z > 0, 1.0, 0.6).astype(np.float32), turn


def begin(hero, **mine):
    """What every show remembers from frame to frame."""
    return {"hero": hero, "score": Score(), "act": 0, "into": 0.0, "wait": 0.0, "new": False, "n": 0, "kick": 9.0,
            "bass": 0.0, "voice": 0.0, "thump": 0.0, "alive": 1.0, "rise": 0.0, "roll": 0.0, "tick": False, "beats": 0.0, "deck": False, "drift": 0.0, "tint": np.zeros(3, np.float32), **mine}


def listen(f):
    """Follow the song: (score, part, beats into it, beats to go, which drop this is, beats in this frame)."""
    st = f.state
    s = st["score"].follow(f, st["hero"])
    beats, song, at, togo = f.dt / s.span, f.track, None, 99.0
    st["into"], st["new"], st["beats"] = st["into"] + beats, False, beats
    if song is not None and song.elapsed is not None and abs((song.duration or 0) - SONG["seconds"]) < 6:
        at = max(0.0, (song.elapsed - FIRST) * SONG["bpm"] / 60)  # the deck says where we are
        now = max(i for i, (b, kind) in enumerate(PLAN) if b <= at + (0.0 if kind == "drop" else 0.2))  # a drop never comes early
        togo = PLAN[now + 1][0] - at if now + 1 < len(PLAN) else 99.0
    else:  # nobody to ask, so go by ear
        if s.calm > (2 if KINDS[st["act"]] in ("break", "build") else 6):
            want = "build" if s.calm > 24 else "break"
        else:
            want = "drop" if s.drops else "groove"
        found = [i for i, kind in enumerate(KINDS) if kind == want]
        now = found[min(max(s.drops, 1), len(found)) - 1] if found else st["act"]
    if now != st["act"]:  # it only turns over on a beat that's heard
        st["wait"] += beats
        landing = KINDS[now] == "drop" and at is not None  # a drop lands on the kick that's heard, or half a beat late at most
        if (s.ear.kick or s.drop or st["wait"] > 0.5) if landing else (s.ear.beat or s.ear.kick or s.drop or st["wait"] > 1):
            st["act"], st["into"], st["wait"], st["new"] = now, 0.0, 0.0, True
    st["deck"] = at is not None
    if at is not None and now == st["act"]:
        st["into"] = max(0.0, at - PLAN[now][0])  # so a loop or a jump lands in the right place
    st["kick"] += beats
    if s.ear.beat and s.drive > 0.3:
        st["kick"], st["n"] = 0.0, st["n"] + 1
    st["thump"] = float(np.exp(-st["kick"] / 0.35)) if s.drive > 0.3 else 0.0
    st["alive"] = float(0.12 + 0.88 * min(1.0, 3 * f.energy))
    st["bass"] += float(s.ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["voice"] += float(st["hero"].level - st["voice"]) * (1 - np.exp(-beats / 0.3))
    build = KINDS[st["act"]] == "build"  # in a build: how far through it is, and a tick that comes faster and faster
    st["rise"] = (st["into"] / max(st["into"] + togo, 1.0) if togo < 99 else min(1.0, st["into"] / 16)) if build else 0.0
    if build and at is not None:  # a quiet build still has to be seen
        st["alive"] = max(st["alive"], 0.45 + 0.55 * st["rise"])
    was = int(st["roll"])
    st["roll"] = st["roll"] + beats * (1 if st["rise"] < 0.5 else 2 if st["rise"] < 0.75 else 4) if build else 0.0
    st["tick"] = build and int(st["roll"]) != was
    return s, KINDS[st["act"]], st["into"], togo, KINDS[:st["act"] + 1].count("drop"), beats


def phrase(f, rgb):
    """What every part of the song does to the picture. In the quiet parts a wave of shade moves across it, quicker
    and darker as a build climbs. A drop comes in hard: brighter, beating with the kick from its first beat, and with
    the picture's own colour glowing in the gaps."""
    st = f.state
    act, rise = KINDS[st["act"]], st["rise"]
    mean = rgb.mean(0)
    if mean.max() > 0.01:
        st["tint"] += (mean / mean.max() - st["tint"]) * np.float32(min(1.0, st["beats"] / 2))
    if act == "drop":
        beat = (1 - (st["into"] - 0.12) % 1.0) ** 2 if st["deck"] else 0.0  # the kick, from the very first beat
        beat = max(st["thump"], beat)
        rgb *= np.float32(LIFT + PUNCH * beat + 0.15 * max(0.0, 1 - st["into"] / 4))
        wave = 0.5 + 0.5 * np.cos(np.float32(TAU) * (WAVE - np.float32(st["into"] * 0.5)))
        np.maximum(rgb, (wave * wave * np.float32(GLOW * (0.25 + 0.75 * beat)))[:, None] * st["tint"], out=rgb)
        np.minimum(rgb, 1.0, out=rgb)
    elif act != "groove":
        st["drift"] += st["beats"] * (0.35 + 0.3 * rise ** 2)
        wave = 0.5 + 0.5 * np.cos(np.float32(TAU) * (WAVE - np.float32(st["drift"])))
        rgb *= ((0.3 + 0.7 * wave * wave) * np.float32(1 - DIP * rise))[:, None]


def near(angle, at, wide):
    """1 where an angle is at ``at``, falling to 0 ``wide`` away, the short way round."""
    return np.clip(1 - np.abs((angle - at + np.pi) % TAU - np.pi) / wide, 0, 1)


def blob(v, at, wide):
    """1 at ``at``, falling to 0 ``wide`` away."""
    return np.clip(1 - np.abs(v - at) / wide, 0, 1)


def setup(cube):
    x, y, z, post, low, top, face, turn = parts(cube)
    bars = []  # the four sides: (top bar, across), (floor bar, across)
    for nx, nz in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        on = (x * nx + z * nz) > 0.72
        across = x * nz - z * nx
        a, b = np.flatnonzero(on & top & ~post), np.flatnonzero(on & low & ~post)
        bars.append((a, across[a], b, across[b], 1.0 if nz >= 0 and nx == 0 or nx != 0 else 0.6))
    posts = np.flatnonzero(post)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor = np.flatnonzero(low & ~post)
    feet = np.minimum(np.abs(x[floor] + 1) + np.abs(z[floor] - 1), np.abs(x[floor] - 1) + np.abs(z[floor] - 1))
    return begin(Hero("voice", 260, 1400), bars=bars, posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, feet.astype(np.float32), x[floor] > 0, face[floor]), move=0, moved=9.0, chant=9.0, all=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    rest = f.pad["rest"].held or act == "break"
    loud = act in ("groove", "drop") and not rest
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not rest else -1
    st["moved"] += beats
    st["chant"] += beats
    st["all"] += beats
    if act == "drop" and st["new"]:
        st["all"] = 0.0
    if (loud and s.ear.beat) or (act == "build" and st["tick"] and not hush) or f.pad["clap"].pressed:
        st["move"], st["moved"] = st["move"] + 1, 0.0
    if st["hero"].note and st["chant"] > 0.9:
        st["chant"] = 0.0
    rate = 1.0 if act != "build" else (1 if st["rise"] < 0.5 else 2 if st["rise"] < 0.75 else 4)
    t = min(1.0, st["moved"] * rate * 1.6)  # how far through this move the hands are
    across_ = st["move"] % 2 == 1  # own hands, then each other's
    gain = alive * (0.15 if hush else 1.0)
    reach = 0.9 * f.knob["hands"]

    rgb[:] = 0
    # --- the players, and the friends
    i, tall, which, face = st["posts"]
    front = which < 2
    playing = front | (kind >= 0)
    own = (not across_) * float(np.exp(-st["moved"] * rate / 0.4))
    body = playing * (tall < 0.55) * ((tall * 4) % 1.0 < 0.7) * (0.45 + 0.2 * thump)
    head = playing * (tall > 0.62) * (0.5 + 0.5 * own)
    tone = np.where((which % 2 == 0)[:, None], c["one"], c["two"])
    out = (np.maximum(body, head) * face * (alive if hush else gain))[:, None] * tone
    clap = max(0.0, 1 - st["chant"] / 0.6)
    friends = ~playing * ((tall * 3 + 0.1 * clap) % 1.0 < 0.3 + 0.25 * clap) * (0.3 + 0.6 * clap) * s.hero_light
    out += (friends * face * gain)[:, None] * c["friends"]
    rgb[i] = out
    # --- the hands
    for k, (bar, across, low_bar, along, face_) in enumerate(st["bars"]):
        if k != 0 and kind < 0:
            continue
        way = -1 if kind == 1 else 1
        for where_, idx in ((across, bar), (along, low_bar)):
            if idx is low_bar and kind != 2:
                continue
            if across_ or kind >= 0:
                gap = reach * (1 - t) if (across_ == (k % 2 == 0)) or kind < 0 else reach * t  # in to the middle, or back out
            else:
                gap = reach
            left = np.clip(1 - np.abs(where_ + gap * way) / 0.13, 0, 1)
            right = np.clip(1 - np.abs(where_ - gap * way) / 0.13, 0, 1)
            o = (left * face_ * (alive if hush else gain))[:, None] * c["one"] + (right * face_ * (alive if hush else gain))[:, None] * c["two"]
            if gap < 0.12:  # they meet
                spark = np.clip(1 - np.abs(where_) / (0.12 + 0.35 * (1 - st["moved"] * rate)), 0, 1) * max(0.0, 1 - st["moved"] * rate * 1.5)
                o += (c["clap"] - o) * (spark * face_ * gain)[:, None]
            rgb[idx] = np.maximum(rgb[idx], o)
    # --- their feet
    i, feet, right, face = st["floor"]
    k = min(1.0, st["kick"]) if (loud or rest) else st["roll"] % 1.0
    stamp = np.clip(1 - np.abs(feet - 1.6 * k) / 0.3, 0, 1) * (1 - k) * (0.5 if rest else 1.0)
    base = ((feet * 5) % 1.0 < 0.4) * (0.15 + 0.25 * st["bass"])
    tone = np.where(right[:, None], c["two"], c["one"])
    rgb[i] = np.maximum(rgb[i], (np.maximum(stamp, base) * face * (f.knob["stamp"] * gain))[:, None] * tone)
    t = st["all"]
    if t < 1.0:
        rgb += (c["clap"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("clap", c["clap"], 0.3 + 0.7 * thump)
    f.light("rest", c["friends"], 1.0 if rest else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
