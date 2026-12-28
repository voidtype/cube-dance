"""The fryer at a chicken shop at two in the morning, with both baskets going.

The bottom of the cube is the vat: amber oil shimmering a third of the way up every post and bubbling round the
floor with the bass. The two front posts are the baskets, steel cages with crisp golden pieces in them. Each kick
plunges one into the oil, left and then right, and white fizz races up the post from where it went in. Each stab
of the lead is the timer: the heat lamp along the top bar at the front flares red, and another golden piece is
put on the rack there.

In the breakdown the baskets hang out of the oil and drip. In the build the oil gets hotter: it climbs the posts,
the bubbles come faster and faster, and the red column of the thermometer runs up both back posts. Nothing moves
for a beat. The drop is the rush: all four posts are baskets now, the oil boils over in waves that go round the
cube, and the rack fills up. Every eight bars the shift changes: the baskets are shaken hard, two and two, and then
the oil spits sparks right up the posts.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Paris Fried Chicken (J Paul Getto Remix)", "artist": "Alec Carlsson", "bpm": 127.0, "seconds": 381}
SWATCHES = {"oil": "#ffb010", "crisp": "#ff7a18", "steel": "#e8f0ff", "heat": "#ff2810"}
KNOBS = {"oil": Knob(1.0, 0.5, 1.5), "fizz": Knob(1.0, 0.0, 2.0)}
PADS = {"ding": Pad("fire", "heat"), "lift": Pad("hold", "steel")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (160, "build"), (176, "drop"), (320, "build"), (336, "drop"), (480, "break"), (528, "build"), (544, "drop"), (800, "outro"))  # in beats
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
    posts = np.flatnonzero(post & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor, rack = np.flatnonzero(low & ~post), np.flatnonzero(top)
    return begin(Hero("stab", 350, 2200), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, turn[floor], face[floor]), rack=(rack, x[rack], z[rack] > 0.72, turn[rack], face[rack]),
                 grain=np.random.default_rng(4).random(len(posts)).astype(np.float32),
                 dunk=np.full(4, 9.0), depth=np.zeros(4), ding=9.0, done=0, boil=0.0, rush=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    lift = f.pad["lift"].held
    loud = act in ("groove", "drop") and not lift
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    st["ding"] += beats
    st["rush"] += beats
    st["dunk"] += beats
    st["boil"] += beats * (0.6 + 1.5 * st["bass"] + 4.0 * st["rise"] + (1.5 if act == "drop" else 0.0))
    if act == "drop" and st["new"]:
        st["rush"] = 0.0
    if loud and s.ear.beat and s.drive > 0.3:
        if act == "drop":
            st["dunk"][[0, 2] if n % 2 == 0 else [1, 3]] = 0.0  # two and two
        else:
            st["dunk"][n % 2] = 0.0
    if (st["hero"].note and st["ding"] > 1.9 and loud) or f.pad["ding"].pressed:
        st["ding"], st["done"] = 0.0, st["done"] + 1
    # --- how deep each basket is in the oil: 0 hanging above it, 1 right in
    kicked = np.exp(-st["dunk"] / (0.45 if kind != 1 else 0.25))
    want = kicked if loud else np.full(4, st["rise"] if act == "build" else 0.0)
    if act != "drop":
        want[2:] = -1.0  # only the front two, until the rush
    st["depth"] += (want - st["depth"]) * (1 - np.exp(-beats / 0.08))
    level = -1.0 + (0.65 + 0.75 * st["rise"] + (0.25 * thump if act == "drop" else 0.0)) * f.knob["oil"]
    gain = alive * (0.15 if hush else 1.0)

    # --- the vat: oil round the floor and up the bottom of the posts
    i, turn, face = st["floor"]
    bubble = 0.55 + 0.45 * np.sin(turn * 7 + st["boil"]) * np.sin(turn * 4 - st["boil"] * 0.6)
    rgb[i] = (bubble * face * ((0.35 + 0.5 * st["bass"] + 0.3 * st["rise"]) * gain))[:, None] * c["oil"]
    i, tall, which, face = st["posts"]
    wave = level + (0.3 * np.sin(which * np.pi / 2 - st["boil"] * 0.5) if act == "drop" else 0.0)  # boiling over, going round
    oil = np.clip((wave - tall) * 7, 0, 1) * (0.55 + 0.25 * np.sin(tall * 20 + st["boil"] + which)) * ((tall * 6 - st["boil"] * 0.15) % 1.0 < 0.6)
    out = (oil * face * gain)[:, None] * c["oil"]
    # --- the baskets, the pieces in them, and the fizz
    depth = st["depth"][which]
    top = 0.75 - 1.15 * np.clip(depth, 0, 1)
    cage = (tall < top) & (tall > top - 0.6) & (depth > -0.5)
    wire = cage * ((tall * 11) % 1.0 < 0.35)
    piece = cage * ((tall * 11) % 1.0 >= 0.35) * (st["grain"] < 0.7)
    out += (c["crisp"] - out) * (piece * face * gain)[:, None]
    out += (c["steel"] - out) * (wire * face * (0.8 * gain))[:, None]
    t = st["dunk"][which]
    fizz = (tall > wave - 0.1) * (tall < wave + 1.4 * t) * (t < 0.9) * (st["grain"] < 0.35 * f.knob["fizz"]) * (1 - t / 0.9) * loud
    if kind == 2:  # spitting, right up the posts
        fizz = np.maximum(fizz, ((tall * 2 - st["boil"] * 0.3 + which * 0.25) % 1.0 < 0.12) * (st["grain"] < 0.6) * 0.9)
    if act == "break":  # dripping
        fizz = np.maximum(fizz, np.clip(1 - np.abs(tall - (top - 0.6 - (into * 0.5 + which * 0.3) % 1.0 * (top - 0.6 - level))) / 0.06, 0, 1) * (which < 2) * 0.8)
    if act == "build":  # the thermometer, up the back posts
        red = (which >= 2) * (tall < -1.0 + 1.9 * st["rise"]) * (tall > wave)
        out += (c["heat"] - out) * (red * face * gain)[:, None]
    out += (c["steel"] - out) * (np.clip(fizz, 0, 1) * face * gain)[:, None]
    rgb[i] = out
    # --- the heat lamp and the rack of finished pieces along the top
    i, across, front, turn, face = st["rack"]
    lamp = max(0.0, 1 - st["ding"] / 1.2)
    rgb[i] = (front * ((0.1 + 0.9 * lamp) * gain * s.hero_light))[:, None] * c["heat"]
    count = st["done"] % 9
    if act == "drop":  # the rack goes right round, and it's full
        pieces = ((turn / TAU * 16 + n * 0.5) % 1.0 < 0.5) * (0.5 + 0.5 * thump)
    else:
        pieces = front * (np.floor((across + 0.72) / 1.44 * 8) < count) * (((across + 0.72) / 1.44 * 8) % 1.0 < 0.6) * (np.abs(across) < 0.72)
    rgb[i] += (c["crisp"] - rgb[i]) * (pieces * face * gain)[:, None]
    t = st["rush"]
    if t < 1.0:
        rgb += (c["oil"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("ding", c["heat"], 0.3 + 0.7 * lamp)
    f.light("lift", c["steel"], 1.0 if lift else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
