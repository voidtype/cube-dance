"""A waltzer at a fairground, and somebody leaning out of a car shouting at you to get in.

The floor of the cube is the platform, with blue hills in it that roll round with the bass. The cars are fat pink
humps riding round on it. When one passes a corner it whips up the post and down again. Every kick is the lad who
works the ride giving the cars a shove. The top of the cube is the canopy, a ring of amber bulbs that step round on
the beat, and it flares white when he sings.

Before the drop there are two cars. In the breakdown the ride slows right down. In the build it winds up: the cars
go round faster and faster, blue light climbs the posts, and the bulbs chase quicker and quicker until it all
stops dead for a beat. The drop is the moment it's let go: three cars and the bulbs chasing in threes. The
second time the cars whip right to the top and the ride changes direction every four bars, and the last time
there are five cars, in pink and amber.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dance With Me (Groove Dude Extended Remix)", "artist": "Justin Timberlake", "bpm": 122.0, "seconds": 324}
SWATCHES = {"car": "#ff2c6c", "bulb": "#ffb030", "deck": "#2038ff", "scream": "#fff0d8"}
KNOBS = {"cars": Knob(1.0, 0.6, 1.8), "speed": Knob(1.0, 0.4, 2.0)}
PADS = {"scream": Pad("fire", "scream"), "faster": Pad("hold", "car")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.49  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (112, "build"), (127, "drop"), (176, "build"), (191, "drop"), (320, "break"), (448, "build"), (463, "drop"), (624, "outro"))  # in beats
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
    ride = np.flatnonzero(low | post)
    lamps = np.flatnonzero(top)
    return begin(Hero("voice", 260, 1400), ride=(ride, y[ride], turn[ride], face[ride]),
                 lamps=(lamps, np.floor((turn[lamps] + np.pi) / TAU * 36).astype(int), face[lamps]),
                 round=0.0, pace=0.0, way=1.0, flare=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1  # it stops for a beat, and then it's let go
    st["flare"] += beats
    if act == "drop" and st["new"] or f.pad["scream"].pressed:
        st["flare"] = 0.0
    if act == "drop" and nth >= 2 and s.ear.beat and n % 16 == 0:
        st["way"] = -st["way"]
    # --- how fast it's going round, in turns of the platform
    pace = {"groove": np.pi / 4, "drop": np.pi / 2, "break": np.pi / 16, "intro": np.pi / 8}.get(act, np.pi / 16)
    if act == "build":
        pace = 0.0 if hush else np.pi / 8 + np.pi * st["rise"] ** 2  # winding up
    if loud:
        pace *= 0.4 + 1.6 * thump  # each kick is a shove
    pace *= f.knob["speed"] * (2.0 if f.pad["faster"].held else 1.0)
    st["pace"] += (st["way"] * pace - st["pace"]) * (1 - np.exp(-beats / 0.15))
    st["round"] = (st["round"] + st["pace"] * beats) % TAU
    gain = alive * (0.12 if hush else 1.0)

    # --- the platform and the cars on it
    i, tall, turn, face = st["ride"]
    hills = np.clip((0.5 + 0.5 * np.sin(3 * (turn - st["round"])) - 0.5) * 3, 0, 1) * (tall < -0.8)
    if act == "build":  # blue climbing the posts, in bands that run upwards
        hills = np.maximum(hills, (tall > -0.8) * (tall < -0.8 + 1.7 * st["rise"]) * ((tall * 3 - st["roll"] * 0.12) % 1.0 < 0.55) * 0.8)
    rgb[i] = (hills * face * ((0.45 + 0.55 * st["bass"]) * gain))[:, None] * c["deck"] * 1.3
    cars = (5 if nth >= 3 else 3) if act == "drop" or f.pad["faster"].held else 2  # odd, so they whip up the posts in turn
    hump = np.zeros(len(i), np.float32)
    for k in range(cars):
        np.maximum(hump, near(turn, st["round"] + k * TAU / cars, (0.95 if cars == 2 else 0.8 if cars == 3 else 0.5) * f.knob["cars"]), out=hump)
    whip = 3.2 if act == "drop" and nth == 2 else 2.8 + 0.6 * st["rise"]
    body = np.clip((hump * whip - 1.0 - tall) * 6, 0, 1) * (hump > 0)  # a hump that's taller in the middle
    paint = c["car"]
    if cars == 5:  # some of the cars are amber
        paint = np.where((np.floor((turn - st["round"]) / (TAU / 5) + 0.5) % 2 < 1)[:, None], c["car"], c["bulb"])
    rgb[i] += (paint - rgb[i]) * (body * face * gain)[:, None]

    # --- the canopy: bulbs that step round on the beat
    i, bulb, face = st["lamps"]
    if act == "build":
        lit = ((bulb - int(st["roll"])) % (6 if st["rise"] < 0.5 else 5 if st["rise"] < 0.75 else 4) == 0) * 0.8  # chasing, quicker
    elif act == "drop":
        lit = ((bulb + n * int(st["way"])) % (3 if nth != 2 else 4) < (1 if nth == 1 else 2)) * 0.85
    elif loud:
        lit = ((bulb + n) % 4 == 0) * (0.6 + 0.3 * thump)
    else:
        lit = (bulb % 6 == 0) * 0.4
    rgb[i] = (lit * face * gain)[:, None] * c["bulb"]
    sung = min(1.0, st["voice"] * 1.3) * (0.8 if loud else 0.4)
    rgb[i] += (c["scream"] - rgb[i]) * ((lit > 0) * face * (sung * gain))[:, None]
    t = st["flare"]
    if t < 1.0:
        rgb += (c["scream"] - rgb) * np.float32((1 - t) ** 2 * 0.6 * alive)
    f.light("scream", c["scream"], 0.3 + 0.7 * thump)
    f.light("faster", c["car"], 1.0 if f.pad["faster"].held else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
