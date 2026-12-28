"""A roller coaster that goes right round the cube, and the drop in the song is the drop on the ride.

The track is one loop of eight of the cube's bars: up the front left post, along the top at the front, down the
front right post, back along the floor, and the same again round the back. Its sleepers glow blue with the bass.
The train is four red cars with a gold lamp on the front, and each kick is a surge in its speed. Every stab of the
lead is the riders screaming: white sparks strung out behind the last car.

In the breakdown the train is on the lift hill, clanking up the front left post a notch at a time. In the build it
creeps along the top to the brink and hangs there for a beat. The drop is the moment it goes over: straight down
the front right post and round the whole loop at twice the speed. Every eight bars it runs the loop backwards. In the second drop there are two trains.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "BONKERS", "artist": "Never Dull", "bpm": 126.0, "seconds": 186}
SWATCHES = {"car": "#ff2030", "lamp": "#ffc030", "track": "#2040ff", "scream": "#f4f6ff"}
KNOBS = {"train": Knob(1.0, 0.5, 2.0), "speed": Knob(1.0, 0.5, 1.6)}
PADS = {"scream": Pad("fire", "scream"), "brake": Pad("hold", "track")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (32, "break"), (80, "build"), (96, "drop"), (224, "break"), (272, "build"), (288, "drop"), (368, "outro"))  # in beats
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
    mid_x, mid_z = np.abs(x) < 0.72, np.abs(z) < 0.72
    legs = ((post & (x < 0) & (z > 0), (y + 1) / 2), (top & (z > 0.72) & mid_x, (x + 1) / 2),
            (post & (x > 0) & (z > 0), (1 - y) / 2), (low & (x > 0.72) & mid_z, (1 - z) / 2),
            (post & (x > 0) & (z < 0), (y + 1) / 2), (top & (z < -0.72) & mid_x, (1 - x) / 2),
            (post & (x < 0) & (z < 0), (1 - y) / 2), (low & (x < -0.72) & mid_z, (z + 1) / 2))
    along = np.full(cube.n, -1.0, np.float32)
    for k, (on, t) in enumerate(legs):
        along[on] = k + np.clip(t[on], 0, 0.999)
    i = np.flatnonzero(along >= 0)
    return begin(Hero("stab", 350, 2200), track=(i, along[i], face[i]),
                 grain=np.random.default_rng(3).random(len(i)).astype(np.float32), at=0.0, pace=0.0, yell=9.0, over=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive = st["thump"], st["alive"]
    brake = f.pad["brake"].held
    loud = act in ("groove", "drop") and not brake
    st["yell"] += beats
    st["over"] += beats
    if st["hero"].note and st["yell"] > 1.4 and loud or f.pad["scream"].pressed:
        st["yell"] = 0.0
    if act == "drop" and st["new"]:
        st["over"], st["at"] = 0.0, 2.0  # over the top
    part = into / max(into + togo, 1.0)
    if loud:
        pace = (2.0 if act == "drop" else 1.0) * (0.45 + 1.5 * thump) * f.knob["speed"] * (-1 if act == "drop" and into // 32 % 2 == 1 else 1)
        st["pace"] += (pace - st["pace"]) * (1 - np.exp(-beats / 0.12))
        st["at"] = (st["at"] + st["pace"] * beats) % 8
    elif act == "break":  # the lift hill: a notch a beat
        st["at"] += (min(0.95, np.floor(into) / max(into + togo, 1.0)) - st["at"]) * (1 - np.exp(-beats / 0.1))
    elif act == "build":  # along the top to the brink
        st["at"] = 1.0 + 0.97 * part * part * (3 - 2 * part)
    else:
        st["at"] = (st["at"] + 0.25 * beats * (0 if brake else 1)) % 8

    i, along, face = st["track"]
    sleeper = ((along * 7 - st["roll"] * 0.25) % 1.0 < 0.35) * (0.16 + 0.5 * st["bass"] + 0.5 * st["rise"])  # the chain runs, in the build
    out = (sleeper * face * alive)[:, None] * c["track"] * 1.2  # drawn here, and put on the cube once at the end
    size = 0.3 * f.knob["train"]
    for k in range(2 if act == "drop" and nth >= 2 else 1):
        back = (st["at"] + 4 * k - along) % 8  # how far behind the front of the train each light is
        cars = (back < 4 * size) * ((back / size) % 1.0 < 0.8)
        out += (c["car"] - out) * (cars * face * alive)[:, None]
        out += (c["lamp"] - out) * ((back < 0.07) * face * alive)[:, None]
        t = st["yell"]
        if t < 1.2:
            sparks = (back > 4 * size) * (back < 4 * size + 1.6) * (st["grain"] < 0.4) * (1 - t / 1.2)
            out += (c["scream"] - out) * (sparks * face * alive * s.hero_light)[:, None]
    rgb[i] = out
    t = st["over"]
    if t < 1.0:
        rgb += (c["scream"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("scream", c["scream"], 0.3 + 0.7 * thump)
    f.light("brake", c["track"], 1.0 if brake else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
