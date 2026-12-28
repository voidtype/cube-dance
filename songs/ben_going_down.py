"""A lift in a tall old building, and the only button anybody presses is down.

The cube is the lift shaft. The car is a band of warm white light across all four posts, as tall as a person, and
it is always going down: it sinks from the top of the cube to the bottom over two bars and the next one follows.
The floors are thin amber lines on the posts that it passes, and every kick is one of them going by: the car
jolts and the line it has just reached flares. Along the top bar at the front is the floor indicator, a green dot
that steps along one place on each beat. Each stab of the lead is the bell: the doors open, a green gap that widens in
the middle of the floor at the front.

In the breakdown it stops between floors and the light flickers. In the build it's called all the way back up:
the car climbs to the top while the cables run faster and faster down the posts beside it. It hangs there. The
drop is the cable going: the car falls the height of the cube on every kick and the floors streak upwards in red.
Every eight bars it falls another way: bouncing at the bottom, and then two cars, front and back, passing each
other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Going Down", "artist": "Dennis Cruz, Eddy M", "bpm": 128.0, "seconds": 347}
SWATCHES = {"car": "#fff2d8", "floor": "#ffa41e", "alarm": "#ff2a18", "going": "#38e868"}
KNOBS = {"floors": Knob(1.0, 0.0, 1.6), "car": Knob(1.0, 0.5, 1.6)}
PADS = {"bell": Pad("fire", "going"), "stop": Pad("hold", "alarm")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.17  # seconds to the first beat
PLAN = ((0, "groove"), (192, "break"), (240, "build"), (256, "drop"), (352, "break"), (368, "build"), (384, "drop"), (496, "build"), (512, "drop"))  # in beats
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
    posts = np.flatnonzero(post)
    dial = np.flatnonzero(top & (z > 0.72) & ~post)
    rest = np.flatnonzero((low | top) & ~post)
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], z[posts] > 0, face[posts]), dial=(dial, x[dial]),
                 rest=(rest, turn[rest] / TAU, low[rest], face[rest]), at=1.0, bell=9.0, fell=9.0, cable=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    stop = f.pad["stop"].held or act == "break"
    loud = act in ("groove", "drop") and not stop
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not stop else -1
    st["bell"] += beats
    st["fell"] += beats
    if act == "drop" and st["new"]:
        st["fell"] = 0.0
    if (st["hero"].note and st["bell"] > 1.9 and act == "groove") or f.pad["bell"].pressed:
        st["bell"] = 0.0
    t = min(1.0, st["kick"])
    if kind == 1:  # it bounces at the bottom
        st["at"] = -0.7 + 1.5 * 4 * t * (1 - t)
    elif kind >= 0:  # the height of the cube on every kick
        st["at"] = 1.1 - 2.2 * t ** 1.5
    elif act == "build":
        st["at"] += (-0.9 + 1.75 * st["rise"] - st["at"]) * (1 - np.exp(-beats / 0.5))
    elif loud:
        st["at"] = 0.95 - 1.9 * (((n % 8) + min(1.0, st["kick"] * 3)) / 8)  # a floor a beat, with a jolt
    st["cable"] += beats * ((0.3 + 2.5 * st["rise"] ** 2) if act == "build" and not hush else 1.4 if kind >= 0 else 0.0)
    gain = alive * (0.15 if hush else 1.0)
    tall_ = 0.3 * f.knob["car"]

    # --- the shaft: the floors, the cables, and the car
    i, tall, front, face = st["posts"]
    lines = np.abs((tall * 4 + 0.5) % 1.0 - 0.5) < 0.09  # eight floors
    here = np.abs(np.round(tall * 4) / 4 - st["at"]) < 0.13
    level = (0.3 + 0.7 * here * thump) * f.knob["floors"]
    out = (lines * level * face * gain)[:, None] * c["floor"]
    if act == "build":
        cable = ((tall * 4 + st["cable"]) % 1.0 < 0.25) * (tall > st["at"] + tall_)
        out = np.maximum(out, (cable * face * (0.6 * gain))[:, None] * c["car"])
    if kind >= 0:
        streak = ((tall * 3 - st["cable"]) % 1.0 < 0.3) * (0.5 + 0.3 * thump)
        out = (streak * face * gain)[:, None] * c["alarm"]
    for k in range(2 if kind == 2 else 1):
        at = st["at"] if k == 0 else -st["at"]
        car = (np.abs(tall - at) < tall_) & ((front == (k == 0)) | (kind != 2))
        flick = 0.6 + 0.4 * np.sin(into * 23) if stop else 1.0
        out = np.where(car[:, None], (face * (alive if hush else gain) * flick)[:, None] * c["car"], out)
    rgb[i] = out
    # --- the indicator along the top bar, and the doors opening on the bell
    i, across = st["dial"]
    place = (np.floor((across + 0.72) / 1.44 * 8)).astype(int)
    dot = (place == (7 - n % 8 if act != "build" else int(st["roll"]) % 8)) * (((across + 0.72) / 1.44 * 8) % 1.0 < 0.7)
    rgb[i] = ((0.12 + 0.88 * dot) * gain)[:, None] * (c["alarm"] if kind >= 0 else c["going"])
    i, turn, low, face = st["rest"]
    bell = max(0.0, 1 - st["bell"] / 1.5)
    doors = low * (np.abs((turn - 0.125 + 0.5) % 1.0 - 0.5) < 0.11 * bell) * s.hero_light  # the middle of the front
    pit = low * ((turn * 16 + n * 0.5) % 1.0 < 0.5) * (0.2 + 0.4 * st["bass"] + (0.4 * thump if kind >= 0 else 0.0))
    back = ~low * (np.abs(turn - 0.125) > 0.13) * ((turn * 12 - st["cable"] * 0.2) % 1.0 < 0.3) * (0.3 * loud + 0.6 * st["rise"])
    tone = c["alarm"] if kind >= 0 else c["floor"]
    rgb[i] = ((pit + back) * face * gain)[:, None] * tone
    rgb[i] += (c["going"] - rgb[i]) * (doors * gain)[:, None]
    t = st["fell"]
    if t < 1.0:
        rgb += (c["alarm"] - rgb) * np.float32((1 - t) ** 2 * 0.35 * alive)
    f.light("bell", c["going"], 0.3 + 0.7 * bell)
    f.light("stop", c["alarm"], 1.0 if stop else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
