"""A big wheel at a fair, and two people in the gondola at the top, one of them asking the question.

The wheel goes round the front of the cube: along the floor, up the right post, back along the top and down the
left. Its six gondolas are fat lights, pink and blue in turn, with a small amber bulb on the rim between each
pair, and there's a fainter wheel at the back turning the other way. Every kick moves the wheel on. The bass
is in the rim bulbs. When the voice asks, the gondola at the top of the wheel glows white.

In the long breakdowns the wheel has stopped with you at the top. The gondolas only sway, the stars are out along
the sides of the cube, and the white glow at the top is all there is to watch. Then it creeps forward, and the drop
is the moment it lets go: round at twice the speed, with amber lights racing back along the sides.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Do You Feel Like I Do?", "artist": "Another Chemical Love Story", "bpm": 126.0, "seconds": 398}
SWATCHES = {"pink": "#ff3070", "blue": "#30b8ff", "bulb": "#ffb030", "glow": "#f2f0ff"}
KNOBS = {"gondolas": Knob(1.0, 0.5, 1.6), "stars": Knob(1.0, 0.0, 2.0)}
PADS = {"ask": Pad("fire", "glow"), "stop": Pad("hold", "bulb")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (304, "build"), (320, "drop"), (448, "break"), (624, "build"), (640, "drop"), (768, "outro"))  # in beats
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
    wheels = []
    for sz in (1, -1):
        i = np.flatnonzero(z * sz > 0.72)
        a, b = x[i] * sz, y[i]
        rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))  # 0 to 8, right round
        wheels.append((i, rim.astype(np.float32), 1.0 if sz > 0 else 0.5))
    sides = np.flatnonzero(np.abs(z) <= 0.72)
    crown = np.flatnonzero(top & (z > 0.72))
    return begin(Hero("voice", 260, 1400), wheels=wheels, sides=(sides, z[sides]), crown=(crown, np.abs(x[crown])),
                 grain=np.random.default_rng(9).random(len(sides)).astype(np.float32), at=0.0, goal=0.0, go=9.0, sky=0.0, sung=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    stop = f.pad["stop"].held
    loud = act in ("groove", "drop") and not stop
    hush = act == "build" and togo < 1.1
    st["go"] += beats
    st["sky"] += beats
    if act == "drop" and st["new"]:
        st["go"] = 0.0
    # --- how far round the wheel has gone, in gondolas
    if act == "drop" and not stop:
        st["goal"] += beats * (1 if nth < 2 else -1)  # let go: it runs round without stopping, the other way the second time
    elif loud and s.ear.beat and s.drive > 0.3:
        st["goal"] += 0.5
    elif act == "build" and not hush:
        st["goal"] += (0.15 + 0.85 * st["rise"] ** 2) * beats  # creeping, and gathering speed
    sway = 0.0 if loud else 0.07 * np.sin(st["sky"] * 1.3)
    st["at"] += (st["goal"] - st["at"]) * (1 - np.exp(-beats / 0.6))
    gain = alive * (0.15 if hush else 1.0)
    st["sung"] += (min(1.0, st["voice"] * 1.4) - st["sung"]) * (1 - np.exp(-beats / 0.6))  # slowly, so it glows
    sung = st["sung"]

    for i, rim, face in st["wheels"]:
        g = (rim * 0.75 - np.float32((st["at"] + sway) * (1 if face == 1.0 else -1)) + (0.0 if face == 1.0 else 0.25)) % 2.0  # pink at 0, blue at 1
        to_pink, to_blue = np.minimum(g, 2 - g), np.abs(g - 1)
        size = 0.2 * f.knob["gondolas"]
        cars = np.clip((1 - to_pink / size) * 5, 0, 1)[:, None] * c["pink"] + np.clip((1 - to_blue / size) * 5, 0, 1)[:, None] * c["blue"]
        show = face * gain if loud or act == "build" else np.where((rim > 3.6) & (rim < 6.4), face * gain, 0.1)  # stopped
        rgb[i] = cars * (np.zeros(len(i), np.float32) + show)[:, None]
        bulbs = blob(np.abs(g - 1), 0.5, 0.07) * (0.4 + 0.6 * st["bass"])
        rgb[i] += (bulbs * (face * gain))[:, None] * c["bulb"]
    # --- the one at the top, when she asks
    i, mid = st["crown"]
    ask = np.clip(1 - mid / (0.3 + 0.5 * sung), 0, 1) * sung
    rgb[i] += (c["glow"] - rgb[i]) * (ask * gain * s.hero_light)[:, None]
    # --- the sides: stars while it's stopped, lights racing back when it's let go
    i, depth = st["sides"]
    if act == "drop" and not stop:
        race = ((depth * 1.5 + (n + min(1.0, st["kick"])) * 0.5) % 1.0 < 0.22) * 0.8
        rgb[i] = (race * (0.8 * gain))[:, None] * c["bulb"]
    else:
        out = (st["grain"] < 0.05 * f.knob["stars"]) * (0.35 + 0.65 * np.sin(st["sky"] * 0.7 + st["grain"] * 400) ** 2)
        rgb[i] = (out * ((0.9 if not loud else 0.4) * gain))[:, None] * c["glow"]
    t = st["go"]
    if t < 1.0 or f.pad["ask"].pressed:
        rgb += (c["glow"] - rgb) * np.float32((1 - min(t, 1.0)) ** 2 * 0.5 * alive if t < 1.0 else 0.4)
    f.light("ask", c["glow"], 0.3 + 0.7 * sung)
    f.light("stop", c["bulb"], 1.0 if stop else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
