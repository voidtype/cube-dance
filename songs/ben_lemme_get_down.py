"""A helter skelter at a fair, and a queue of people who only want one thing: to get down.

The cube is the tower, painted in bands of red and yellow that wind round it and slide slowly downwards with the
bass. The slide goes round the outside from post to post, a quarter turn lower at each. A rider is a white light
on a blue mat: every kick they pass the next post, a bit lower down, and when they reach the bottom they shoot off
along the floor rail at the front. A new one sets off every bar, and each sung line sends an extra one.

In the breakdown nobody's riding and the queue climbs the stairs: white dots creeping up the back posts. In the
build they climb all four posts, faster and faster, and the crowd waiting at the top fills the top of the cube
from the back to the front. They hold their breath for a beat. The drop is everybody going at once: a rider past
every post on every kick, and the bands rushing downwards. Every eight bars the ride changes: two slides wound
together, and then the whole tower turning the other way in yellow.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lemme Get Down (Original Mix)", "artist": "Siggy Freud", "bpm": 129.0, "seconds": 257}
SWATCHES = {"red": "#ff2020", "yellow": "#ffc818", "rider": "#f4f6ff", "mat": "#2070ff"}
KNOBS = {"riders": Knob(1.0, 0.5, 2.0), "bands": Knob(1.0, 0.0, 1.6)}
PADS = {"go": Pad("fire", "rider"), "queue": Pad("hold", "mat")}
TURNS = 2.75  # how many times the slide goes round the tower on the way down
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.09  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (144, "build"), (160, "drop"), (256, "break"), (336, "build"), (352, "drop"), (544, "outro"))  # in beats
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
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)  # 0 front left, and on round
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    return begin(Hero("voice", 260, 1400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, x[floor], z[floor] > 0.72, face[floor]), roof=(roof, z[roof], face[roof]),
                 riders=[], slid=0.0, sent=9.0, off=[], all=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    queue = f.pad["queue"].held or act in ("break", "build")
    loud = act in ("groove", "drop") and not queue
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    way = -1 if kind == 2 else 1
    st["sent"] += beats
    st["all"] += beats
    if act == "drop" and st["new"]:
        st["all"] = 0.0
    # --- riders: how many posts each has passed. One sets off every bar, or every beat in the drop
    go = loud and s.ear.beat and (act == "drop" or n % 4 == 0)
    if go or (st["hero"].note and st["sent"] > 1.9 and loud) or f.pad["go"].pressed:
        st["sent"] = 0.0
        st["riders"].append(float(n % 4))
    step = beats * (0.4 + 1.6 * thump) if loud else 0.0  # past a post on every kick
    st["riders"] = [r + step for r in st["riders"]]
    st["off"] += [0.0 for r in st["riders"] if r >= 4 * TURNS + 3]  # off the bottom
    st["riders"] = [r for r in st["riders"] if r < 4 * TURNS + 3][-7:]
    st["off"] = [t + beats for t in st["off"] if t < 1.5]
    st["slid"] += beats * (0.1 + 0.5 * st["bass"] + (1.2 if act == "drop" else 0.0)) * way
    gain = alive * (0.15 if hush else 1.0)

    # --- the tower: bands of red and yellow winding round it, sliding down
    i, tall, which, face = st["posts"]
    wind = (tall * 1.5 + which * 0.25 * way + st["slid"] * 0.25) % 1.0
    level = (0.3 + 0.35 * st["bass"]) * f.knob["bands"] * (1.4 if act == "drop" else 1.0)
    paint = np.where((wind < 0.5)[:, None], c["red"], c["yellow"]) if kind != 2 else c["yellow"]
    out = ((wind % 0.5 < (0.3 if kind != 1 else 0.18)) * face * (level * gain))[:, None] * paint
    # --- the riders on the slide, a quarter turn lower at each post
    for r in st["riders"]:
        for twin in ((0, 2) if kind == 1 else (0,)):
            at = int(r) + twin
            part = r - int(r)
            here = which == (at * way) % 4
            height = 0.95 - 1.9 * r / (4 * TURNS + 3)
            show = np.clip(1 - np.abs(tall - height) / (0.16 * f.knob["riders"]), 0, 1) * here * np.sin(np.pi * part) ** 0.5
            out += (c["rider"] - out) * (show * face * gain)[:, None]
            mat = np.clip(1 - np.abs(tall - height + 0.2) / 0.1, 0, 1) * here * np.sin(np.pi * part) ** 0.5
            out += (c["mat"] - out) * (mat * face * gain)[:, None]
    if queue and not hush:  # the queue on the stairs: the back two posts, or all four in the build
        climb = ((tall * 2.5 - (st["roll"] * 0.5 if act == "build" else into * 0.25)) % 1.0 < 0.16) * ((which >= 2) | (act == "build"))
        out += (c["rider"] - out) * (climb * face * (0.8 * gain))[:, None]
    rgb[i] = out
    # --- the bottom of the slide: they shoot off along the front
    i, across, front, face = st["floor"]
    rgb[i] = (face * ((0.12 + 0.3 * st["bass"]) * gain))[:, None] * c["mat"]
    for t in st["off"]:
        shot = np.clip(1 - np.abs(across - (-1.0 + 1.6 * t) * way) / 0.25, 0, 1) * front * (1 - t / 1.5)
        rgb[i] += (c["rider"] - rgb[i]) * (shot * gain)[:, None]
    # --- the top: the crowd waiting, filling it from the back in the build
    i, depth, face = st["roof"]
    if act == "build":
        crowd = (depth < -1.0 + 2.1 * st["rise"]) * ((depth * 7 + i * 0.37) % 1.0 < 0.55)
        rgb[i] = (crowd * face * (alive if hush else gain))[:, None] * c["rider"] * 0.8
    else:
        rgb[i] = (((depth * 4 + n * 0.5) % 1.0 < 0.3) * face * ((0.25 + 0.3 * thump) * loud * gain))[:, None] * c["yellow"]
    t = st["all"]
    if t < 1.0:
        rgb += (c["rider"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("go", c["rider"], 0.3 + 0.7 * thump)
    f.light("queue", c["mat"], 1.0 if queue else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
