"""A fortune teller's crystal ball, and the moment the mist clears and she says: I know.

The cube is the ball. It's full of purple mist: soft, slow clouds of light that drift round every edge and thicken
with the bass. Her hands are on the table underneath, a ring of gold beads round the floor that glint in turn on
every kick. Whenever the voice speaks, something shows in the mist for a moment: a clear, sharp streak of cyan that
runs out along the edges from one of the top front corners, and is swallowed again.

In the breakdown the mist nearly goes out. In the build it starts to turn: the clouds wind round the ball faster
and faster and drain down the posts, and a point of white light grows in the middle of the top bar at the front.
The drop is the vision, and nothing about it is misty: hard cyan arrows running up every post on the kick, under
gold stars. Every eight bars she sees something else: an eye, wide open on the top bar and looking from side to
side, and then the stars alone, wheeling round the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Know (Original Mix)", "artist": "Trace (UZ)", "bpm": 127.0, "seconds": 334}
SWATCHES = {"mist": "#8436ff", "vision": "#22e6ff", "gold": "#ffc832", "eye": "#f8fbff"}
KNOBS = {"mist": Knob(1.0, 0.3, 1.6), "beads": Knob(1.0, 0.0, 1.6)}
PADS = {"see": Pad("fire", "vision"), "cloud": Pad("hold", "mist")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.06  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (128, "break"), (144, "build"), (160, "drop"), (224, "break"), (272, "build"), (288, "drop"), (384, "break"), (464, "build"), (480, "drop"), (576, "break"), (592, "build"), (608, "drop"), (640, "outro"))  # in beats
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
    floor = np.flatnonzero(low)
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    bar = np.flatnonzero(top & (z > 0.72))
    far = [(np.abs(x - sx) + np.abs(y - 1) + np.abs(z - 1)).astype(np.float32) for sx in (-1, 1)]
    return begin(Hero("voice", 260, 1400), turn=(turn / TAU).astype(np.float32), tall=y.astype(np.float32), face=face, far=far,
                 body=~low, floor=(floor, turn[floor] / TAU, face[floor]), posts=(posts, y[posts], which, face[posts]),
                 bar=(bar, x[bar]), grain=np.random.default_rng(51).random(len(x)).astype(np.float32),
                 drift=0.0, seen=9.0, side=0, known=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    cloud = f.pad["cloud"].held or act == "break"
    loud = act in ("groove", "drop") and not cloud
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not cloud else -1
    st["seen"] += beats
    st["known"] += beats
    if act == "drop" and st["new"]:
        st["known"] = 0.0
    if (st["hero"].note and st["seen"] > 3.5 and act != "drop") or f.pad["see"].pressed:
        st["seen"], st["side"] = 0.0, 1 - st["side"]
    st["drift"] += beats * (0.04 + 0.6 * st["rise"] ** 2)
    gain = alive * (0.15 if hush else 1.0)
    d = st["drift"]

    if kind in (-1, 1):  # --- the mist
        turn, tall = st["turn"], st["tall"]
        cloud_ = np.sin(TAU * (turn * 2 - d) + tall * 2.0) + np.sin(TAU * (turn * 3 + d * 0.7) - tall * 3.0 + 1.0)
        thick = (0.25 if cloud else 0.5 + 0.4 * st["bass"]) * f.knob["mist"] * (0.5 if kind == 1 else 1.0)
        level = np.clip(cloud_ * 0.5 - 0.05, 0, 1) * thick
        if act == "build":
            level = level * (tall < 1.05 - 2.0 * st["rise"])  # draining away
        rgb[:] = (level * st["body"] * st["face"] * gain)[:, None] * c["mist"]
        t = st["seen"]
        if t < 2.5 and kind < 0:
            far = st["far"][st["side"]]
            streak = np.clip(1 - np.abs(far - 1.6 * t) / 0.5, 0, 1) * (1 - t / 2.5) * (far < 3.2)
            rgb += (c["vision"] - rgb) * (streak * st["face"] * gain)[:, None]
    else:
        rgb[:] = 0
    # --- the vision: arrows up the posts, stars
    i, tall, which, face = st["posts"]
    if kind == 0:
        arrow = ((tall * 2.5 - (n + min(1.0, st["kick"] * 2)) * 0.5) % 1.0)
        rgb[i] = ((arrow < 0.45) * (1 - arrow / 0.45 * 0.6) * face * gain)[:, None] * c["vision"]
    if kind in (0, 2):
        stars = (st["grain"] * 41 + np.floor(st["turn"] * 16 - (d * 6 if kind == 2 else 0)) * 0.618) % 1.0 < (0.05 if kind == 0 else 0.11)
        stars &= st["tall"] > (0.8 if kind == 0 else -2.0)
        rgb[stars] = c["gold"] * ((0.6 + 0.4 * thump) * gain)
    # --- her hands: gold beads round the table
    i, turn, face = st["floor"]
    bead = (turn * 16) % 1.0 < 0.4
    glint = np.floor(turn * 16) % 4 == n % 4
    level = (0.25 + 0.75 * glint * thump * loud) * f.knob["beads"] * (1.5 if kind >= 0 else 1.0)
    rgb[i] = (bead * np.clip(level, 0, 1) * face * gain)[:, None] * c["gold"]
    # --- the top bar: the point of light, or the eye
    i, across = st["bar"]
    if act == "build":
        point = np.clip((0.05 + 0.3 * st["rise"] - np.abs(across)) * 12, 0, 1)
        rgb[i] = np.maximum(rgb[i], (point * alive)[:, None] * c["eye"])
    elif kind == 1:
        look = 0.3 * np.sin(np.pi * (n + min(1.0, st["kick"] * 2)) / 2)
        white = np.abs(across) < 0.62 - 0.5 * max(0.0, 1 - st["kick"] * 4) * (n % 8 == 7)
        iris = np.abs(across - look) < 0.16
        rgb[i] = (white * gain)[:, None] * c["eye"]
        rgb[i[iris & white]] = c["vision"] * gain
    t = st["known"]
    if t < 1.0:
        rgb += (c["vision"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("see", c["vision"], 0.3 + 0.7 * thump)
    f.light("cloud", c["mist"], 1.0 if cloud else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
