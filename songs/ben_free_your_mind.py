"""A songbird in a gold cage, and the morning somebody leaves the door open.

The cube is the cage. Its bars are thin gold strokes up all four posts and round the top, and they rattle a little
with every kick. The bird is the bright turquoise light inside: it sits on the perch, the top bar at the front, and
hops to a new spot whenever the voice sings, leaving a pale feather that drifts down. The bass is the swing of the
cage on its hook, a slow sway of light round the floor.

In the breakdown the bird sits still and the bars close in. In the build it flutters from post to post, faster and
faster, and the bars of the front of the cage disappear from the floor upwards: the door is opening. The drop is
the moment it's out: the bars fall away, pink sky streams up the posts, and the bird flies great laps round the whole top of the
cube, trailing light. Every eight bars it flies another way: with a flock behind it, and then swooping down one post and up the
next.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Free Your Mind  (Original Mix)", "artist": "Spooki, MaySay", "bpm": 122.0, "seconds": 302}
SWATCHES = {"bird": "#10e0d0", "cage": "#ffb828", "feather": "#f0fbff", "sky": "#ff5a9c"}
KNOBS = {"bars": Knob(1.0, 0.0, 1.6), "trail": Knob(1.0, 0.3, 2.0)}
PADS = {"sing": Pad("fire", "bird"), "cage": Pad("hold", "cage")}
SPOTS = (-0.6, 0.5, -0.1, 0.7, -0.75, 0.2)  # where it perches along the bar
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (160, "build"), (176, "drop"), (256, "build"), (272, "drop"), (336, "break"), (368, "build"), (384, "drop"), (464, "build"), (480, "drop"))  # in beats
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
    bars = np.flatnonzero((post | top) & ~low)
    perch = np.flatnonzero(top & (z > 0.72))
    ring = np.flatnonzero(top)
    posts = np.flatnonzero(post & ~top)
    floor = np.flatnonzero(low)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    return begin(Hero("voice", 260, 1500), bars=(bars, y[bars], np.where(post[bars], y[bars], turn[bars] / TAU * 8), z[bars] > 0, face[bars]),
                 perch=(perch, x[perch]), ring=(ring, turn[ring] / TAU, face[ring]), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, turn[floor], face[floor]), at=0, was=0, hop=9.0, feathers=[], lap=0.0, out=9.0, sway=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    caged = f.pad["cage"].held
    hush = act == "build" and togo < 1.1
    free = act == "drop" and not caged
    kind = (nth - 1 + int(into // 32)) % 3 if free else -1
    st["hop"] += beats
    st["out"] += beats
    st["sway"] += beats * 0.5
    if act == "drop" and st["new"]:
        st["out"] = 0.0
    if (st["hero"].note and st["hop"] > 0.9 and not free) or f.pad["sing"].pressed or (act == "build" and st["tick"]):
        st["feathers"].append([SPOTS[st["at"]], 0.0])
        st["was"], st["at"], st["hop"] = st["at"], (st["at"] + 1 + (n % 2)) % len(SPOTS), 0.0
    st["feathers"] = [[a, t + beats] for a, t in st["feathers"] if t < 3.0][-5:]
    st["lap"] += beats * (0.2 + 0.25 * thump) if free else 0.0
    gain = alive * (0.15 if hush else 1.0)

    # --- the cage: thin gold bars, rattling on the kick; the front ones go as the door opens
    i, tall, along, front, face = st["bars"]
    bar = (along * 5 + 0.08 * thump * np.sin(tall * 9)) % 1.0 < (0.3 if act != "break" else 0.45)
    there = np.ones(len(i), bool)
    if act == "build":
        there = ~front | (tall > -1.0 + 2.1 * st["rise"])
    level = (0.3 + 0.3 * thump) * f.knob["bars"]
    if free:  # they fall away
        bar = ((along * 5 + st["out"] * 0.5) % 1.0 < 0.3) & (tall < 1.0 - st["out"] * 0.25)
        level *= 0.6
    rgb[i] = (bar * there * face * (level * gain))[:, None] * c["cage"]
    # --- the swing of the cage: light swaying round the floor
    i, turn, face = st["floor"]
    sway = np.clip(np.cos(turn - 1.2 * np.sin(st["sway"])), 0, 1) ** 3 * (0.35 + 0.5 * st["bass"])
    rgb[i] = (sway * face * gain)[:, None] * (c["sky"] if free else c["cage"])
    # --- feathers drifting down the front posts
    i, tall, which, face = st["posts"]
    if free:  # open sky: streaks of pink going up, with the kick
        sky = ((tall * 2 - st["lap"] * 3 + which * 0.25) % 1.0 < 0.3) * (0.35 + 0.5 * thump)
        rgb[i] = np.maximum(rgb[i], (sky * face * gain)[:, None] * c["sky"])
    for a, t in st["feathers"]:
        fall = np.clip(1 - np.abs(tall - (0.9 - 0.65 * t)) / 0.1, 0, 1) * (which == (a > 0)) * (1 - t / 3.0)
        rgb[i] += (c["feather"] - rgb[i]) * (fall * face * gain)[:, None]
    if kind == 2:  # swooping down one post and up the next
        lap = st["lap"] * 2
        here, part = int(lap) % 4, lap % 1.0
        height = np.cos(TAU * part) * 0.9 if True else 0
        swoop = np.clip(1 - np.abs(tall - height) / (0.35 * f.knob["trail"]), 0, 1) * (which == here)
        rgb[i] += (c["bird"] - rgb[i]) * (swoop * face * gain)[:, None]
    # --- the bird
    if free and kind != 2:  # laps of the top, trailing light, and sometimes a flock
        i, turn, face = st["ring"]
        out = np.zeros(len(i), np.float32)
        for b in range(3 if kind == 1 else 1):
            behind = (st["lap"] - b * 0.33 - turn) % 1.0
            np.maximum(out, np.clip(1 - behind / (0.36 * f.knob["trail"]), 0, 1), out=out)
        tone = np.where((out > 0.8)[:, None], c["feather"], c["bird"])
        rgb[i] += (tone - rgb[i]) * (out * face * gain)[:, None]
    elif not free:
        i, across = st["perch"]
        ease = min(1.0, st["hop"] * 4)
        here = SPOTS[st["was"]] + (SPOTS[st["at"]] - SPOTS[st["was"]]) * ease
        bird = np.clip((0.16 + 0.05 * st["voice"] - np.abs(across - here)) * 14, 0, 1)
        rgb[i] += (c["bird"] - rgb[i]) * (bird * (alive if hush else gain))[:, None]
    t = st["out"]
    if t < 1.0:
        rgb += (c["feather"] - rgb) * np.float32((1 - t) ** 2 * 0.45 * alive)
    f.light("sing", c["bird"], 0.3 + 0.7 * thump)
    f.light("cage", c["cage"], 1.0 if caged else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
