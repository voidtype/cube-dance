"""A party blower: the paper kind that unrolls with a hoot and curls straight back.

The blower lives in the top front corner on the left. When it's blown, a striped paper tube, pink and yellow, shoots
out along the top bar to the far corner, with a white feather on its tip, and then rolls back up. Every kick is a
little toot that sends it halfway, and two more halfway down the posts. Each stab of the lead is a proper hoot: all the way out, and a second blower
answers down the front right post. Underneath, the floor is the party: teal streamers that shuffle round with the
bass.

In the breakdown somebody's getting their breath back and the tube just twitches. The build is the deep breath:
the corner where the mouthpiece is glows brighter and brighter, the tube creeps out a notch at a time, quivering,
and the streamers wind faster. The drop is everybody blowing at once: a blower out of every top corner on every
kick, along the bars and down the posts. Every eight bars the hooting changes: left and right take turns, and
then they chase each other round the top of the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Hoot (Extended Mix)", "artist": "Moontalk", "bpm": 125.0, "seconds": 369}
SWATCHES = {"pink": "#ff2f92", "yellow": "#ffd21a", "feather": "#f8fbff", "streamer": "#16c8b8"}
KNOBS = {"reach": Knob(1.0, 0.4, 1.3), "streamers": Knob(1.0, 0.0, 1.6)}
PADS = {"hoot": Pad("fire", "feather"), "breath": Pad("hold", "streamer")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.43  # seconds to the first beat
PLAN = ((0, "groove"), (96, "break"), (112, "build"), (128, "drop"), (192, "build"), (208, "drop"), (224, "break"), (240, "build"), (256, "drop"), (352, "break"), (496, "build"), (512, "drop"))  # in beats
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
    tubes = []  # (lights, how far along from the mouthpiece 0..1, brightness): four along the top, four down the posts
    for sx, sz in ((-1, 1), (1, -1)):
        i = np.flatnonzero(top & (z * sz > 0.72))
        tubes.append((i, (x[i] * sx * -1 + 1) / 2 if sz > 0 else (x[i] * sx * -1 + 1) / 2, face[i]))
    for sx, sz in ((1, 1), (-1, -1)):
        i = np.flatnonzero(top & (x * sx > 0.72) & (np.abs(z) < 0.9))
        tubes.append((i, (1 - z[i] * sz) / 2, face[i]))
    for sx, sz in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0) & ~low)
        tubes.append((i, (1 - y[i]) / 2, face[i]))
    floor = np.flatnonzero(low)
    mouth = np.flatnonzero((x < -0.8) & (y > 0.8) & (z > 0.8))
    return begin(Hero("stab", 350, 2400), tubes=tubes, floor=(floor, turn[floor] / TAU, face[floor]), mouth=mouth,
                 out=[0.0] * 8, blown=[9.0] * 8, hoot=9.0, wind=0.0, all=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    breath = f.pad["breath"].held or act == "break"
    loud = act in ("groove", "drop") and not breath
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not breath else -1
    st["blown"] = [t + beats for t in st["blown"]]
    st["hoot"] += beats
    st["all"] += beats
    if act == "drop" and st["new"]:
        st["all"] = 0.0
    if (st["hero"].note and st["hoot"] > 1.9 and act != "drop") or f.pad["hoot"].pressed:
        st["hoot"] = 0.0
        st["blown"][0] = st["blown"][4] = 0.0
    st["wind"] += beats * (0.05 + 0.2 * st["bass"] + 1.0 * st["rise"] ** 2 + (0.3 if act == "drop" else 0.0))
    kick = float(np.exp(-st["kick"] / 0.35)) if loud else 0.0
    gain = alive * (0.15 if hush else 1.0)

    rgb[:] = 0
    # --- the streamers
    i, turn, face = st["floor"]
    tape = ((turn * 10 - st["wind"]) % 1.0 < 0.6) * (0.45 + 0.45 * st["bass"]) * f.knob["streamers"]
    rgb[i] = (tape * face * gain)[:, None] * c["streamer"]
    # --- the blowers
    for k, (i, along, face) in enumerate(st["tubes"]):
        hoot = float(np.exp(-st["blown"][k] / 0.7)) if st["blown"][k] < 2.5 else 0.0
        if kind == 0:
            want = kick
        elif kind == 1:
            want = kick * ((k % 2) == (n % 2))
        elif kind == 2:
            want = kick * (k < 4) * (0.4 + 0.6 * ((k + n) % 4 == 0)) + kick * (k >= 4) * 0.5
        elif act == "build":
            want = (0.1 + 0.5 * st["rise"] + 0.05 * np.sin(np.pi * st["roll"] * 2)) * (k == 0 or k == 4) if not hush else 0.0
        else:
            want = max(0.5 * kick * (k in (0, 4, 7)), hoot) if not breath else 0.06 * (k == 0) * (1 + np.sin(into * 3))
        st["out"][k] += (want - st["out"][k]) * (1 - np.exp(-beats / 0.07))
        reach = st["out"][k] * f.knob["reach"]
        if reach < 0.03:
            continue
        stripe = np.where(((along * 9 - reach * 4) % 1.0 < 0.5)[:, None], c["pink"], c["yellow"])
        tube = along < reach
        tip = np.abs(along - reach) < 0.05
        out = (tube * face * gain)[:, None] * stripe
        out += (c["feather"] - out) * (tip * face * gain)[:, None]
        rgb[i] = np.maximum(rgb[i], out)
    # --- the mouthpiece, and the breath being taken
    i = st["mouth"]
    rgb[i] = c["feather"] * ((0.3 + 0.7 * max(st["rise"], kick * 0.6)) * (alive if hush else gain))
    t = st["all"]
    if t < 1.0:
        rgb += (c["feather"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("hoot", c["feather"], 0.3 + 0.7 * thump)
    f.light("breath", c["streamer"], 1.0 if breath else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
