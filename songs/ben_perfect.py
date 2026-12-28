"""Two notes that are nearly the same, and the moment they become perfect.

The front left post is a tuning fork: even bands of cool cyan, perfectly still. The front right post is a string
being tuned to it: the same bands in orange, but not quite the same spacing, so they slide slowly against the
fork's. You can see how far out it is along the top bar at the front, where the two notes beat against each other:
a white pulse that swells and fades, fast when they're far apart, slow as they close. Every kick plucks the
string and a bright ripple runs up it. Each stab of the lead is a turn of the peg, and the string comes a little
closer. The back posts and the floor hum along, dim.

In the breakdown the string slips back out of tune. In the build the peg is turned steadily: the bands creep into
line, the pulse on the top bar gets slower and slower and longer, and the orange cools towards cyan. The drop is
the perfect note: all four posts in the same cyan bands, locked, ringing upwards together on the kick. Every eight
bars it's another harmony: the octave, with twice as many bands, and then a chord, with gold bands between.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Perfect (Extended Mix)", "artist": "Tony Dark Eyes", "bpm": 125.0, "seconds": 308}
SWATCHES = {"fork": "#20d0ff", "string": "#ff7a1a", "beat": "#f6fbff", "gold": "#ffc832"}
KNOBS = {"detune": Knob(1.0, 0.3, 2.0), "hum": Knob(1.0, 0.0, 1.6)}
PADS = {"peg": Pad("fire", "gold"), "slip": Pad("hold", "string")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.01  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (96, "break"), (112, "build"), (128, "drop"), (256, "break"), (368, "build"), (384, "drop"), (608, "outro"))  # in beats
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
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    bar = np.flatnonzero(top & (z > 0.72))
    rest = np.flatnonzero((low | top) & (z <= 0.72))
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, face[posts]), bar=(bar, x[bar]),
                 rest=(rest, turn[rest] / TAU, face[rest]), out=0.6, slide=0.0, beat=0.0, peg=9.0, ring=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    slip = f.pad["slip"].held or act == "break"
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not slip else -1
    st["peg"] += beats
    st["ring"] += beats
    if act == "drop" and st["new"]:
        st["ring"] = 0.0
    if (st["hero"].note and st["peg"] > 0.9 and act == "groove") or f.pad["peg"].pressed:
        st["peg"], st["out"] = 0.0, max(0.15, st["out"] - 0.07)
    if act == "groove" and s.ear.beat and n % 32 == 0:
        st["out"] = 0.6
    if slip:
        st["out"] = min(1.0, st["out"] + beats * 0.05)
    elif act == "build":
        st["out"] = 0.6 * (1 - st["rise"]) ** 1.5
    elif kind >= 0:
        st["out"] = 0.0
    out_ = st["out"] * f.knob["detune"]
    st["slide"] += beats * out_ * 0.8
    st["beat"] += beats * out_ * 1.6
    gain = alive * (0.15 if hush else 1.0)
    bands = 10 if kind == 1 else 5

    # --- the fork, the string, and the two at the back humming along
    i, tall, which, face = st["posts"]
    ring = np.clip(1 - np.abs(tall - (-1.0 + 2.4 * st["kick"])) / 0.35, 0, 1) * (st["kick"] < 1.0) * loud
    pure = (tall * bands) % 1.0 < 0.5
    off = (tall * bands * (1 + 0.12 * out_) + st["slide"]) % 1.0 < 0.5
    cool = c["string"] + (c["fork"] - c["string"]) * np.float32(1 - min(1.0, st["out"] / 0.6))
    if kind >= 0:
        level = 0.55 + 0.45 * ring
        tone = np.where((((tall * bands) % 2.0 < 1.0) | (kind != 2))[:, None], c["fork"], c["gold"])
        rgb[i] = (pure * level * face * gain)[:, None] * tone
    else:
        front = which < 2
        lit = np.where(which == 0, pure, off)
        level = np.where(front, np.where(which == 1, 0.55 + 0.45 * ring, 0.7), 0.3 * f.knob["hum"] * (0.5 + st["bass"]))
        tone = np.where((which == 0)[:, None], c["fork"], np.where((which == 1)[:, None], cool, c["fork"] * 0.5 + cool * 0.5))
        rgb[i] = (lit * level * face * (alive if hush and True else gain))[:, None] * tone
    # --- the two notes beating against each other, along the top bar
    i, across = st["bar"]
    if kind >= 0:
        pulse = 0.5 + 0.5 * thump
        rgb[i] = (((across * (bands - 1)) % 1.0 < 0.5) * pulse * gain)[:, None] * c["beat"]
    else:
        swell = 0.5 + 0.5 * np.cos(TAU * st["beat"])
        wide = 0.25 + 0.6 * (1 - min(1.0, st["out"] / 0.6))
        pulse = np.clip((wide - np.abs(across)) * 6, 0, 1) * swell
        rgb[i] = (pulse * (alive if hush else gain))[:, None] * c["beat"]
    # --- the room humming
    i, turn, face = st["rest"]
    hum = 0.5 + 0.5 * np.sin(TAU * (turn * 6 - st["slide"] - (into * 0.25 if kind >= 0 else 0.0)))
    level = (0.2 + 0.35 * st["bass"]) * f.knob["hum"] * (1.6 if kind >= 0 else 1.0)
    rgb[i] = (hum * face * (level * gain))[:, None] * (c["gold"] if kind == 2 else c["fork"] if kind >= 0 else cool)
    t = st["ring"]
    if t < 1.0:
        rgb += (c["beat"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("peg", c["gold"], 0.3 + 0.7 * thump)
    f.light("slip", c["string"], 1.0 if slip else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
