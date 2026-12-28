"""The tool is an angle grinder, and it's cutting through the steel of the cube itself.

The disc is at the bottom front corner on the right. From where it bites, sparks fly: hundreds of small orange
and yellow points streaming away along every edge that leaves that corner, fast, getting dimmer as they go. Every
kick is the disc biting deeper and the stream of sparks surges twice as far. The steel around the cut glows red
hot, further along the bars the longer it goes on. The rest of the cube is cold blue steel, faint, with the hum of
the motor running round it in time with the bass. Each stab of the lead moves the grinder to a new corner.

In the breakdown the disc spins down and the hot steel cools to a dull glow. In the build it's leaned on: the
sparks reach further and further across the cube and the red creeps along every bar. The drop is the cut going
through: sparks from all four bottom corners at once, showering up the posts. Every eight bars it's another job:
the corners take turns, one on every kick, and then it rains sparks from the top.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Techno Disco Tool (Original Mix)", "artist": "Mella Dee", "bpm": 130.0, "seconds": 401}
SWATCHES = {"spark": "#ff8a10", "hot": "#ffe46a", "steel": "#4a7cff", "glow": "#ff2010"}
KNOBS = {"sparks": Knob(1.0, 0.3, 2.0), "hum": Knob(1.0, 0.0, 1.6)}
PADS = {"move": Pad("fire", "hot"), "cool": Pad("hold", "steel")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (192, "break"), (304, "build"), (320, "drop"), (544, "break"), (656, "build"), (672, "drop"))  # in beats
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
    corners = [(1, -1, 1), (-1, -1, 1), (1, -1, -1), (-1, -1, -1), (1, 1, 1), (-1, 1, 1), (1, 1, -1), (-1, 1, -1)]
    far = np.stack([np.abs(x - a) + np.abs(y - b) + np.abs(z - d) for a, b, d in corners]).astype(np.float32)
    return begin(Hero("stab", 350, 2400), far=far, face=face, turn=(turn / TAU).astype(np.float32), tall=y,
                 grain=np.random.default_rng(61).random(len(x)).astype(np.float32),
                 at=0, moved=9.0, heat=0.0, fly=0.0, cut=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    cool = f.pad["cool"].held or act == "break"
    loud = act in ("groove", "drop") and not cool
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not cool else -1
    st["moved"] += beats
    st["cut"] += beats
    if act == "drop" and st["new"]:
        st["cut"] = 0.0
    if (st["hero"].note and st["moved"] > 7.0 and act == "groove") or f.pad["move"].pressed:
        st["moved"], st["at"], st["heat"] = 0.0, (st["at"] + 1) % 2, 0.0
    st["heat"] = max(0.0, st["heat"] - beats * 0.2) if cool else min(1.0, st["heat"] + beats / 24) if act != "build" else st["rise"]
    st["fly"] += beats * (1.6 + 1.0 * thump)
    gain = alive * (0.15 if hush else 1.0)
    face, grain = st["face"], st["grain"]

    # --- cold steel, and the motor's hum
    hum = ((st["turn"] * 6 + st["tall"] * 1.5 - into * 0.25) % 1.0 < 0.22) * (0.35 + 0.35 * st["bass"]) * f.knob["hum"]
    rgb[:] = (hum * face * gain)[:, None] * c["steel"]
    # --- where it's cutting
    if kind == 0:
        cuts = (0, 1, 2, 3)
    elif kind == 1:
        cuts = (n % 4,)
    elif kind == 2:
        cuts = (4, 5, 6, 7)
    else:
        cuts = (st["at"],)
    reach = (1.7 + 1.0 * thump * loud + 2.6 * st["rise"] + (0.6 if kind >= 0 else 0.0)) * f.knob["sparks"]
    if cool or hush:
        reach = 0.0
    for k in cuts:
        far = st["far"][k]
        if reach > 0:
            spark = ((far * 1.6 - st["fly"] + grain * 1.7) % 1.0 < 0.2) & (grain < 0.7) & (far < reach)
            fade = np.clip(1.15 - far / reach, 0, 1)
            tone = np.where((far < reach * 0.35)[:, None], c["hot"], c["spark"])
            rgb[spark] = tone[spark] * (fade[spark] * face[spark] * gain)[:, None]
        if kind < 0:
            hot = np.clip((0.25 + 1.1 * st["heat"] - far) * 3, 0, 1) * (0.5 + 0.3 * thump)
            near = far < 0.12
            rgb += (c["glow"] - rgb) * (hot * face * (alive if hush else gain) * 0.8)[:, None]
            rgb[near] = c["hot"] * (alive if hush or cool else gain) * (0.6 if cool else 1.0)
    t = st["cut"]
    if t < 1.0:
        rgb += (c["hot"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("move", c["hot"], 0.3 + 0.7 * thump)
    f.light("cool", c["steel"], 1.0 if cool else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
