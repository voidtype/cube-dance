"""A sugar cube dropped in a glass of hot tea.

The cube is the sugar cube: every edge is made of white crystals, a grainy glitter that twinkles on every kick.
The tea is the amber light that fills it from the floor, with a surface that tilts and slops with the bass. Where
the tea reaches, the crystals are gone: the edge turns smooth and amber. Through each eight bars the tea soaks a
little higher, and then a fresh cube goes in with a splash and it starts again. Each stab of the lead is a turn of
the spoon: a bright white glint that sweeps once round the surface of the tea.

In the breakdown the tea goes still and the last crystals sit there. In the build the tea is poured: it climbs
steadily to the top of the cube while the spoon stirs faster and faster, until only the top edges are sugar. The
drop is the sugar rush: all of it dissolved, the tea whirling round the posts in bright spirals with pink sparks
popping through it on every kick. Every eight bars the rush changes: the whirl turns the other way, and then the
crystals come back in pink and beat against the tea.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sugar (Extended Mix)", "artist": "Rem Siman", "bpm": 125.0, "seconds": 370}
SWATCHES = {"sugar": "#f4f8ff", "tea": "#ff9416", "rush": "#ff3aa0", "milk": "#ffe6b8"}
KNOBS = {"glitter": Knob(1.0, 0.3, 2.0), "slop": Knob(1.0, 0.0, 2.5)}
PADS = {"stir": Pad("fire", "milk"), "settle": Pad("hold", "tea")}
PUNCH = 0.15
GLOW = 0.2
DIP = 0.45
LIFT = 0.82
SWELL = 3
FIRST = 0.05  # seconds to the first beat
PLAN = ((0, "intro"), (128, "groove"), (224, "break"), (256, "build"), (272, "drop"), (368, "break"), (496, "build"), (512, "drop"), (624, "build"), (640, "drop"))  # in beats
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
    return begin(Hero("stab", 350, 2400), x=x, tall=y, face=face, turn=(turn / TAU).astype(np.float32), post=post,
                 grain=np.random.default_rng(59).random(len(x)).astype(np.float32), tea=-0.8, stir=9.0, whirl=0.0, rush=9.0, slop=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    settle = f.pad["settle"].held or act == "break"
    loud = act in ("groove", "drop") and not settle
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not settle else -1
    st["stir"] += beats
    st["rush"] += beats
    st["slop"] += beats * 0.5
    if act == "drop" and st["new"]:
        st["rush"] = 0.0
    if (st["hero"].note and st["stir"] > 1.9 and act != "drop") or f.pad["stir"].pressed or (act == "build" and st["tick"] and int(st["roll"]) % 4 == 0):
        st["stir"] = 0.0
    if act == "build":
        st["tea"] = -0.8 + 1.6 * st["rise"]
    elif act in ("groove", "intro"):
        st["tea"] = -0.8 + 1.0 * ((into % 32) / 32)
    elif act == "break":
        st["tea"] += (0.0 - st["tea"]) * (1 - np.exp(-beats / 4))
    st["whirl"] += beats * (0.2 + 0.25 * thump) * (-1 if kind == 1 else 1)
    gain = alive * (0.15 if hush else 1.0)
    x, tall, face, turn, grain = st["x"], st["tall"], st["face"], st["turn"], st["grain"]

    if kind in (0, 1):  # --- the rush: spirals of tea, and pink sparks
        spiral = ((turn * 2 + tall * 0.75 - st["whirl"]) % 1.0 < 0.28) | (~st["post"] & ((turn * 8 - st["whirl"] * 4) % 1.0 < 0.28))
        rgb[:] = (spiral * (0.6 + 0.4 * thump) * face * gain)[:, None] * c["tea"]
        pop = ((grain * 71 + n * 0.37) % 1.0 < 0.05) * np.float32(np.exp(-st["kick"] / 0.4))
        rgb += (c["rush"] - rgb) * (pop * face * gain)[:, None]
    else:
        level = (1.2 if kind == 2 else st["tea"]) + 0.12 * f.knob["slop"] * np.sin(st["slop"] * TAU * 0.25) * x * (1 + st["bass"]) * (0 if settle else 1)
        wet = np.clip((level - tall) * 12, 0, 1)
        swirl = (0.6 + 0.3 * np.sin(TAU * (turn * 3 - st["slop"] * 0.5) + tall * 4)) * ((turn * 6 + tall * 1.5 - st["slop"] * 0.25) % 1.0 < 0.5)
        step = n + np.floor(st["kick"] * 2) * 0.5
        twinkle = (grain * 37 + step * 0.41) % 1.0
        crystal = (grain < 0.24) * (0.45 + 0.55 * (twinkle < 0.3 * f.knob["glitter"]) * (thump if loud else 0.4))
        if kind == 2:  # the crystals come back, in pink, and beat against the tea
            crystal = (grain < 0.3) * thump
            rgb[:] = (swirl * (1 - thump * 0.6) * face * gain)[:, None] * c["tea"]
            rgb += (c["rush"] - rgb) * (crystal * face * gain)[:, None]
        else:
            rgb[:] = (crystal * (1 - wet) * face * (alive if hush else gain))[:, None] * c["sugar"]
            rgb += (wet * swirl * (0.7 + 0.3 * st["bass"]) * face * gain)[:, None] * c["tea"]
            surface = np.clip(1 - np.abs(tall - level) / 0.07, 0, 1)
            t = st["stir"]
            glint = np.clip(1 - np.abs((turn - t * 0.6 + 0.5) % 1.0 - 0.5) / 0.1, 0, 1) * (t < 1.7)
            rgb += (c["milk"] - rgb) * (surface * (0.35 + 0.65 * glint) * face * gain)[:, None]
            if act in ("groove", "intro") and (into % 32) < 1.0:  # a fresh cube goes in
                splash = np.clip(1 - np.abs(tall - (-0.8 + 1.4 * (into % 32))) / 0.2, 0, 1) * (1 - into % 32)
                rgb += (c["milk"] - rgb) * (splash * face * gain * 0.7)[:, None]
    t = st["rush"]
    if t < 1.0:
        rgb += (c["rush"] - rgb) * np.float32((1 - t) ** 2 * 0.35 * alive)
    f.light("stir", c["milk"], 0.3 + 0.7 * thump)
    f.light("settle", c["tea"], 1.0 if settle else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
