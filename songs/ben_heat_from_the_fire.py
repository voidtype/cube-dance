"""A glassblower at the furnace, and a bubble of molten glass that does what the heat tells it.

The furnace is the floor of the cube, glowing orange with the bass. The blowpipe is the top bar at the front, and
the glass hangs off its right-hand end: a bubble that spreads out from the top front corner along every edge that
leaves it, white hot at the heart, then orange, then a dull red skin. Every kick is a puff down the pipe, a pale
pulse running along the bar, and the bubble swells and sags back. When the voice comes in, the furnace door opens:
flames run up the two back posts and the glass goes white again.

In the breakdown it cools to red and shrinks. In the build he turns the pipe faster and faster, the heat climbs
every post, and the bubble swells and swells. He stops for a beat. The drop is the moment he spins it out: the
glass runs right round the top of the cube in a glowing ring, and drips down the posts on every kick. Every eight
bars it's worked another way: it cools to sea green in bands that wind down the posts, and then there are two
bubbles, in opposite corners, swelling in turn.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Heat from the Fire (feat. A.D.O.R.)", "artist": "Adelphi Music Factory, A.D.O.R.", "bpm": 126.0, "seconds": 206}
SWATCHES = {"fire": "#ff6a10", "hot": "#fff0c0", "skin": "#ff1c10", "glass": "#20d8b8"}
KNOBS = {"bubble": Knob(1.0, 0.5, 1.6), "furnace": Knob(1.0, 0.0, 1.6)}
PADS = {"reheat": Pad("fire", "hot"), "cool": Pad("hold", "glass")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.04  # seconds to the first beat
PLAN = ((0, "groove"), (16, "break"), (32, "build"), (49, "drop"), (112, "break"), (128, "build"), (145, "drop"), (272, "break"), (320, "build"), (337, "drop"))  # in beats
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
    floor, pipe, ring = np.flatnonzero(low), np.flatnonzero(top & (z > 0.72)), np.flatnonzero(top)
    posts = np.flatnonzero(post & ~low & ~top)
    return begin(Hero("voice", 260, 1400), far=(np.abs(x - 1) + np.abs(y - 1) + np.abs(z - 1)).astype(np.float32),
                 far2=(np.abs(x + 1) + np.abs(y - 1) + np.abs(z + 1)).astype(np.float32), face=face,
                 floor=(floor, turn[floor], face[floor]), pipe=(pipe, x[pipe]), ring=(ring, turn[ring], face[ring]),
                 posts=(posts, y[posts], z[posts] < 0, (x[posts] > 0) + 2 * (z[posts] < 0), face[posts]),
                 size=0.5, heat=0.5, door=9.0, spun=9.0, lick=0.0)


def bubble(st, c, far, size, heat, gain):
    """The glass, by how far each light is from the end of the pipe: (which lights, their colours)."""
    i = np.flatnonzero(far < size)
    part = far[i] / size
    core = np.clip(1 - part / (0.25 + 0.5 * heat), 0, 1)[:, None]
    tone = np.where((part > 0.82)[:, None], c["skin"], c["fire"] + (c["hot"] - c["fire"]) * core)
    return i, tone * (st["face"][i] * gain * (0.75 + 0.25 * heat))[:, None]


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    cool = f.pad["cool"].held
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    st["door"] += beats
    st["spun"] += beats
    st["lick"] += beats * (1.0 + 3.0 * st["rise"])
    if (st["hero"].note and st["door"] > 3.5 and act in ("groove", "intro")) or f.pad["reheat"].pressed:
        st["door"] = 0.0
    if act == "drop" and st["new"]:
        st["spun"] = 0.0
    open_ = max(0.0, 1 - st["door"] / 3.0)
    want = 1.0 if act in ("drop", "build") else 0.25 if act == "break" or cool else 0.55 + 0.45 * open_
    st["heat"] += (want - st["heat"]) * (1 - np.exp(-beats / 1.5))
    size = {"groove": 0.9 + 0.5 * thump, "build": 0.9 + 1.5 * st["rise"], "break": 0.6}.get(act, 0.7) * f.knob["bubble"]
    st["size"] += (size - st["size"]) * (1 - np.exp(-beats / 0.12))
    gain = alive * (0.15 if hush else 1.0)

    # --- the furnace
    i, turn, face = st["floor"]
    flame = 0.5 + 0.5 * np.sin(turn * 5 + st["lick"]) * np.sin(turn * 3 - st["lick"] * 0.7)
    rgb[i] = (flame * face * ((0.2 + 0.55 * st["bass"] + 0.5 * st["rise"]) * f.knob["furnace"] * gain))[:, None] * c["fire"]
    # --- the posts: flames when the door opens, heat climbing in the build, drips and bands in the drop
    i, tall, back, which, face = st["posts"]
    if kind == 1:  # cooled to green, in bands winding down
        band = ((tall * 2 + which * 0.25 + st["lick"] * 0.25) % 1.0 < 0.4) * (0.6 + 0.4 * thump)
        rgb[i] = (band * face * gain)[:, None] * c["glass"]
    elif kind in (0, 2):  # drips off the ring on every kick
        drip = blob(tall, 1.0 - 1.9 * np.minimum(1.0, st["kick"] + 0.25 * (which % 2)), 0.3) * (which % 2 == n % 2 if kind == 0 else 1)
        rgb[i] = (drip * face * gain)[:, None] * c["fire"]
    else:
        level = -1.0 + 1.8 * st["rise"] if act == "build" else -1.0 + 1.9 * open_
        lit = np.clip((level - tall) * 4, 0, 1) * ((tall * 3 - st["lick"] * 0.5) % 1.0 < 0.6) * (back if act != "build" else 1)
        rgb[i] = (lit * face * gain)[:, None] * c["fire"]
    # --- the pipe, and a puff going down it on the kick
    i, across = st["pipe"]
    turning = ((across * 6 + st["roll"] * 0.5) % 1.0 < 0.5) * 0.2 * (act == "build")
    puff = blob(across, -1.0 + 2.2 * st["kick"], 0.3) * (st["kick"] < 1.0) * loud
    rgb[i] = ((0.1 + turning + 0.9 * puff) * gain)[:, None] * c["hot"]
    # --- the glass
    if kind in (0, 1):  # spun out into a ring round the top
        i, turn, face = st["ring"]
        wobble = 0.75 + 0.25 * np.sin(turn * 2 + st["lick"]) * thump
        tone = c["glass"] if kind == 1 else c["fire"] + (c["hot"] - c["fire"]) * (0.3 + 0.7 * thump)
        rgb[i] = (wobble * face * gain)[:, None] * tone
    else:
        both = kind == 2
        i, tone = bubble(st, c, st["far"], st["size"] if not both else (0.6 + 1.0 * thump * (n % 2 == 0)), st["heat"], gain)
        rgb[i] = tone
        if both:
            i, tone = bubble(st, c, st["far2"], 0.6 + 1.0 * thump * (n % 2 == 1), st["heat"], gain)
            rgb[i] = tone
    t = st["spun"]
    if t < 1.0:
        rgb += (c["hot"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("reheat", c["hot"], 0.3 + 0.7 * thump)
    f.light("cool", c["glass"], 1.0 if cool else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
