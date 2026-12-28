"""A bowl of cacio e pepe, and a fork that knows exactly what to do with it.

The four posts are the tines of the fork, and the spaghetti is wound round them: cream strands that climb the cube
in a spiral, a quarter turn from post to post. Every kick is a twist of the wrist and the whole spiral winds on.
The bowl is the floor, a warm buttery shimmer that moves with the bass. Each stab of the lead is a turn of the
cheese grater over the top: gold flecks fall down the posts through the pasta. The pepper is the last thing on:
small sharp white sparks that jump about on the strands.

In the breakdown the fork rests and the strands hang slack and sink. In the build it twirls faster and faster and
gathers the pasta up from the bowl: the spiral starts at the floor and reaches the top just as everything stops.
The drop is the mouthful: the spiral tight and bright and winding fast, cheese coming down like snow. Every eight
bars it's another forkful: wound the other way, and then two forks, the front one and the back one, turning
against each other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cacio E Pepe  (Original Mix)", "artist": "Igor Gonya, Justnique", "bpm": 127.0, "seconds": 258}
SWATCHES = {"pasta": "#ffe6a0", "cheese": "#ffb418", "pepper": "#f4f6ff", "bowl": "#ff6a30"}
KNOBS = {"twirl": Knob(1.0, 0.3, 2.0), "pepper": Knob(1.0, 0.0, 3.0)}
PADS = {"grate": Pad("fire", "cheese"), "rest": Pad("hold", "bowl")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (192, "break"), (240, "build"), (256, "drop"))  # in beats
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
    posts = np.flatnonzero(post & ~low)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor = np.flatnonzero(low)
    roof = np.flatnonzero(top & ~post)
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, z[posts] > 0, face[posts]),
                 floor=(floor, turn[floor], face[floor]), roof=(roof, turn[roof] / TAU, face[roof]),
                 grain=np.random.default_rng(32).random(len(posts)).astype(np.float32),
                 wind=0.0, slack=0.0, grate=9.0, snow=0.0, bite=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    rest = f.pad["rest"].held or act == "break"
    loud = act in ("groove", "drop") and not rest
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not rest else -1
    st["grate"] += beats
    st["bite"] += beats
    if act == "drop" and st["new"]:
        st["bite"] = 0.0
    if (st["hero"].note and st["grate"] > 0.9 and loud) or f.pad["grate"].pressed:
        st["grate"] = 0.0
    pace = (0.05 + 0.45 * thump) if loud else 0.0 if hush or rest else 0.1 + 1.2 * st["rise"] ** 2
    if act == "drop":
        pace *= 1.6
    st["wind"] += beats * pace * f.knob["twirl"]
    st["slack"] += ((1.0 if rest else 0.0) - st["slack"]) * (1 - np.exp(-beats / 2.0))
    st["snow"] += beats * (1.2 if act == "drop" else 0.6)
    gain = alive * (0.15 if hush else 1.0)

    # --- the spaghetti wound round the fork
    i, tall, which, front, face = st["posts"]
    way = np.where(front, 1, -1) if kind == 2 else -1 if kind == 1 else 1
    strand = (tall * 2.5 - which * 0.25 * way - st["wind"] * way + 0.1 * st["slack"] * np.sin(tall * 5 + which)) % 1.0
    thick = 0.45 if act == "drop" else 0.36
    top_of = 1.1 if act != "build" else -1.0 + 2.1 * st["rise"]
    lit = (strand < thick) & (tall < top_of - 0.5 * st["slack"])
    level = (0.6 + 0.4 * thump) if loud else 0.5
    out = (lit * face * (level * gain))[:, None] * c["pasta"]
    # --- cheese falling through it, and pepper on top
    t = st["grate"]
    fleck = st["grain"] < 0.3
    fall = (((tall * 1.5 + st["snow"] + st["grain"] * 3) % 1.0 < 0.12) & fleck) * (1.0 if act == "drop" else max(0.0, 1 - t / 2.0))
    out += (c["cheese"] - out) * (fall * face * gain)[:, None]
    spark = ((st["grain"] * 97 + n * 0.37 + np.floor(st["kick"] * 2) * 0.5) % 1.0 < 0.035 * f.knob["pepper"]) & lit
    out += (c["pepper"] - out) * (spark * face * (gain * loud))[:, None]
    rgb[i] = out
    # --- the bowl
    i, turn, face = st["floor"]
    butter = 0.5 + 0.5 * np.sin(turn * 3 - st["wind"] * TAU * 0.5)
    rgb[i] = (butter * face * ((0.3 + 0.5 * st["bass"]) * gain))[:, None] * c["bowl"]
    # --- the grater, going over the top
    i, turn, face = st["roof"]
    t = st["grate"]
    teeth = ((turn * 24) % 1.0 < 0.5) * np.clip(1 - np.abs((turn - t * 0.5 + 0.5) % 1.0 - 0.5) * 5, 0, 1) * (t < 2.0)
    held = ((turn * 24 + st["roll"] * 0.5) % 1.0 < 0.5) * 0.5 * st["rise"]
    rgb[i] = (np.maximum(teeth * s.hero_light, held) * face * (alive if hush else gain))[:, None] * c["cheese"]
    t = st["bite"]
    if t < 1.0:
        rgb += (c["pasta"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("grate", c["cheese"], 0.3 + 0.7 * thump)
    f.light("rest", c["bowl"], 1.0 if rest else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
