"""A tug of war between Respect, in gold, and Love, in red, with the rope going right round the cube.

The rope is the twisted stripes along every top and floor rail. Respect's team is the two posts on the left and
Love's the two on the right, each a stack of figures that crouch as they heave. A white knot on the rope shows
who's winning: the rope is gold on Respect's side of the knot and red on Love's. Every kick is a heave, one team
and then the other, and the knot jerks that way; over a few bars it wanders well to one side and back. A stab of
the lead is Respect pulling with everything, and its posts flare.

In the breakdown both teams rest and the rope hangs slack. In the build they dig in: the rope pulls tight and
trembles, the heaves come faster and faster, and both teams light up their posts from the ground. Nobody moves for
a beat. The drop is Respect winning: the whole rope runs round the cube, gold, dragging a length of red behind the
knot. Every eight bars it changes: Love drags it back the other way in red, and then the top of the cube runs one
way and the floor the other.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Respect Over Love (Original Mix)", "artist": "Igor Gonya Cael Dadian Justnique", "bpm": 125.0, "seconds": 240}
SWATCHES = {"respect": "#ffb020", "love": "#ff2040", "knot": "#f4f8ff"}
KNOBS = {"rope": Knob(1.0, 0.5, 2.0), "heave": Knob(1.0, 0.3, 2.0)}
PADS = {"heave": Pad("fire", "respect"), "love": Pad("hold", "love")}
FRONT = np.pi / 2  # the middle of the front of the cube, where the knot starts
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.48  # seconds to the first beat
PLAN = ((0, "intro"), (96, "groove"), (160, "break"), (176, "build"), (191, "drop"), (224, "break"), (272, "build"), (287, "drop"), (416, "outro"))  # in beats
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
    rope = np.flatnonzero((low | top) & ~post)
    teams = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
        teams.append((i, y[i], 1.0 if sz > 0 else 0.6, sx < 0))
    return begin(Hero("stab", 350, 2200), rope=(rope, turn[rope], top[rope], face[rope]), teams=teams,
                 mark=FRONT, jerk=0.0, pulled=[9.0, 9.0], big=9.0, won=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    love = f.pad["love"].held
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1  # who's winning, and how
    for key in ("big", "won"):
        st[key] += beats
    st["pulled"] = [t + beats for t in st["pulled"]]
    st["jerk"] *= float(np.exp(-beats / 0.5))
    size = 0.16 * f.knob["heave"]
    if act == "groove" and s.ear.beat and s.drive > 0.3:
        who = 0 if n % 2 == 0 else 1  # one team and then the other
        st["pulled"][who], st["jerk"] = 0.0, st["jerk"] + size * (1 if who == 0 else -1)
    if act == "build" and st["tick"] and not hush:
        who = int(st["roll"]) % 2
        st["pulled"][who], st["jerk"] = 0.0, st["jerk"] + size * (0.6 + st["rise"]) * (1 if who == 0 else -1)
    if (st["hero"].note and st["big"] > 1.9 and act == "groove") or f.pad["heave"].pressed:
        st["big"], st["pulled"][0], st["jerk"] = 0.0, 0.0, st["jerk"] + 2.5 * size
    if act == "drop" and st["new"]:
        st["won"] = 0.0
    # --- where the knot is, as an angle round the cube: gold's side is the way the angle grows
    if act == "drop":
        way = -1.0 if kind == 1 or love else 1.0
        st["mark"] += way * np.pi / 2 * (0.3 + 1.7 * thump) * beats  # the whole rope runs round, a heave to a kick
    else:
        st["mark"] = FRONT + (st["mark"] - FRONT + np.pi) % TAU - np.pi
        lean = (0.7 * np.sin(TAU * into / 64) if act == "groove" else 0.25 * np.sin(into * 0.8) if act != "build" else 0.0)
        goal = FRONT + (-0.8 if love else lean) + st["jerk"]
        st["mark"] += (goal - st["mark"]) * (1 - np.exp(-beats / 0.15))
    gain = alive * (0.15 if hush else 1.0)

    # --- the rope
    i, turn, high, face = st["rope"]
    mark = np.where(high, st["mark"], np.pi - st["mark"]) if kind == 2 else st["mark"]  # the floor runs the other way
    rel = (turn - mark + np.pi) % TAU - np.pi  # how far round from the knot, towards gold's side
    tremble = 0.04 * st["rise"] * np.sin(TAU * st["roll"])
    duty = {"groove": 0.45, "drop": 0.6, "build": 0.3 + 0.3 * st["rise"]}.get(act, 0.25)
    twist = ((rel + tremble) * 3.5 * f.knob["rope"]) % 1.0 < duty
    if kind == 0 or kind == 2:
        gold = ~((rel < 0) & (rel > -1.3))  # all gold, with a length of red dragged behind the knot
        gold = np.where(high, gold, ~gold) if kind == 2 else gold
    elif kind == 1:
        gold = (rel > 0) & (rel < 1.3)
    else:
        gold = rel > 0
    level = {"groove": 0.7 + 0.3 * st["bass"], "drop": 0.75 + 0.25 * st["bass"], "build": 0.4 + 0.6 * st["rise"]}.get(act, 0.3)
    rgb[i] = (twist * face * (level * gain))[:, None] * np.where(gold[:, None], c["respect"], c["love"])
    knot = np.clip((0.13 - np.abs(rel)) * 20, 0, 1)
    rgb[i] += (c["knot"] - rgb[i]) * (knot * (alive if hush else gain))[:, None]

    # --- the two teams
    for i, tall, face, gold in st["teams"]:
        t = st["pulled"][0 if gold else 1]
        heave = float(np.exp(-t / 0.4))
        winning = kind == 2 or (kind == 0 and gold) or (kind == 1 and not gold)
        if act == "drop":
            top = 1.0 if winning else -0.35
            lit = (0.6 + 0.4 * thump) if winning else 0.3
            blocks = (tall * 3 + (n + min(1.0, st["kick"])) * (1 if winning else -1)) % 1.0 < 0.65  # hauling it in
        elif act == "build":
            top, lit = -0.8 + 1.7 * st["rise"], 0.45 + 0.55 * heave  # lit up from the ground as they strain
            blocks = (tall * 2.5 + 0.5) % 1.0 < 0.7
        else:
            top, lit = 0.3 - 0.55 * heave, (0.3 + 0.7 * heave) * (1.0 if loud else 0.6)  # crouching as they heave
            blocks = (tall * 2.5 + 0.5 + 0.5 * heave) % 1.0 < 0.7
        if gold and st["big"] < 1.0 and act == "groove":
            top, lit = 1.0, 1.0
        figure = (tall < top) * blocks
        rgb[i] = (figure * face * (lit * gain))[:, None] * (c["respect"] if gold else c["love"])
    t = st["won"]
    if t < 1.0:
        rgb += ((c["love"] if kind == 1 else c["respect"]) - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("heave", c["respect"], 0.3 + 0.7 * thump)
    f.light("love", c["love"], 1.0 if love else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
