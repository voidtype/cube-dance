"""The launderette that never shuts, at four in the morning, with one machine going.

The front of the cube is the round glass door of a washing machine. Inside, two things tumble: a pink sock and a
yellow shirt, going round the front edges, carried up one side by the drum and falling down the other. Every kick
turns the drum a notch. The water is the blue in the bottom of every post, slopping from side to side with the
bass, and each stab of the lead sends a few white soap bubbles up through it.

In the breakdown the machine stops to soak and only the pink neon sign along the top hums. The build is the spin
cycle winding up: the drum turns faster and faster, the water drains away down the posts, and the neon flickers
quicker. The drop is the spin at full speed: the washing is flung into long streaks that race round the door, and
the whole machine shudders on the kick. Every eight bars the programme changes: the other way round, and then a
second machine spinning at the back with suds boiling over.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All Night Long (2K21 Mix)", "artist": "Softmal, Nytron", "bpm": 122.0, "seconds": 337}
SWATCHES = {"sock": "#ff3d9a", "shirt": "#ffd21e", "water": "#1e6cff", "suds": "#f2f8ff"}
KNOBS = {"water": Knob(1.0, 0.0, 1.6), "suds": Knob(1.0, 0.0, 2.5)}
PADS = {"soap": Pad("fire", "suds"), "soak": Pad("hold", "water")}
GLOW = 0.2
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (112, "build"), (128, "drop"), (320, "break"), (432, "build"), (448, "drop"), (672, "outro"))  # in beats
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
    doors = []
    for sz in (1, -1):
        i = np.flatnonzero(z * sz > 0.72)
        a, b = x[i] * sz, y[i]
        rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))
        doors.append((i, (rim / 8).astype(np.float32), 1.0 if sz > 0 else 0.6))
    posts = np.flatnonzero(post & ~top)
    sign = np.flatnonzero(top & (np.abs(z) < 0.72))
    return begin(Hero("stab", 350, 2400), doors=doors, posts=(posts, y[posts], x[posts], face[posts]), sign=(sign, z[sign], face[sign]),
                 grain=np.random.default_rng(34).random(len(posts)).astype(np.float32), drum=0.0, soap=9.0, slop=0.0, spin=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    soak = f.pad["soak"].held or act == "break"
    loud = act in ("groove", "drop") and not soak
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not soak else -1
    st["soap"] += beats
    st["spin"] += beats
    st["slop"] += beats * 0.5
    if act == "drop" and st["new"]:
        st["spin"] = 0.0
    if (st["hero"].note and st["soap"] > 0.9 and loud) or f.pad["soap"].pressed:
        st["soap"] = 0.0
    pace = (0.02 + 0.2 * thump) if loud else 0.0 if hush or soak else 0.05 + 0.6 * st["rise"] ** 2
    if kind >= 0:
        pace = (0.45 + 0.2 * thump) * (-1 if kind == 1 else 1)
    st["drum"] += beats * pace
    gain = alive * (0.15 if hush else 1.0)
    long = 0.3 if kind >= 0 else 0.1 + 0.1 * st["rise"]  # flung into streaks when it spins

    # --- the door, and the washing going round in it
    for k, (i, rim, face) in enumerate(st["doors"]):
        on = k == 0 or kind == 2
        shake = 0.01 * thump * (1 if n % 2 else -1) if kind >= 0 else 0.0
        way = 1 if k == 0 else -1
        out = np.zeros((len(i), 3), np.float32)
        for tone, lead in (("sock", 0.0), ("shirt", 0.5)):
            behind = ((st["drum"] * way + lead - rim * way + shake) % 1.0)
            if kind < 0:  # it's carried up one side and drops down the other
                behind = (behind + 0.06 * np.sin(TAU * (st["drum"] + lead))) % 1.0
            cloth = np.clip(1 - behind / long, 0, 1) ** 0.5
            out += (c[tone] - out) * (cloth * face * gain * on)[:, None]
        glass = ((rim * 16) % 1.0 < 0.25) * 0.14 * on
        rgb[i] = np.maximum(out, (glass * face * gain)[:, None] * c["water"])
    # --- the water in the bottom of the posts, and the bubbles
    i, tall, across, face = st["posts"]
    level = -1.0 + (0.6 - 0.55 * st["rise"]) * f.knob["water"] + 0.18 * np.sin(st["slop"] * TAU * 0.25) * across * (1 + st["bass"])
    if kind >= 0:
        level = -0.75 + 0.25 * thump
    wet = np.clip((level - tall) * 8, 0, 1) * (0.5 + 0.3 * np.sin(tall * 14 + st["slop"] * 3))
    out = (wet * face * gain)[:, None] * c["water"]
    t = st["soap"]
    foam = (st["grain"] < 0.3 * f.knob["suds"]) * (((tall - st["grain"] * 2 - t * 0.8) % 0.5) < 0.07) * (tall < level + 1.6 * t) * max(0.0, 1 - t / 2.5)
    if kind == 2:  # boiling over
        foam = (st["grain"] < 0.1) * (((tall - st["grain"] * 2 - st["slop"]) % 0.5) < 0.09) * 0.9
    out += (c["suds"] - out) * (np.clip(foam, 0, 1) * face * gain)[:, None]
    rgb[i] += out
    # --- the neon sign along the top
    i, depth, face = st["sign"]
    hum = 0.35 + 0.15 * np.sin(into * 9) if soak else 0.25 + 0.3 * thump
    if act == "build":
        hum = 0.3 + 0.7 * (int(st["roll"] * 2) % 2) * st["rise"]
    rgb[i] = (((depth * 5) % 1.0 < 0.8) * face * (hum * (alive if hush else gain)))[:, None] * c["sock"]
    t = st["spin"]
    if t < 1.0:
        rgb += (c["suds"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("soap", c["suds"], 0.3 + 0.7 * thump)
    f.light("soak", c["water"], 1.0 if soak else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
