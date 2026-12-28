"""Driving through a city in the rain at night, past people you'll never meet.

The front of the cube is the windscreen. Rain collects on it in blue specks, and one wiper sweeps across from the
bottom of the glass and clears them, so the picture keeps filling up and being wiped clean. Every kick is the
wiper reaching the end of its sweep. The strangers are the other cars: each riff of the lead sends a pair of
warm headlights down the right-hand side of the cube towards you, and red tail lights away down the left. The
bass is how hard it's raining.

In the breakdowns you're stopped at a red light: the top of the windscreen glows red, and the wiper only moves now
and then. In the build the wiper speeds up, more and more cars go by, and the light goes to red and amber. The
drop is the green light. It pours, the wiper goes at double speed, and the street lamps start to pass overhead, a
bar of amber running back along the top of the cube every two beats. In the second drop the traffic is twice as
thick, and from the third the lamps pass twice as fast.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strangers (Original Mix)", "artist": "Samo", "bpm": 123.0, "seconds": 349}
SWATCHES = {"rain": "#58a0ff", "lamps": "#ffd890", "tail": "#ff2030", "go": "#20e870"}
KNOBS = {"rain": Knob(1.0, 0.2, 2.5), "traffic": Knob(1.0, 0.0, 2.0)}
PADS = {"car": Pad("fire", "lamps"), "pour": Pad("hold", "rain")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.07  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (96, "break"), (112, "build"), (128, "drop"), (176, "build"), (192, "drop"), (224, "break"), (240, "build"), (256, "drop"), (336, "break"), (432, "build"), (448, "drop"), (560, "build"), (576, "drop"), (672, "outro"))  # in beats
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
    glass = np.flatnonzero(z > 0.72)
    road = np.flatnonzero(low & (np.abs(x) > 0.72) & (np.abs(z) < 0.9))
    roof = np.flatnonzero(top & (z < 0.72))
    return begin(Hero("stab", 350, 2200), glass=(glass, np.arctan2(x[glass], y[glass] + 1.25).astype(np.float32), y[glass] > 0.8),
                 wet=np.zeros(len(glass), np.float32), rng=np.random.default_rng(11),
                 road=(road, z[road], x[road] > 0), roof=(roof, z[roof], face[roof]),
                 blade=-0.7, swept=0.0, cars=[], sent=9.0, green=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    pour = act == "drop" or f.pad["pour"].held
    loud = act == "groove" or pour
    hush = act == "build" and togo < 1.1
    st["sent"] += beats
    st["green"] += beats
    if act == "drop" and st["new"]:
        st["green"] = 0.0
    if (st["hero"].note and st["sent"] > 1.0 and act != "intro") or f.pad["car"].pressed or (pour and s.ear.beat and n % (1 if nth == 2 else 2) == 0) or (st["tick"] and int(st["roll"]) % 2 == 0):
        st["sent"] = 0.0
        st["cars"].append(0.0)
    gain = alive * (0.2 if hush else 1.0)

    # --- the wiper: at one end of its sweep on each kick (each beat in the pour, every other one before)
    if loud:
        st["swept"] = (n + min(1.0, st["kick"])) * (1.0 if pour else 0.5)
    elif not hush:
        st["swept"] += beats * (0.25 + 0.75 * st["rise"]) if act == "build" else beats / 4 * (1.0 if into % 8 < 4 else 0.0)
    angle = -0.72 * np.cos(np.pi * st["swept"])
    i, slant, high = st["glass"]
    lo, hi = min(angle, st["blade"]) - 0.04, max(angle, st["blade"]) + 0.04
    st["blade"] = angle
    # --- the rain: it lands, and the wiper takes it off
    wet = st["wet"]
    rate = (1.1 if pour else 0.45 if loud else 0.25) * (0.4 + 0.9 * st["bass"] + 0.3 * (not loud)) * f.knob["rain"]
    wet[st["rng"].random(len(wet)) < rate * beats * 0.5] = 1.0
    wet[(slant > lo) & (slant < hi)] = 0.0
    rgb[i] = (wet * (0.75 * gain))[:, None] * c["rain"]
    blade = np.clip(1 - np.abs(slant - angle) / 0.07, 0, 1)
    rgb[i] += (c["lamps"] * 0.9 - rgb[i]) * (blade * gain)[:, None]
    if act in ("break", "build"):  # stopped at the lights
        rgb[i] += (c["tail"] - rgb[i]) * (high * (0.55 + 0.25 * np.sin(into * np.pi / 2) ** 2) * gain)[:, None]
        if st["rise"] > 0.5:  # red and amber
            rgb[i] += (c["lamps"] - rgb[i]) * (high * (np.abs(slant) < 0.35) * (0.5 + 0.5 * (st["roll"] % 1.0 < 0.5)) * gain)[:, None]

    # --- the strangers: headlights coming down the right, tail lights going away down the left
    i, depth, right = st["road"]
    st["cars"] = [t + beats for t in st["cars"] if t < 2.5]
    for t in st["cars"]:
        at = -1.0 + 0.9 * t
        beam = (blob(depth, at, 0.13) + blob(depth, at - 0.3, 0.13)) * right
        rgb[i] += (c["lamps"] - rgb[i]) * (np.clip(beam, 0, 1) * f.knob["traffic"] * gain * s.hero_light)[:, None]
        red = (blob(depth, -at, 0.11) + blob(depth, -at + 0.26, 0.11)) * ~right
        rgb[i] += (c["tail"] - rgb[i]) * (np.clip(red, 0, 1) * 0.8 * f.knob["traffic"] * gain * s.hero_light)[:, None]
    # --- street lamps passing overhead once it's moving
    if pour:
        i, depth, face = st["roof"]
        passing = blob(depth, 0.9 - 2.2 * ((n + min(1.0, st["kick"])) / (1 if nth >= 3 else 2) % 1.0), 0.3)
        rgb[i] = (passing * face * (0.8 * gain))[:, None] * c["lamps"]
    t = st["green"]
    if t < 1.5:
        i, slant, high = st["glass"]
        rgb[i] += (c["go"] - rgb[i]) * (high * (1 - t / 1.5) * alive)[:, None]
    f.light("car", c["lamps"], 0.3 + 0.7 * thump)
    f.light("pour", c["rain"], 1.0 if pour else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
