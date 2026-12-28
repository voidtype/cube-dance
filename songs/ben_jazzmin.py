"""A double bass in a small jazz club, played by somebody who's been doing it for forty years.

The four posts are its four strings, thick and amber. A string that's been plucked shivers: bright bands stand
along it, blur, and die away over a couple of beats. The kick is the walking bass line, a pluck on every beat,
moving from string to string the way a hand walks across them. Each stab of the lead is a finger pressed on the
string that's sounding: a white point, higher for a higher note, and the string only shivers below it. The body of
the bass is the floor, a dark red glow that swells with the low notes, and the smoky blue of the club hangs round
the top.

In the breakdown he picks up the bow, and one string hums a long steady note. In the build the bow saws back and
forth along the top bar, faster and faster, and all four strings ring with more and more bands. He lifts it off.
The drop is the bass slapped: strings in pairs, hard, on every kick. Every eight bars the line changes: one string
a beat, walking round the cube, and then a slide, the finger running right up every string.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jazzmin (Extended Mix)", "artist": "Bonafique, KADI (IL)", "bpm": 124.0, "seconds": 350}
SWATCHES = {"string": "#ffa01e", "finger": "#f6f8ff", "wood": "#d02418", "club": "#3058ff"}
KNOBS = {"ring": Knob(1.0, 0.4, 2.5), "smoke": Knob(1.0, 0.0, 1.6)}
PADS = {"pluck": Pad("fire", "string"), "bow": Pad("hold", "club")}
WALK = (0, 2, 1, 3, 0, 1, 2, 3)
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.08  # seconds to the first beat
PLAN = ((0, "groove"), (112, "build"), (128, "drop"), (224, "break"), (240, "build"), (260, "drop"), (400, "break"), (512, "build"), (532, "drop"), (704, "outro"))  # in beats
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
    strings = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0) & ~low & ~top)
        strings.append((i, (y[i] + 0.8) / 1.6, 1.0 if sz > 0 else 0.6))
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    return begin(Hero("stab", 200, 1600), strings=strings, floor=(floor, turn[floor], face[floor]),
                 roof=(roof, x[roof], z[roof] > 0.72, turn[roof] / TAU, face[roof]),
                 plucked=[9.0] * 4, stop=[1.0] * 4, last=0, said=9.0, slap=9.0, clock=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    bow = f.pad["bow"].held or act == "break"
    loud = act in ("groove", "drop") and not bow
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not bow else -1
    st["plucked"] = [t + beats for t in st["plucked"]]
    st["said"] += beats
    st["slap"] += beats
    st["clock"] += beats
    if act == "drop" and st["new"]:
        st["slap"] = 0.0
    hero = st["hero"]
    if (loud and s.ear.beat) or f.pad["pluck"].pressed:
        who = ((0, 1) if n % 2 == 0 else (2, 3)) if kind == 0 else (n % 4,) if kind == 1 else (0, 1, 2, 3) if kind == 2 else (WALK[n % 8],)
        for k in who:
            st["plucked"][k], st["stop"][k] = 0.0, 1.0
        st["last"] = who[0]
    if hero.note and st["said"] > 0.45 and act != "drop":
        st["said"] = 0.0
        pitch = float(np.clip(np.log2(max(hero.pitch or 400.0, 200.0) / 200.0) / 3.0, 0, 1))
        st["stop"][st["last"]] = 0.9 - 0.5 * pitch
    gain = alive * (0.15 if hush else 1.0)

    for k, (i, along, face) in enumerate(st["strings"]):
        t = st["plucked"][k]
        ring = float(np.exp(-t / (1.2 * f.knob["ring"])))
        stop = st["stop"][k]
        bands = 3
        if bow and k == 1:
            ring, stop = 0.7 + 0.1 * np.sin(st["clock"] * 3), 1.0
        if act == "build" and not hush:
            ring, stop, bands = 0.35 + 0.65 * st["rise"], 1.0, 2 + int(st["rise"] * 5.99)
        if kind == 2:
            stop = 0.15 + 0.85 * min(1.0, st["kick"] * 1.2)
        free = along < stop
        shape = np.abs(np.sin(np.pi * bands * along / max(stop, 0.1)))
        blur = 0.5 + 0.5 * np.sin(st["clock"] * 11 + k * 1.6 + along * 9)  # it shivers
        wave = np.clip(shape * (1.0 + 0.3 * blur * ring) - (1 - ring) * 0.8, 0, 1)
        out = (np.maximum(wave * free, 0.16 * ((along * 12) % 1.0 < 0.4)) * face * (alive if hush else gain))[:, None] * c["string"]
        press = np.clip(1 - np.abs(along - stop) / 0.045, 0, 1) * (stop < 0.97) * (ring > 0.1)
        out += (c["finger"] - out) * (press * face * gain)[:, None]
        rgb[i] = out
    # --- the body of the bass
    i, turn, face = st["floor"]
    grainy = 0.6 + 0.4 * np.sin(turn * 7)
    rgb[i] = (grainy * face * ((0.3 + 0.6 * st["bass"] + (0.3 * thump if act == "drop" else 0.0)) * gain))[:, None] * c["wood"]
    # --- the club, and the bow
    i, across, front, turn, face = st["roof"]
    smoke = np.clip(np.sin(TAU * (turn * 2 - st["clock"] * 0.03)) * 0.5 + 0.35, 0, 1) * (0.35 + 0.25 * st["bass"]) * f.knob["smoke"]
    out = (smoke * face * gain)[:, None] * c["club"]
    if bow or act == "build":
        at = 0.65 * np.sin(st["clock"] * 0.8) if bow else 0.65 * np.sin(np.pi * st["roll"] / 2)
        hair = front * (np.abs(across - at) < 0.35)
        out[hair] = c["finger"] * (0.8 * (alive if hush else gain))
    rgb[i] = out
    t = st["slap"]
    if t < 1.0:
        rgb += (c["string"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("pluck", c["string"], 0.3 + 0.7 * thump)
    f.light("bow", c["club"], 1.0 if bow else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
