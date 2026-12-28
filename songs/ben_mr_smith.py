"""Mr. Smith is a locksmith, and the cube is the lock he's picking.

Each post is one of the lock's four pins: a brass pin sitting on a steel one, with a gap between them. A thin red
line across all four posts is the height the gaps have to reach. Every kick his pick lifts the next pin, and you
see it jump towards the line and fall back. Each stab of the lead is a click: the pin he's lifting stays up, with
its gap on the line, and turns green. The bass is his other hand keeping the lock turning: brass stripes creeping
round the floor. When all four are set the lock turns, a white flash round the top, and the pins drop for the next
one.

In the breakdown he listens: one pin at a time, lifted slowly. In the build he rakes them, all four rattling up and
down faster and faster while the red line burns brighter. The drop is the door opening: every pin set and
pulsing green, and the whole lock turning round the floor and the top. Every eight bars there's another door: one
where the pins set one a kick, four kicks to a lock, and one where the bolts slide back along the top.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mr. Smith (Extended Mix)", "artist": "Roel", "bpm": 127.0, "seconds": 366}
SWATCHES = {"brass": "#ffb020", "steel": "#dfe8ff", "set": "#30e070", "line": "#ff2030"}
KNOBS = {"lift": Knob(1.0, 0.5, 1.5), "turn": Knob(1.0, 0.0, 2.0)}
PADS = {"click": Pad("fire", "set"), "rake": Pad("hold", "line")}
LINE = 0.25  # how high up a post the gaps have to be
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (192, "break"), (240, "build"), (256, "drop"), (384, "break"), (496, "build"), (512, "drop"), (768, "outro"))  # in beats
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
    pins = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & ~low & ~top & (x * sx > 0) & (z * sz > 0))
        pins.append((i, y[i], 1.0 if sz > 0 else 0.6))
    rails = np.flatnonzero((low | top) & ~post)
    return begin(Hero("stab", 350, 2200), pins=pins, rails=(rails, turn[rails], top[rails], np.where(np.abs(x[rails]) < 0.72, x[rails], z[rails]), face[rails]),
                 up=[0.0] * 4, lifted=[9.0] * 4, done=[False] * 4, at=0, click=9.0, turned=9.0, plug=0.0, open=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    rake = f.pad["rake"].held or act == "build"
    loud = act in ("groove", "drop") and not rake
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    for key in ("click", "turned", "open"):
        st[key] += beats
    st["lifted"] = [t + beats for t in st["lifted"]]
    if act == "drop" and st["new"]:
        st["open"], st["done"] = 0.0, [True] * 4
    if (loud and s.ear.beat and s.drive > 0.3) or (act == "break" and int(into / 2) != int((into - beats) / 2)):
        free = [k for k in range(4) if not st["done"][k]] or [0]
        st["at"] = free[n % len(free)]
        st["lifted"][st["at"]] = 0.0
        if kind == 1:  # this door's easy: a pin sets on every kick
            if all(st["done"]):
                st["done"], st["turned"] = [False] * 4, 0.0
            st["done"][n % 4] = True
    if ((st["hero"].note and st["click"] > 0.9 and act == "groove") or f.pad["click"].pressed) and not all(st["done"]):
        st["click"], st["done"][st["at"]] = 0.0, True
    if all(st["done"]) and act == "groove" and st["click"] > 2.0:  # it turns, and he starts on the next lock
        st["done"], st["turned"] = [False] * 4, 0.0
    if act in ("break", "build") and st["new"]:
        st["done"] = [False] * 4
    st["plug"] += beats * (0.1 + 0.35 * st["bass"] + (0.6 if act == "drop" else 0.0) + 2.0 * max(0.0, 1 - st["turned"])) * f.knob["turn"]
    gain = alive * (0.15 if hush else 1.0)

    # --- the lock turning: stripes round the floor and the top
    i, turn, high, along, face = st["rails"]
    stripe = (turn / TAU * 12 - st["plug"]) % 1.0 < 0.4
    level = np.where(high, 0.15 + 0.85 * max(0.0, 1 - st["turned"] / 1.5), 0.3 + 0.5 * st["bass"])
    if act == "drop":
        level = 0.45 + 0.4 * st["bass"]
    out = (stripe * face * (level * gain))[:, None] * c["brass"]
    if kind == 2:  # the bolts sliding back along the top on every kick
        bolt = high * (np.abs(along) < 0.75 - 0.55 * thump)
        out = np.where(bolt[:, None], (face * gain)[:, None] * c["steel"] * 0.85, out * ~high[:, None])
    flash = max(0.0, 1 - st["turned"] / 0.8)
    out += (c["steel"] - out) * (high * face * (flash * gain))[:, None]
    rgb[i] = out
    # --- the four pins
    for k, (i, tall, face) in enumerate(st["pins"]):
        if rake and not hush:  # all of them rattling, faster and faster
            want = 0.5 + 0.5 * np.sin(np.pi * st["roll"] + k * np.pi / 2)
        elif st["done"][k]:
            want = 1.0
        else:
            want = float(np.exp(-st["lifted"][k] / (0.3 if loud else 0.9))) * 0.85 * f.knob["lift"]
        st["up"][k] += (want - st["up"][k]) * (1 - np.exp(-beats / 0.06))
        gap = LINE - 0.55 * (1 - st["up"][k])  # the middle of the gap between the two pins
        steel = (tall < gap - 0.07) & (tall > gap - 0.75)
        brass = (tall > gap + 0.07) & (tall < gap + 0.6)
        ridge = 0.6 + 0.4 * ((tall * 8) % 1.0 < 0.5)
        set_ = st["done"][k] and not rake
        tone = c["set"] if set_ else c["brass"]
        show = (0.6 + 0.4 * thump) if set_ and act == "drop" else 0.8
        out = (brass * ridge * face * (show * gain))[:, None] * tone + (steel * ridge * face * (0.7 * gain))[:, None] * c["steel"]
        mark = np.abs(tall - LINE) < 0.035
        out += (c["line"] - out) * (mark * face * ((0.5 + 0.5 * st["rise"]) * (alive if hush else gain)))[:, None]
        rgb[i] = out
    t = st["open"]
    if t < 1.0:
        rgb += (c["set"] - rgb) * np.float32((1 - t) ** 2 * 0.45 * alive)
    f.light("click", c["set"], 0.3 + 0.7 * thump)
    f.light("rake", c["line"], 1.0 if rake else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
