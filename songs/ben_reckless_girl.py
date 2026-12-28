"""A girl on a unicycle who will not be told to be careful.

The front of the cube is her wheel. Its pink spokes go round the four front edges, and every kick is a shove on
the pedals that jerks them on; its shadow turns the other way round the back. She's the white figure up on the top bar at the front, and she's never quite
balanced: she tips left, then right, and the wheel rolls after her to catch up. The road is the floor, teal dashes
sliding past with the bass. Each sung line she throws a yellow juggling club up one of the back posts and it comes
down the other.

This song keeps winding up and letting go, so she does too. Every build she pedals faster and wobbles wider, with
the clubs coming quicker. Every drop is a new trick: flat out forwards, then backwards, then a second wheel going
the other way round the back of the cube, then spinning on the spot, with the spokes running round the floor and
the top instead.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Reckless Girl (Midnight Extended Mix)", "artist": "Dutchican Soul, Greg Van Bueren", "bpm": 125.0, "seconds": 343}
SWATCHES = {"wheel": "#ff2d90", "girl": "#fff4fa", "road": "#10b8c8", "club": "#ffd020"}
KNOBS = {"wobble": Knob(1.0, 0.3, 2.0), "spokes": Knob(1.0, 0.5, 2.0)}
PADS = {"throw": Pad("fire", "club"), "brake": Pad("hold", "road")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (48, "build"), (64, "drop"), (112, "build"), (128, "drop"), (176, "build"), (192, "drop"), (240, "build"), (256, "drop"), (304, "break"), (432, "build"), (448, "drop"), (496, "build"), (512, "drop"), (560, "build"), (576, "drop"), (688, "outro"))  # in beats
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
    wheels = []
    for sz in (1, -1):
        i = np.flatnonzero(z * sz > 0.72)
        a, b = x[i] * sz, y[i]
        rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))
        wheels.append((i, (rim / 8).astype(np.float32), a, b > 0.8, 1.0 if sz > 0 else 0.6))
    rails = np.flatnonzero((low | top) & (np.abs(z) < 0.72))
    back = np.flatnonzero(post & (z < 0) & ~low & ~top)
    flat = np.flatnonzero(low | top)
    return begin(Hero("voice", 260, 1400), wheels=wheels, rails=(rails, z[rails], low[rails], face[rails]),
                 back=(back, y[back], x[back] > 0, face[back]), flat=(flat, turn[flat] / TAU, face[flat]),
                 spin=0.0, tip=0.0, at=0.0, club=9.0, side=0, road=0.0, off=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    brake = f.pad["brake"].held
    loud = act in ("groove", "drop") and not brake
    hush = act == "build" and togo < 1.1
    kind = (nth - 1) % 4 if act == "drop" and not brake else -1
    st["club"] += beats
    st["off"] += beats
    if act == "drop" and st["new"]:
        st["off"] = 0.0
    every = 0.9 if act == "build" and st["rise"] > 0.5 else 1.9
    if (st["hero"].note and st["club"] > every) or f.pad["throw"].pressed or (act == "build" and st["tick"] and st["club"] > every):
        st["club"], st["side"] = 0.0, 1 - st["side"]
    # --- how fast the wheel turns, and how she tips
    pace = (0.03 + 0.22 * thump) if loud else 0.0 if hush or brake else 0.03 + 0.3 * st["rise"] ** 2 if act == "build" else 0.02
    if kind >= 0:
        pace = (0.06 + 0.3 * thump) * (-1 if kind == 1 else 1)
    st["spin"] += beats * pace
    st["road"] += beats * pace * 4
    want = np.sin(np.pi * n / 2 + 0.6) * 0.45 if loud else np.sin(np.pi * st["roll"] / 2) * (0.25 + 0.6 * st["rise"]) if act == "build" and not hush else 0.0
    st["tip"] += (want * f.knob["wobble"] - st["tip"]) * (1 - np.exp(-beats / 0.25))
    st["at"] += (st["tip"] - st["at"]) * (1 - np.exp(-beats / 1.2))  # the wheel rolls after her
    gain = alive * (0.15 if hush else 1.0)
    count = int(round(6 * f.knob["spokes"]))

    # --- the wheels
    for k, (i, rim, across, bar, face) in enumerate(st["wheels"]):
        on = (k == 0 and kind != 3) or kind == 2
        spoke = ((rim - st["spin"] * (1 if k == 0 else -1) - st["at"] * 0.1) * count) % 1.0
        show = (spoke < 0.34) * (0.55 + 0.45 * thump) * (1.0 if on else 0.0 if kind == 3 else 0.45)
        out = (show * face * gain)[:, None] * c["wheel"]
        if k == 0:  # the girl, on the top bar
            girl = np.clip((0.2 - np.abs(across - 0.75 * np.clip(st["tip"] * 1.3, -1, 1))) * 12, 0, 1) * bar
            out += (c["girl"] - out) * (girl * (alive if hush else gain))[:, None]
        rgb[i] = out
    # --- the road going past
    i, depth, low, face = st["rails"]
    dash = ((depth * 3 + st["road"]) % 1.0 < 0.4) * low * (0.3 + 0.5 * st["bass"])
    rgb[i] = (dash * face * gain)[:, None] * c["road"]
    if kind == 3:  # spinning on the spot: the spokes go round the floor and the top
        i, turn, face = st["flat"]
        rgb[i] = (((turn - st["spin"]) * count % 1.0 < 0.34) * face * ((0.55 + 0.45 * thump) * gain))[:, None] * c["wheel"]
    # --- the clubs: up one back post, down the other
    i, tall, right, face = st["back"]
    t = st["club"] / 2.0
    if t < 1.0:
        up = right == bool(st["side"])
        height = np.where(up, -1.0 + 4.2 * t, 1.0 - 4.2 * (t - 0.5))
        club = np.clip(1 - np.abs(tall - height) / 0.22, 0, 1) * (up == (t < 0.5))
        rgb[i] = (club * face * gain)[:, None] * c["club"]
    t = st["off"]
    if t < 1.0:
        rgb += (c["girl"] - rgb) * np.float32((1 - t) ** 2 * 0.45 * alive)
    f.light("throw", c["club"], 0.3 + 0.7 * thump)
    f.light("brake", c["road"], 1.0 if brake else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
