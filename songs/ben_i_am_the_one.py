"""Four contenders and a winners' podium with only one top step.

Each post is a contender: a column of silver-blue light standing on the floor. They're all trying to be the
tallest. Every kick one of them pushes up, in turn, and then sags back, so the line of their tops is never still.
Whoever is tallest at that moment wears the crown: the gold corner at the top of their post, with gold spreading
along the bars from it. When the voice says I am the one, the leader's whole column turns gold for a moment and the
cameras go: white sparks along the floor.

In the breakdown they all sink low and wait. In the build one of them, at the front on the right, starts to climb
and doesn't stop, while the other three shrink and the cameras flash faster and faster. The drop is the top step:
that post is solid gold from floor to ceiling, beating with the kick, and the others bow to it. Every eight bars
the title changes hands: a new post is the one on every kick, round the cube, and then all four rise as one.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Am The One (Original Mix)", "artist": "Biscits, TOBEHONEST", "bpm": 127.0, "seconds": 355}
SWATCHES = {"contender": "#7aa8ff", "gold": "#ffc41a", "flash": "#f6f8ff", "ribbon": "#ff3a50"}
KNOBS = {"push": Knob(1.0, 0.4, 1.6), "cameras": Knob(1.0, 0.0, 2.5)}
PADS = {"claim": Pad("fire", "gold"), "wait": Pad("hold", "contender")}
ORDER = (1, 3, 0, 2)
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.25  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (128, "break"), (144, "build"), (160, "drop"), (224, "break"), (272, "build"), (288, "drop"), (384, "break"), (464, "build"), (480, "drop"), (704, "outro"))  # in beats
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
    cols = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0) & ~top)
        j = np.flatnonzero(top & (np.abs(x - sx) + np.abs(z - sz) < 1.1))
        cols.append((i, y[i], j, 1 - (np.abs(x[j] - sx) + np.abs(z[j] - sz)) / 1.1, 1.0 if sz > 0 else 0.6))
    floor = np.flatnonzero(low & ~post)
    return begin(Hero("voice", 260, 1400), cols=cols, floor=(floor, face[floor]),
                 grain=np.random.default_rng(39).random(len(floor)).astype(np.float32),
                 tall=[-0.2] * 4, push=[9.0] * 4, claim=9.0, won=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    wait = f.pad["wait"].held or act == "break"
    loud = act in ("groove", "drop") and not wait
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not wait else -1
    st["push"] = [t + beats for t in st["push"]]
    st["claim"] += beats
    st["won"] += beats
    if act == "drop" and st["new"]:
        st["won"] = 0.0
    if loud and s.ear.beat:
        st["push"][ORDER[n % 4]] = 0.0
    if (st["hero"].note and st["claim"] > 3.5 and act != "drop") or f.pad["claim"].pressed:
        st["claim"] = 0.0
    for k in range(4):
        up = float(np.exp(-st["push"][k] / 1.6))
        if kind == 0:
            want = 1.0 if k == 1 else -0.5 + 0.5 * thump
        elif kind == 1:
            want = 1.0 if k == ORDER[n % 4] else -0.6
        elif kind == 2:
            want = -0.2 + 1.2 * thump
        elif act == "build":
            want = -0.6 + 1.6 * st["rise"] if k == 1 else -0.3 - 0.5 * st["rise"]
        else:
            want = (-0.75 if wait else -0.45 + 0.25 * (k % 2)) + 1.1 * up * f.knob["push"] * loud
        st["tall"][k] += (want - st["tall"][k]) * (1 - np.exp(-beats / 0.12))
    lead = int(np.argmax(st["tall"]))
    claim = max(0.0, 1 - st["claim"] / 1.5)
    gain = alive * (0.15 if hush else 1.0)

    for k, (i, tall, j, near_, face) in enumerate(st["cols"]):
        one = k == lead and act != "break"
        body = np.clip((st["tall"][k] - tall) * 9, 0, 1) * (0.55 + 0.45 * ((tall * 5 - into * 0.5) % 1.0 < 0.6))
        gold = (one and (claim > 0 or act == "drop")) or kind == 2
        tone = c["gold"] if gold else c["contender"]
        out = (body * face * ((0.65 + 0.35 * thump) * (alive if hush and one else gain)))[:, None] * tone
        sash = np.abs(tall - (st["tall"][k] - 0.25)) < 0.05
        out += (c["ribbon"] - out) * (sash * face * gain * (0.9 if one else 0.0))[:, None]
        rgb[i] = out
        crown = np.clip(near_ * (2.2 if one else 0.0) - 1.0 + (0.6 + 0.4 * thump), 0, 1) if one else near_ * 0
        rgb[j] = np.maximum(rgb[j], (crown * face * (alive if hush else gain))[:, None] * c["gold"])
    # --- the cameras
    i, face = st["floor"]
    rate = 0.05 + 0.25 * claim + 0.3 * st["rise"] + (0.12 if act == "drop" else 0.0)
    step = st["roll"] if act == "build" else n + np.floor(st["kick"] * 2) * 0.5
    snap = ((st["grain"] * 61 + step * 0.37) % 1.0 < rate * 0.3 * f.knob["cameras"])
    base = ((st["grain"] * 13) % 1.0 < 0.4) * (0.2 + 0.4 * st["bass"])
    out = (base * face * gain)[:, None] * c["contender"]
    out += (c["flash"] - out) * (snap * face * gain)[:, None]
    rgb[i] = out
    t = st["won"]
    if t < 1.0:
        rgb += (c["gold"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("claim", c["gold"], 0.3 + 0.7 * thump)
    f.light("wait", c["contender"], 1.0 if wait else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
