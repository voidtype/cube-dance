"""A hot tub on a cold night, with the jets on.

The water is the bottom half of the cube: aqua light on the floor and halfway up every post, with a bright line
along its surface that rocks gently with the bass. The jets are in the four corners. Every kick they fire, and a
burst of white bubbles races up through the water in each post and pops at the surface. Above the water it's dark
except for the steam, pale wisps drifting slowly round the top of the cube. When the voice comes in, the lights
under the water turn from aqua to warm pink, starting at the front and spreading to the back, and then fade again.

In the breakdown the jets are off and the water goes still. In the build somebody turns the dial: the bubbles come
faster and faster, the water creeps up the posts and the steam thickens. The drop is full power: the bubbles go
right to the top of the cube and the surface jumps on every kick. Every eight bars the tub changes: the lights
stay pink, and then the jets take turns, round and round, like a whirlpool.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feels So Good", "artist": "Arielle Free", "bpm": 124.0, "seconds": 219}
SWATCHES = {"water": "#12d6d0", "warm": "#ff4a9c", "bubble": "#f4fcff", "steam": "#b8a8ff"}
KNOBS = {"jets": Knob(1.0, 0.0, 2.0), "depth": Knob(1.0, 0.6, 1.4)}
PADS = {"glow": Pad("fire", "warm"), "still": Pad("hold", "water")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.02  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (80, "build"), (104, "drop"), (144, "build"), (168, "drop"), (224, "break"), (320, "build"), (336, "drop"))  # in beats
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
    posts = np.flatnonzero(post & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor = np.flatnonzero(low & ~post)
    roof = np.flatnonzero(top)
    return begin(Hero("voice", 260, 1400), posts=(posts, y[posts], which, x[posts], z[posts], face[posts]),
                 floor=(floor, z[floor], turn[floor], face[floor]), roof=(roof, turn[roof] / TAU, face[roof]),
                 grain=np.random.default_rng(41).random(len(posts)).astype(np.float32),
                 glow=9.0, fizz=0.0, drift=0.0, rock=0.0, full=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    off = f.pad["still"].held or act == "break"
    loud = act in ("groove", "drop") and not off
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not off else -1
    st["glow"] += beats
    st["full"] += beats
    st["drift"] += beats * 0.06
    st["rock"] += beats * 0.4
    st["fizz"] += beats * (1.0 + 1.5 * thump * loud + 4.0 * st["rise"] + (1.5 if act == "drop" else 0.0))
    if act == "drop" and st["new"]:
        st["full"] = 0.0
    if (st["hero"].note and st["glow"] > 5.0 and act != "drop") or f.pad["glow"].pressed:
        st["glow"] = 0.0
    g = st["glow"]
    gain = alive * (0.15 if hush else 1.0)
    level = (-0.1 + 0.5 * st["rise"] + (0.12 * thump if act == "drop" else 0.0)) * f.knob["depth"]

    # --- the posts: water, its surface, and the bubbles
    i, tall, which, across, depth, face = st["posts"]
    top_ = level + 0.07 * np.sin(st["rock"] * TAU * 0.25) * across * (1 + 2 * st["bass"])
    wet = np.clip((top_ - tall) * 9, 0, 1)
    pink = np.clip((g * 1.2 - (1 - depth) * 0.5) * 2, 0, 1) * np.clip(2.5 - g / 2.0, 0, 1) if kind != 1 else 1.0
    tone = c["water"] + (c["warm"] - c["water"]) * np.asarray(pink, np.float32).reshape(-1, 1)
    out = (wet * (0.6 + 0.25 * np.sin(tall * 11 + st["rock"] * 5)) * face * gain)[:, None] * tone
    surf = np.clip(1 - np.abs(tall - top_) / 0.06, 0, 1)
    out += (c["bubble"] * 0.8 - out) * (surf * face * gain * 0.8)[:, None]
    on = (which == n % 4) if kind == 2 else True
    reach = 1.05 if act == "drop" else top_
    k = st["kick"] if loud else (st["roll"] % 1.0)
    burst = (st["grain"] < 0.45 * f.knob["jets"]) * (((tall - st["grain"] * 0.6 - st["fizz"] * 0.5) % 0.4) < 0.07) * (tall < reach) * on
    strong = np.exp(-k / 0.5) if loud or act == "build" else 0.0
    out += (c["bubble"] - out) * (burst * strong * face * gain * (0.0 if off else 1.0))[:, None]
    rgb[i] = out
    # --- the floor of the tub
    i, depth, turn, face = st["floor"]
    pink = np.clip((g * 1.2 - (1 - depth) * 0.5) * 2, 0, 1) * np.clip(2.5 - g / 2.0, 0, 1) if kind != 1 else 1.0
    tone = c["water"] + (c["warm"] - c["water"]) * np.asarray(pink, np.float32).reshape(-1, 1)
    shimmer = 0.5 + 0.5 * np.sin(turn * 5 + st["rock"] * 3) * np.sin(turn * 3 - st["rock"] * 2)
    rgb[i] = (shimmer * face * ((0.35 + 0.45 * st["bass"]) * gain))[:, None] * tone
    # --- the steam
    i, turn, face = st["roof"]
    wisp = np.clip(np.sin(TAU * (turn * 2 - st["drift"])) + np.sin(TAU * (turn * 5 + st["drift"] * 2)) * 0.6 - 0.4 + 0.9 * st["rise"], 0, 1)
    rgb[i] = (wisp * face * ((0.3 + 0.3 * thump * loud + 0.5 * st["rise"]) * (alive if hush else gain)))[:, None] * c["steam"]
    t = st["full"]
    if t < 1.0:
        rgb += (c["bubble"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("glow", c["warm"], 0.3 + 0.7 * thump)
    f.light("still", c["water"], 1.0 if off else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
