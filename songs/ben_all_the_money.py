"""A penny pusher in a seaside arcade, with all the money sitting right on the edge.

The top bar at the front of the cube is the shelf, crowded with gold coins. Every kick the pusher shoves them: the
whole row shuffles a step towards the right-hand end. Each stab of the lead is somebody feeding the slot: a copper
coin drops down the front left post, bounces, and joins the row. When the row gets too long, the coin on the end
tips over the edge, falls down the front right post and lands in the tray: the floor, which fills with gold from
that corner. The machine's own lights run round the back in pink, in time with the bass.

In the breakdown the pusher slides in and out and nothing falls. In the build the coins pile up and hang over the
edge: the row creeps on, the end of it shakes, coins rain into the slot faster and faster. Then the drop: the lot
goes over. Coins pour down every post on every kick and the tray overflows, gold racing round the floor. Every
eight bars it pays out again: two posts at a time, and then silver mixed in with the gold.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All the Money", "artist": "Casa Mata", "bpm": 120.0, "seconds": 243}
SWATCHES = {"gold": "#ffc41a", "copper": "#ff6a28", "neon": "#ff38b0", "silver": "#eef6ff"}
KNOBS = {"push": Knob(1.0, 0.3, 2.0), "neon": Knob(1.0, 0.0, 1.6)}
PADS = {"coin": Pad("fire", "copper"), "tilt": Pad("hold", "neon")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.06  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (128, "break"), (208, "build"), (228, "drop"), (320, "break"), (400, "build"), (420, "drop"))  # in beats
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
    shelf = np.flatnonzero(top & (z > 0.72))
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    tray = np.flatnonzero(low)
    back = np.flatnonzero(top & (z <= 0.72))
    return begin(Hero("stab", 350, 2400), shelf=(shelf, x[shelf]), posts=(posts, y[posts], which, face[posts]),
                 tray=(tray, (np.abs(x[tray] - 1) + np.abs(z[tray] - 1)) / 4, turn[tray] / TAU, face[tray]),
                 back=(back, turn[back] / TAU, face[back]), grain=np.random.default_rng(47).random(len(posts)).astype(np.float32),
                 shift=0.0, fed=9.0, fell=9.0, row=5.0, won=0.4, pay=9.0, run=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    tilt = f.pad["tilt"].held
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    for key in ("fed", "fell", "pay"):
        st[key] += beats
    if act == "drop" and st["new"]:
        st["pay"] = 0.0
    if (st["hero"].note and st["fed"] > 0.9 and act == "groove") or f.pad["coin"].pressed or (act == "build" and st["tick"] and int(st["roll"]) % 2 == 0):
        st["fed"], st["row"] = 0.0, st["row"] + 1
    if (st["row"] > 9 and act == "groove" and s.ear.beat) or (tilt and s.ear.beat):
        st["row"], st["fell"], st["won"] = max(4.0, st["row"] - 2), 0.0, min(1.0, st["won"] + 0.12)
    if act == "groove" and st["new"]:
        st["won"] = 0.4
    st["shift"] += beats * (0.1 + 0.9 * thump) * f.knob["push"] * (loud or act == "build")
    st["run"] += beats * (0.5 if act == "drop" else 0.0)
    gain = alive * (0.15 if hush else 1.0)
    rise = st["rise"]

    # --- the shelf of coins
    i, across = st["shelf"]
    place = (across + 0.8) / 1.6  # 0 at the left end, 1 at the edge
    full = min(1.0, st["row"] / 10) if act != "build" else 0.5 + 0.5 * rise
    coins = ((place * 12 - st["shift"]) % 1.0 < 0.62) & (place > 1 - full) & (place <= 1.0)
    shake = (place > 0.85) * (0.5 + 0.5 * np.sin(np.pi * st["roll"] * 2)) * rise
    level = 0.7 + 0.3 * thump - 0.4 * shake
    rgb[i] = (coins * level * (alive if hush else gain))[:, None] * c["gold"]
    pusher = (place < 0.1 + 0.08 * thump) & (place > 0.0)
    rgb[i[pusher]] = c["neon"] * (0.8 * gain)
    # --- the posts: the slot, the drop off the edge, and the payout
    i, tall, which, face = st["posts"]
    out = np.zeros((len(i), 3), np.float32)
    t = st["fed"]
    if t < 0.6:
        fall = 1.0 - 3.2 * t if t < 0.4 else -0.3 + 32 * (t - 0.4) * (0.6 - t)
        out += (np.clip(1 - np.abs(tall - fall) / 0.12, 0, 1) * (which == 0) * face * gain)[:, None] * c["copper"]
    t = st["fell"]
    if t < 0.6:
        out += (np.clip(1 - np.abs(tall - (1.0 - 3.6 * t)) / 0.16, 0, 1) * (which == 1) * face * gain)[:, None] * c["gold"]
    if kind >= 0:
        on = (which % 2 == n % 2) if kind == 1 else True
        pour = (st["grain"] < 0.55) * (((tall + st["grain"] * 2 + st["run"] * 1.6 + 0.5 * st["kick"]) % 0.5) < 0.1) * on
        tone = np.where(((st["grain"] * 7 % 1.0 < 0.35) & (kind == 2))[:, None], c["silver"], c["gold"])
        out = (pour * (0.6 + 0.4 * thump) * face * gain)[:, None] * tone
    else:  # the cabinet
        out += ((which >= 2) * ((tall * 5 - into * 0.25) % 1.0 < 0.4) * face * ((0.3 + 0.4 * st["bass"]) * f.knob["neon"] * gain))[:, None] * c["neon"]
    if act == "build":
        slot = (st["grain"] < 0.3) * (((tall + st["grain"] * 2 + st["roll"] * 0.25) % 0.5) < 0.07) * (which == 0)
        out += (slot * face * gain)[:, None] * c["copper"]
    rgb[i] = out
    # --- the tray
    i, away, turn, face = st["tray"]
    if kind >= 0:
        heap = ((turn * 20 - st["run"] * 2) % 1.0 < 0.6) * (0.5 + 0.5 * thump)
    else:
        heap = (away < st["won"] * (1 - 0.5 * (act == "break"))) * ((away * 30) % 1.0 < 0.62) * (0.6 + 0.4 * st["bass"])
    rgb[i] = (heap * face * gain)[:, None] * c["gold"]
    # --- the machine's lights
    i, turn, face = st["back"]
    chase = ((turn * 10 - into * 0.25) % 1.0 < 0.4) * (0.25 + 0.5 * st["bass"] + 0.5 * rise) * f.knob["neon"]
    rgb[i] = (chase * face * gain)[:, None] * c["neon"]
    t = st["pay"]
    if t < 1.0:
        rgb += (c["gold"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("coin", c["copper"], 0.3 + 0.7 * thump)
    f.light("tilt", c["neon"], 1.0 if tilt else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
