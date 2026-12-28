"""A bonito on the line, and somebody on the rocks trying to bring it in.

The sea is the floor of the cube, blue swell rolling round it with the bass. The fishing line is the thin white
light down the front right post, from the rod tip at the top corner into the water, and every kick is a tug that
runs down it. The reel is the top of the cube: yellow teeth that click round a notch each beat. The fish is the
silver flash in the water: each stab of the lead it darts along the floor to somewhere new.

In the breakdown the line goes slack and the float just bobs. The build is the bite: the reel winds faster and
faster and the fish is hauled up the post, fighting, higher with every turn. The line goes tight and still. The
drop is the fish running: it tears off round the bottom of the cube in fast laps, and the line swings round after
it, post by post, while the reel screams the other way. Every eight bars the fight changes: the fish turns and
runs back, and then it jumps, a silver arc up one post after another on every kick.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bonito (Original Mix)", "artist": "Dennis Cruz", "bpm": 123.0, "seconds": 328}
SWATCHES = {"sea": "#1450ff", "line": "#f4f8ff", "reel": "#ffc61a", "fish": "#9af0ff"}
KNOBS = {"swell": Knob(1.0, 0.0, 1.6), "fight": Knob(1.0, 0.4, 2.0)}
PADS = {"strike": Pad("fire", "fish"), "slack": Pad("hold", "sea")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (80, "build"), (96, "drop"), (192, "break"), (224, "build"), (240, "drop"), (288, "break"), (304, "build"), (320, "drop"), (368, "break"), (384, "build"), (400, "drop"), (656, "outro"))  # in beats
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
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)  # 1 is the front right
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, ((0.25 * np.pi - turn[floor]) % TAU) / TAU, face[floor]), roof=(roof, turn[roof] / TAU, face[roof]),
                 fish=0.1, to=0.1, dart=9.0, reel=0.0, run=0.0, swell=0.0, off=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    slack = f.pad["slack"].held or act == "break"
    loud = act in ("groove", "drop") and not slack
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not slack else -1
    st["dart"] += beats
    st["off"] += beats
    st["swell"] += beats * 0.25
    if act == "drop" and st["new"]:
        st["off"] = 0.0
    if (st["hero"].note and st["dart"] > 0.9 and act == "groove") or f.pad["strike"].pressed:
        st["dart"], st["to"] = 0.0, (st["to"] + 0.17 + 0.3 * (n % 3)) % 1.0
    if kind >= 0:
        st["run"] += beats * (0.25 + 0.35 * thump) * f.knob["fight"] * (-1 if kind == 1 else 1)
        st["fish"] = st["run"] % 1.0
    else:
        gap = (st["to"] - st["fish"] + 0.5) % 1.0 - 0.5
        st["fish"] = (st["fish"] + gap * (1 - np.exp(-beats / 0.15))) % 1.0
    st["reel"] += beats * ((0.03 + 0.2 * thump) if loud and kind < 0 else -0.6 if kind >= 0 else 0.0 if hush or slack else 0.1 + 1.2 * st["rise"] ** 2)
    gain = alive * (0.15 if hush else 1.0)

    # --- the sea, and the fish in it
    i, round_, face = st["floor"]
    swell = 0.5 + 0.5 * np.sin(TAU * (round_ * 3 - st["swell"]))
    out = (swell * face * ((0.5 + 0.5 * st["bass"]) * f.knob["swell"] * gain))[:, None] * c["sea"]
    if act != "build" and kind != 2:
        way = -1 if kind == 1 else 1
        behind = ((st["fish"] - round_) * way) % 1.0
        body = np.clip(1 - behind / (0.2 if kind >= 0 else 0.07), 0, 1) ** 0.6
        out += (c["fish"] - out) * (body * face * gain)[:, None]
    rgb[i] = out
    # --- the line, and what's on it
    i, tall, which, face = st["posts"]
    if kind >= 0:
        post_ = int(st["fish"] * 4 + 0.5) % 4  # the line swings round after the fish
    else:
        post_ = 1
    line = which == post_
    tug = np.clip(1 - np.abs(tall - (1.0 - 2.4 * st["kick"])) / 0.25, 0, 1) * (st["kick"] < 0.9) * loud
    bend = 0.6 + 0.4 * tug if not slack else 0.25 + 0.15 * np.sin(tall * 6 + into * 2)
    out = (line * bend * face * (alive if hush else gain))[:, None] * c["line"]
    lap = (tall < -0.62 + 0.14 * np.sin(st["swell"] * TAU + which * 1.6)) * ~line  # the swell against the rocks
    out += (lap * face * ((0.4 + 0.4 * st["bass"]) * f.knob["swell"] * gain))[:, None] * c["sea"]
    if act == "build":  # hauled up, fighting
        height = -1.0 + 1.7 * st["rise"] + 0.12 * np.sin(np.pi * st["roll"])
        caught = np.clip(1 - np.abs(tall - height) / 0.25, 0, 1) * line
        out += (c["fish"] - out) * (caught * face * (alive if hush else gain))[:, None]
        out += (((tall < height - 0.3) & ((tall * 5 + st["roll"] * 0.25) % 1.0 < 0.3) & ~line) * face * (0.5 * gain))[:, None] * c["sea"]
    if kind == 2:  # it jumps: an arc up one post after another
        t = min(1.0, st["kick"])
        arc = np.clip(1 - np.abs(tall - (-1.0 + 3.6 * t * (1 - t) * 2.0)) / 0.3, 0, 1) * (which == n % 4)
        out += (c["fish"] - out) * (arc * face * gain)[:, None]
        splash = (tall < -0.6 + 0.5 * thump) * (which != n % 4) * 0.7
        out += (splash * face * gain)[:, None] * c["sea"]
    rgb[i] = out
    # --- the reel
    i, turn, face = st["roof"]
    teeth = ((turn - st["reel"]) * 12) % 1.0 < 0.35
    level = 0.3 + 0.4 * thump if loud else 0.2 + 0.6 * st["rise"]
    rgb[i] = (teeth * face * (level * gain))[:, None] * c["reel"]
    t = st["off"]
    if t < 1.0:
        rgb += (c["fish"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("strike", c["fish"], 0.3 + 0.7 * thump)
    f.light("slack", c["sea"], 1.0 if slack else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
