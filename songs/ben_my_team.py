"""A four-man bobsleigh team, and the one run they've trained all year for.

The sled is on the front floor rail: a blue shell with the four of them in it, four red helmets in a row. The ice
goes past underneath as pale dashes streaming along the floor, faster with the bass, with the walls of the
track low on every post. Every kick they bob: the
helmets duck one after another from the front of the sled to the back. Every two bars there's a corner, and the
sled rides up the wall: it swings off the rail and up one of the front posts, then back down. When the voice
shouts, the whole team answers, a red pulse out along the floor from the sled.

In the breakdown they stand at the top and breathe. The build is the push start: the helmets jump in one at a
time, the ice starts to move and gets faster and faster, and the walls of the track climb the posts. The drop is
the run: the sled laps the whole floor of the cube flat out, with ice spraying up each post as it passes. Every
eight bars the track changes: up on the banking round the top of the cube, and then a yellow sled racing them the
other way.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "My Team (Extended Mix)", "artist": "Thi Calista, Pedroz (BR)", "bpm": 130.0, "seconds": 339}
SWATCHES = {"ice": "#b8ecff", "sled": "#2456ff", "team": "#ff2838", "rival": "#ffd21e"}
KNOBS = {"speed": Knob(1.0, 0.4, 1.8), "ice": Knob(1.0, 0.0, 1.6)}
PADS = {"shout": Pad("fire", "team"), "breathe": Pad("hold", "ice")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.02  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (192, "break"), (240, "build"), (256, "drop"), (384, "break"), (464, "build"), (480, "drop"), (592, "build"), (608, "drop"), (672, "outro"))  # in beats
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
    rings = [(np.flatnonzero(m), (((0.25 * np.pi - turn[m]) % TAU) / TAU).astype(np.float32), face[m]) for m in (low, top)]
    front = np.flatnonzero(low & (z > 0.72))
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    return begin(Hero("voice", 260, 1400), rings=rings, front=(front, x[front]), posts=(posts, y[posts], which, face[posts]),
                 ice=0.0, lap=0.125, bank=9.0, side=0, shout=9.0, go=9.0)


def crew(behind, long, duck):
    """The sled by how far behind its nose each light is: (shell, helmets)."""
    b = behind / long
    seat = (b * 4) % 1.0
    helmet = (b < 1) & (seat > 0.3) & (seat < 0.75) & (np.floor(b * 4) != duck)
    return (b < 1) & ~helmet, helmet


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    breathe = f.pad["breathe"].held or act == "break"
    loud = act in ("groove", "drop") and not breathe
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not breathe else -1
    st["bank"] += beats
    st["shout"] += beats
    st["go"] += beats
    if act == "drop" and st["new"]:
        st["go"] = 0.0
    if act == "groove" and s.ear.beat and n % 8 == 6:
        st["bank"], st["side"] = 0.0, 1 - st["side"]
    if (st["hero"].note and st["shout"] > 3.5) or f.pad["shout"].pressed:
        st["shout"] = 0.0
    pace = (0.6 + 1.2 * st["bass"]) if loud else 0.0 if breathe or hush else 0.2 + 3.0 * st["rise"] ** 2
    st["ice"] += beats * pace * f.knob["speed"]
    if kind >= 0:
        st["lap"] = (st["lap"] + beats * (0.2 + 0.2 * thump) * f.knob["speed"]) % 1.0
    gain = alive * (0.15 if hush else 1.0)
    duck = int(min(0.99, st["kick"] * 2.5) * 4) if loud else -1  # the helmets duck in turn
    seats = 4 if act != "build" else int(st["rise"] * 4.99)

    # --- the ice, and in the drop the sleds lapping
    for k, (i, round_, face) in enumerate(st["rings"]):
        dash = ((round_ * 12 + st["ice"] * (1 if k == 0 else -0.5)) % 1.0 < 0.45) * (0.45 + 0.4 * st["bass"]) * f.knob["ice"]
        dash = dash * (1.0 if k == 0 else 0.7 * loud + st["rise"])
        out = (dash * face * gain)[:, None] * c["ice"]
        if kind >= 0 and k == (1 if kind == 1 else 0):
            shell, helmet = crew((st["lap"] - round_) % 1.0, 0.3, duck)
            out[shell] = c["sled"] * gain
            out[helmet] = c["team"] * gain
            out[shell | helmet] *= face[shell | helmet, None]
            if kind == 2:
                shell, helmet = crew((round_ + st["lap"]) % 1.0, 0.3, duck)
                out[shell | helmet] = c["rival"] * gain * 0.9
        rgb[i] = out
    t = st["shout"]
    # --- the sled on the front rail, when it isn't lapping or up the wall
    riding = st["bank"] < 2.0 and act == "groove"
    if kind < 0 and not riding:
        i, across = st["front"]
        shell, helmet = crew(0.6 - across, 1.2, duck)
        helmet &= np.floor((0.6 - across) / 1.2 * 4) < seats
        rgb[i[shell]] = c["sled"] * (alive if hush else gain)
        rgb[i[helmet]] = c["team"] * (alive if hush else gain)
        if t < 1.0:
            rgb[i] += (c["team"] - rgb[i]) * (np.clip(1 - np.abs(np.abs(across) - 0.6 - 0.5 * t) * 6, 0, 1) * (1 - t) * gain)[:, None]
    # --- the posts: the wall of the corner, the track walls in the build, the spray in the drop
    i, tall, which, face = st["posts"]
    out = (((tall * 4 - st["ice"] * 0.5) % 1.0 < 0.3) * (tall < -0.35 + 0.3 * thump) * face * (0.5 * gain * loud))[:, None] * c["ice"]
    if act == "build":
        out = (((tall * 4 - st["ice"] * 0.5) % 1.0 < 0.3) * (tall < -1.0 + 2.0 * st["rise"]) * face * (0.6 * gain))[:, None] * c["ice"]
    if riding:
        ride = np.sin(np.pi * st["bank"] / 2.0)
        shell, helmet = crew(-0.85 + 1.5 * ride - tall + 0.0, 0.9, duck)
        here = which == st["side"]
        out[shell & here] = c["sled"] * gain
        out[helmet & here] = c["team"] * gain
    if kind >= 0:
        near_ = np.abs((st["lap"] * 4 - 0.5 - which + 2) % 4 - 2)
        spray = np.clip(1 - near_ / 0.7, 0, 1) * ((tall * 5 + st["ice"]) % 1.0 < 0.4) * (tall * (1 if kind != 1 else -1) < -0.1 + 0.6 * thump)
        out = (spray * face * gain)[:, None] * c["ice"]
    rgb[i] = out
    t = st["go"]
    if t < 1.0:
        rgb += (c["ice"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("shout", c["team"], 0.3 + 0.7 * thump)
    f.light("breathe", c["ice"], 1.0 if breathe else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
