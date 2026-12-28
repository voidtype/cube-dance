"""Peekaboo. Shh... hello!

Somebody is hiding behind their hands. The hands are the two front posts and the top bar between them: pink, with
dark gaps between the fingers, and the fingers drum a little on every kick. Behind them, on the top bar, is a
face. Each time the lead plays, the hands slide apart from the middle and two eyes peep out: white, with blue
pupils that look left and right. Then shh: the hands close over them again. The floor is the quiet room, a low
blue that breathes with the bass.

It's a long game and it gets bolder. Every sixteen bars the eyes stay out a little longer and look about more,
and after a while the fingers on the posts open too. In the breakdown the hands stay shut tight. In the build
somebody counts: ten yellow marks along the floor, one after another, quicker and quicker, while the hands shake.
The drop is the hello: the hands thrown right back and waving behind, the eyes wide open and a big yellow grin along
the bottom, all bouncing on the kick. Every eight bars the face changes: winking one eye and then the other, and
then popping up on a different side of the cube on every kick.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chut Hello", "artist": "Emi Ömar", "bpm": 130.0, "seconds": 531}
SWATCHES = {"hand": "#ff4f86", "eye": "#f8fbff", "pupil": "#2a5cff", "grin": "#ffd21e"}
KNOBS = {"peep": Knob(1.0, 0.4, 2.0), "fingers": Knob(1.0, 0.0, 2.5)}
PADS = {"hello": Pad("fire", "eye"), "shh": Pad("hold", "hand")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.08  # seconds to the first beat
PLAN = ((0, "intro"), (176, "groove"), (640, "build"), (656, "drop"), (800, "break"), (832, "build"), (844, "drop"), (1136, "outro"))  # in beats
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
    sides = []  # the four upright faces of the cube: (top bar, across it), (bottom bar, across), (posts, height, which side)
    for nx, nz in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        on = (x * nx + z * nz) > 0.72
        across = x * nz - z * nx
        bar, grin, legs = np.flatnonzero(on & top), np.flatnonzero(on & low), np.flatnonzero(on & post & ~top & ~low)
        sides.append((bar, across[bar], grin, across[grin], legs, y[legs], across[legs] > 0))
    floor = np.flatnonzero(low)
    return begin(Hero("stab", 350, 2400), sides=sides, face=face, floor=(floor, turn[floor] / TAU, face[floor]),
                 open=0.0, peep=9.0, look=0.0, hello=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    shh = f.pad["shh"].held or act == "break"
    loud = act in ("groove", "drop") and not shh
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not shh else -1
    stage = min(3, int(into // 64)) if act == "groove" else 0
    st["peep"] += beats
    st["hello"] += beats
    if act == "drop" and st["new"]:
        st["hello"] = 0.0
    if (st["hero"].note and st["peep"] > 3.5 and act in ("groove", "intro")) or f.pad["hello"].pressed:
        st["peep"] = 0.0
    out_for = (1.2 + 0.5 * stage) * f.knob["peep"]
    want = 1.0 if kind >= 0 else 0.0 if shh or act == "build" else (0.35 + 0.15 * stage) * (st["peep"] < out_for)
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / 0.2))
    st["look"] = 0.3 * np.sin(np.pi * (n + min(1.0, st["kick"] * 2)) / 2) * (1 + 0.4 * stage) if loud else 0.0
    gain = alive * (0.15 if hush else 1.0)
    shake = 0.04 * np.sin(np.pi * st["roll"] * 2) * st["rise"]
    drum = 0.06 * thump * f.knob["fingers"] * loud
    bounce = 0.12 * thump if kind >= 0 else 0.0

    rgb[:] = 0
    # --- the room
    i, turn, face = st["floor"]
    rgb[i] = (((turn * 16) % 1.0 < 0.5) * face * ((0.25 + 0.4 * st["bass"]) * gain))[:, None] * c["pupil"]
    if kind < 0:  # the walls of the room, round the other three sides
        wall = 0.6 * (0.3 + 0.4 * st["bass"]) * gain
        for k in (1, 2, 3):
            bar, across = st["sides"][k][:2]
            rgb[bar] = (((across * 5) % 1.0 < 0.4) * wall)[:, None] * c["pupil"]
        legs, tall = st["sides"][2][4:6]
        rgb[legs] = (((tall * 4 + 0.15 * thump) % 1.0 < 0.35) * wall)[:, None] * c["pupil"]
    if act == "build":  # counting to ten
        count = np.floor(((turn - 0.125) % 1.0) * 40)
        mark = (count < 10) * (count <= int(st["rise"] * 10.99) - 1) * (((turn - 0.125) % 1.0 * 40) % 1.0 < 0.6)
        rgb[i] = np.maximum(rgb[i], (mark * (alive if hush else gain))[:, None] * c["grin"])
    which = (n % 4) if kind == 2 else 0
    if kind >= 0:  # the hands thrown back, waving
        for k in (1, 2, 3):
            legs, tall, right = st["sides"][k][4:7]
            wave = ((tall * 4 + np.where(right, 0.3, -0.3) * np.sin(np.pi * into)) % 1.0 < 0.6) * (tall > 0.1 - 0.6 * thump)
            rgb[legs] = (wave * st["face"][legs] * (0.7 * gain))[:, None] * c["hand"]
    for k, (bar, across, grin, along, legs, tall, right) in enumerate(st["sides"]):
        front = k == which
        lit = st["face"][bar[0]] if len(bar) else 1.0
        if kind == 2 and not front:
            continue
        if k != 0 and kind != 2:
            continue
        # --- the hands: over the top bar, and down the posts
        gap = st["open"] * 0.95
        hand = np.abs(across) > gap - 0.02
        fingers = ((np.abs(across) * 7 + drum * 8 + shake * 10) % 1.0 < 0.72)
        o = (hand * fingers * (0.8 * (alive if hush else gain)) * (0.0 if kind >= 0 else 1.0))[:, None] * c["hand"]
        # --- the face behind them
        blink = (st["peep"] % 2.3 < 0.12) and kind < 0
        for e, at in enumerate((-0.32, 0.32)):
            wink = kind == 1 and (n % 2 == e) and st["kick"] < 0.5
            size = 0.2 + bounce
            white = (np.abs(across - at) < size) & ~hand if kind < 0 else (np.abs(across - at) < size)
            if blink or wink:
                white = white & (np.abs(across - at) < 0.04)
            pupil = white & (np.abs(across - at - st["look"] * 0.35) < 0.07)
            o[white] = c["eye"] * (alive if hush else gain)
            o[pupil] = c["pupil"] * gain
        rgb[bar] = o * lit
        # --- fingers on the posts, and the grin
        fold = 1.0 - (0.5 * (stage >= 2) * (st["peep"] < out_for)) - st["open"] * (kind >= 0)
        finger = ((tall * 5 + drum * 6 * np.where(right, 1, -1) + shake * 8) % 1.0 < 0.7) * (tall > 1.0 - 1.9 * max(fold, 0.0))
        rgb[legs] = (finger * (0.75 * lit * (alive if hush else gain)))[:, None] * c["hand"]
        if kind >= 0:
            wide = 0.55 + 0.25 * thump
            teeth = (np.abs(along) < wide) & ((along * 6) % 1.0 < 0.8)
            rgb[grin[teeth]] = c["grin"] * (gain * lit)
            cheeks = (tall < -0.55 + 0.5 * thump) & ((tall * 6) % 1.0 < 0.6)
            rgb[legs[cheeks]] = c["hand"] * (gain * lit * 0.9)
    t = st["hello"]
    if t < 1.0:
        rgb += (c["eye"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("hello", c["eye"], 0.3 + 0.7 * thump)
    f.light("shh", c["hand"], 1.0 if shh else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
