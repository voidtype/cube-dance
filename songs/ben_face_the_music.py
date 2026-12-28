"""A wind-up gramophone with a big brass horn, and a record somebody's been waiting to hear.

The record is the floor of the cube: fine violet grooves, with one bright gleam that goes round and round as it
turns, and a red label that pulses with the bass. The arm is the front right post, a thin white line coming down
to the needle, which shakes in the groove on every kick. The horn is the top of the cube. It opens out from the
back left corner, and the music comes out of it as rings of gold that travel along the top bars towards the
crowd: one for each stab of the lead.

In the breakdown the spring runs down: the record slows and the gleam nearly stops. The build is the handle being
wound, up the back left post, quicker and quicker, with the record picking up speed and the arm lifted clear,
waiting. The drop is the needle coming down: the horn blares, gold rings pouring out of it on every kick and
running on down the posts. Every eight bars it's the other side of the record: the rings fall as bands down every
post, and then the record's spun backwards with the horn answering in red.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Face the Music", "artist": "Rem Siman", "bpm": 124.0, "seconds": 253}
SWATCHES = {"brass": "#ffbe1e", "vinyl": "#7a48ff", "needle": "#f6f9ff", "label": "#ff2638"}
KNOBS = {"speed": Knob(1.0, 0.3, 2.0), "horn": Knob(1.0, 0.4, 1.6)}
PADS = {"blare": Pad("fire", "brass"), "unwind": Pad("hold", "vinyl")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.10  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (176, "build"), (192, "drop"), (256, "break"), (400, "build"), (416, "drop"), (480, "outro"))  # in beats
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
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)  # 1 is the arm, 3 is the handle
    away = (np.abs(x[roof] + 1) + np.abs(z[roof] + 1)) / 4  # along the top, out from the back left corner
    return begin(Hero("stab", 350, 2400), floor=(floor, turn[floor] / TAU, face[floor]), roof=(roof, away.astype(np.float32), face[roof]),
                 posts=(posts, y[posts], which, face[posts]), spin=0.0, pace=1.0, rings=[], said=9.0, down=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    run_down = f.pad["unwind"].held or act == "break"
    loud = act in ("groove", "drop") and not run_down
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not run_down else -1
    st["said"] += beats
    st["down"] += beats
    if act == "drop" and st["new"]:
        st["down"] = 0.0
    want = 0.08 if run_down else 0.2 + 1.6 * st["rise"] if act == "build" else -1.6 if kind == 2 else 1.6 if kind >= 0 else 1.0
    st["pace"] += (want - st["pace"]) * (1 - np.exp(-beats / 1.5))
    st["spin"] += beats * 0.25 * st["pace"] * f.knob["speed"]
    blare = (st["hero"].note and st["said"] > 0.9 and act in ("groove", "intro")) or f.pad["blare"].pressed or (kind >= 0 and s.ear.beat)
    if blare:
        st["said"] = 0.0
        st["rings"].append(0.0)
    st["rings"] = [t + beats for t in st["rings"] if t < 3.0][-5:]
    gain = alive * (0.15 if hush else 1.0)

    # --- the record
    i, turn, face = st["floor"]
    groove = ((turn * 40) % 1.0 < 0.5) * (0.5 + 0.35 * st["bass"])
    gleam = np.clip(1 - np.abs((turn - st["spin"] + 0.5) % 1.0 - 0.5) / 0.09, 0, 1)
    label = np.clip(1 - np.abs((turn - st["spin"] + 1.0) % 1.0 - 0.5) / 0.05, 0, 1) * (0.5 + 0.5 * st["bass"])
    out = (groove * face * gain)[:, None] * c["vinyl"]
    out += (c["needle"] - out) * (gleam * face * (alive if hush else gain))[:, None]
    out += (c["label"] - out) * (label * face * gain)[:, None]
    rgb[i] = out
    # --- the horn
    i, away, face = st["roof"]
    bell = np.clip(0.5 * f.knob["horn"] + 0.3 * thump * loud + 0.25 * st["rise"] - away, 0, 1) * 3
    out = (np.clip(bell, 0, 1) * face * (0.7 * gain))[:, None] * c["brass"]
    tone = c["label"] if kind == 2 else c["brass"]
    for t in st["rings"]:
        ring = np.clip(1 - np.abs(away - 0.45 * t) / 0.07, 0, 1) * (1 - t / 3.0) * s.hero_light
        out += (tone - out) * (ring * face * gain)[:, None]
    rgb[i] = out
    # --- the arm, the handle, and the sound running on down
    i, tall, which, face = st["posts"]
    lifted = 0.5 * st["rise"] if act == "build" else 0.6 if run_down else 0.0
    arm = (which == 1) * (tall > -1.0 + lifted * 1.2) * (0.3 + 0.1 * thump)
    tip = np.clip(1 - np.abs(tall - (-0.92 + lifted * 1.2 + 0.05 * thump * (1 if n % 2 else -1))) / 0.08, 0, 1) * (which == 1)
    out = (np.maximum(arm, tip) * face * (alive if hush else gain))[:, None] * c["needle"]
    if act == "build":
        crank = (which == 3) * ((tall * 4 - st["roll"] * 0.25) % 1.0 < 0.3) * (0.4 + 0.6 * st["rise"])
        out += (crank * face * gain)[:, None] * c["brass"]
    if kind >= 0:
        for t in st["rings"]:
            fell = 1.0 - (0.45 * t - 0.5) * 4 if kind != 1 else 1.0 - t * 1.4
            band = np.clip(1 - np.abs(tall - fell) / (0.12 if kind != 1 else 0.3), 0, 1) * (which != 1) * (1 - t / 3.0)
            out += (tone - out) * (band * face * gain)[:, None]
    rgb[i] = out
    t = st["down"]
    if t < 1.0:
        rgb += (c["brass"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("blare", c["brass"], 0.3 + 0.7 * thump)
    f.light("unwind", c["vinyl"], 1.0 if run_down else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
