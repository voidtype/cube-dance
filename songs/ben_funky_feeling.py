"""A plate spinner with too many plates, and the funk is the only thing keeping them up.

Each post is a bamboo pole with a white china plate spinning on top of it, red round the rim. A plate that's left
alone slows down and starts to wobble, tipping one way and the other along the top of the cube, further each time.
The spinner is the teal figure running round the floor. Every kick he reaches the next pole and gives it a shake:
a ripple goes up the bamboo and the plate is bright and steady again. The bass is how big he looks. Each stab of
the horns makes every plate flash.

Before the drop he only has the front two to look after. In the breakdown he stops, and all the plates slow and
wobble. In the build he dashes from pole to pole faster and faster and they wobble worse and worse anyway. The
drop is the moment he catches every one of them at once: four plates, all spinning hard. The second time he
shakes two poles at a time, and the last time the plates take it in turns to swell, as if he were juggling them.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Funky Feeling (Original Mix)", "artist": "Bellaire", "bpm": 126.0, "seconds": 188}
SWATCHES = {"plate": "#eef2ff", "rim": "#ff2848", "pole": "#ffa838", "spinner": "#00d8c0"}
KNOBS = {"wobble": Knob(1.0, 0.3, 1.8), "plates": Knob(1.0, 0.6, 1.5)}
PADS = {"catch": Pad("fire", "plate"), "leave": Pad("hold", "rim")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.07  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (80, "build"), (96, "drop"), (160, "break"), (176, "build"), (192, "drop"), (256, "build"), (272, "drop"), (384, "outro"))  # in beats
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
    poles = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & ~top & (x * sx > 0) & (z * sz > 0))
        j = np.flatnonzero(top & (x * sx > -0.1) & (z * sz > -0.1))
        out = np.abs(x[j] - sx) + np.abs(z[j] - sz)  # how far along the top from this corner
        poles.append((i, y[i], j, out.astype(np.float32), np.abs(x[j] - sx) > np.abs(z[j] - sz),
                      1.0 if sz > 0 else 0.6, float(np.arctan2(sz, sx))))
    floor = np.flatnonzero(low)
    return begin(Hero("stab", 350, 2200), poles=poles, floor=(floor, turn[floor], face[floor]),
                 spin=[0.3] * 4, shook=[9.0] * 4, turned=[0.0] * 4, at=0, where=2.4, flash=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop") and not f.pad["leave"].held
    hush = act == "build" and togo < 1.1
    many = 4 if act == "drop" else 2
    st["flash"] += beats
    if st["hero"].note and st["flash"] > 1.4 and loud:
        st["flash"] = 0.0
    shake = []
    if loud and s.ear.beat and s.drive > 0.3:
        st["at"] = (st["at"] + 1) % many
        shake = [st["at"]] + ([(st["at"] + 2) % 4] if act == "drop" and nth >= 2 else [])
    if act == "build" and st["tick"] and not hush:  # he dashes from pole to pole, faster and faster
        st["at"] = (st["at"] + 1) % 4
        st["shook"][st["at"]] = 0.0
    if act == "drop" and st["new"] or f.pad["catch"].pressed:
        shake = [0, 1, 2, 3]
    gain = alive * (0.15 if hush else 1.0)

    # --- the spinner, running round the floor to the pole he's shaking
    i, turn, face = st["floor"]
    goal = st["poles"][st["at"]][6]
    st["where"] += ((goal - st["where"] + np.pi) % TAU - np.pi) * (1 - np.exp(-beats / 0.22))
    body = near(turn, st["where"], 0.6 + 0.6 * st["bass"]) * (0.8 + 0.2 * thump if loud else 0.5 + 0.5 * st["rise"])
    rgb[i] = (body * face * gain)[:, None] * c["spinner"]

    for k, (i, tall, j, out, flank, face, _) in enumerate(st["poles"]):
        if k in shake:
            st["spin"][k], st["shook"][k] = 1.0, 0.0
        st["shook"][k] += beats
        st["spin"][k] *= float(np.exp(-beats / (5.0 if loud else 12.0)))
        st["turned"][k] += beats * (0.4 + 2.2 * st["spin"][k])
        if k >= many and st["spin"][k] < 0.05:
            continue  # this one has fallen off
        slow = 1 - st["spin"][k]
        # --- the pole, and the ripple he sends up it
        t = st["shook"][k]
        ripple = blob(tall, -1.0 + 3.0 * t, 0.3) * (t < 0.8)
        rgb[i] = ((0.14 * (k < 2 or act == "drop") + 0.86 * ripple) * face * gain)[:, None] * c["pole"]
        # --- the plate: it tips further each way as it slows
        tip = slow * f.knob["wobble"] * (1 + st["rise"]) * np.sin(st["turned"][k] * (2.2 + 3.0 * st["rise"]))
        reach = (0.85 * (1.0 if nth < 3 else 0.7 + 0.5 * ((n + k) % 2)) if act == "drop" else 0.7) * f.knob["plates"] * np.where(flank, 1 + 0.75 * tip, 1 - 0.75 * tip)
        china = np.clip((reach - out) * 9, 0, 1)
        stripe = 0.6 + 0.4 * ((out * 5 - st["turned"][k]) % 1.0 < 0.5)
        show = (0.5 + 0.5 * st["spin"][k]) * (1.0 if act == "drop" else 0.75) * face * gain
        rgb[j] = np.maximum(rgb[j], (china * stripe * show)[:, None] * c["plate"])
        edge = china * (out > reach - 0.14)
        rgb[j] += (c["rim"] - rgb[j]) * (edge * show)[:, None]
        t = st["flash"]
        if t < 0.6:
            rgb[j] += (c["plate"] - rgb[j]) * (china * (1 - t / 0.6) * face * gain)[:, None]
    f.light("catch", c["plate"], 0.3 + 0.7 * thump)
    f.light("leave", c["rim"], 1.0 if f.pad["leave"].held else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
