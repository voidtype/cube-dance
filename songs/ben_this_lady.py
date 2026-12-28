"""A magician sawing a lady in half, and the lady is enjoying it more than he is.

She lies in a long purple box along the floor at the front, her cream head at the left end and her red shoes at
the right. Her toes tap on the kick, one foot and then the other. The saw is a row of silver teeth along the top
bar at the front, and the bass pulls it back and forth, a stroke to a beat. Sparks of sawdust fall down the front
posts when the horns stab. The footlights along the back step across on every beat.

In the breakdown the saw slows. In the build he saws faster and faster, sawdust pours down the posts, the box
shakes, and gold light spreads out from the middle where the cut will be. The drop is the moment she comes apart:
the two halves roll away to the corners and back again in time, with rays of gold pouring out of the gap and her
feet still dancing. The second time the halves fly right up the posts and round the sides, and the last time they
bounce in and out on every beat while the saw teeth run round the whole top of the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "This Lady (Extended Mix)", "artist": "Sammy Deuce", "bpm": 125.0, "seconds": 369}
SWATCHES = {"box": "#9020ff", "shoes": "#ff1830", "saw": "#cfe0ff", "magic": "#ffb820"}
KNOBS = {"teeth": Knob(1.0, 0.5, 2.0), "gap": Knob(1.0, 0.4, 1.3)}
PADS = {"tada": Pad("fire", "magic"), "mend": Pad("hold", "box")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.47  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (96, "break"), (112, "build"), (127, "drop"), (320, "break"), (368, "build"), (383, "drop"), (512, "break"), (528, "build"), (543, "drop"), (704, "outro"))  # in beats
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
    box = np.flatnonzero((low & (z > 0.72)) | (post & (z > 0)) | (low & (np.abs(x) > 0.72)))
    # how far each light is from the middle of the front floor rail, going along it and then on round the corner
    reach = np.where(low[box] & (z[box] > 0.72), np.abs(x[box]), 1.0 + np.maximum(y[box] + 1, 1 - z[box]))
    blade, feet = np.flatnonzero(top & (z > 0.72)), np.flatnonzero(low & (z < 0.72) & (np.abs(x) < 0.72))
    rest = np.flatnonzero(top & (z <= 0.72))
    return begin(Hero("stab", 350, 2200), box=(box, reach.astype(np.float32), x[box] > 0, face[box]),
                 blade=(blade, x[blade]), back=(feet, x[feet]), rest=(rest, turn[rest]), posts=np.flatnonzero(post & (z > 0)), y=y,
                 grain=np.random.default_rng(5).random(cube.n).astype(np.float32), open=0.0, speed=0.0, saw=0.0,
                 dust=9.0, tada=9.0, swap=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    for key in ("dust", "tada"):
        st[key] += beats
    if st["hero"].note and st["dust"] > 1.9:
        st["dust"] = 0.0
    if act == "drop" and st["new"] or f.pad["tada"].pressed:
        st["tada"] = 0.0
    gain = alive * (0.12 if hush else 1.0)
    # --- how far apart the two halves are: a spring, so they roll out and settle
    apart = 0.0
    if act == "drop":  # out and back in time, and differently each drop
        swing = 0.5 + 0.5 * np.cos(np.pi * (n + min(1.0, st["kick"])) / (1 if nth >= 3 else 2))
        apart = ((0.45 + 1.1 * swing) if nth == 1 else (0.3 + 1.65 * swing) if nth == 2 else (0.6 + 0.95 * swing)) * f.knob["gap"]
    if f.pad["mend"].held:
        apart = 0.0
    left = min(beats, 1.0)
    while left > 0:
        d = min(left, 0.03)
        st["speed"] += ((apart - st["open"]) * 90 - 13.0 * st["speed"]) * d
        st["open"] = max(0.0, st["open"] + st["speed"] * d)
        left -= d

    # --- the box: each half is a length of purple with her head or her shoes on the outer end
    i, reach, right, face = st["box"]
    shake = 0.05 * st["rise"] * np.sin(np.pi * st["roll"])  # it rattles as he saws harder
    inner, outer = st["open"] + shake, st["open"] + 0.95 + shake
    body = np.clip((reach - inner) * 8, 0, 1) * np.clip((outer - reach) * 8, 0, 1)
    rgb[i] = (body * face * (0.8 + 0.2 * st["bass"]) * gain)[:, None] * c["box"] * 1.2
    if act != "drop":  # the curtains either side of her, swaying with the bass
        drape = (reach > 1.05) * ((reach * 4 + 0.4 * np.sin(np.pi * st["saw"])) % 1.0 < 0.6) * (0.22 + 0.3 * st["bass"])
        rgb[i] += (drape * face * gain)[:, None] * c["box"]
    end = blob(reach, outer - 0.12, 0.14)
    tap = 0.45 + 0.55 * thump * ((n % 2 == 0) == (reach % 0.12 < 0.06))  # one foot and then the other
    rgb[i] += (c["shoes"] - rgb[i]) * (end * right * tap * face * gain)[:, None]
    rgb[i] += (c["saw"] * 0.9 - rgb[i]) * (end * ~right * (0.5 + 0.5 * min(1.0, st["voice"] * 1.4)) * face * gain)[:, None]
    # --- the gap: a gold line where the cut will be, then gold pouring out of it
    if act in ("break", "build"):
        glow = blob(reach, 0.0, 0.08 + (0.9 * st["rise"] if act == "build" else 0.15 * min(1.0, into / 16))) * (0.6 + 0.4 * st["rise"])
    else:
        glow = np.clip((inner - reach) * 6, 0, 1) * (0.65 + 0.35 * ((reach * 3 - st["saw"] * 0.5) % 1.0 < 0.5))  # rays, going out
    rgb[i] += (c["magic"] - rgb[i]) * (glow * face * gain)[:, None]

    # --- the saw: silver teeth on the top bar, a stroke to a beat, slower when it's quiet
    i, across = st["blade"]
    st["saw"] += beats * (1.0 + 3.0 * st["rise"] if act == "build" else 1.0 if loud else 0.25)
    slide = 0.3 * np.sin(np.pi * st["saw"]) * (1.0 if act != "drop" else 0.5)
    teeth = ((across - slide) * 5 * f.knob["teeth"]) % 1.0 < 0.5
    if act == "drop":  # held up after the cut, the teeth running out from the middle
        teeth = ((np.abs(across) - st["saw"] * 0.25) * 5 * f.knob["teeth"]) % 1.0 < 0.5
    held = np.abs(across - slide) < 0.95
    rgb[i] = (teeth * held * (0.5 + 0.4 * st["bass"] + 0.1 * thump) * gain)[:, None] * c["saw"]
    if act == "drop" and nth >= 3:  # the last time, the teeth run right round the top of the cube
        i, round_ = st["rest"]
        rgb[i] = (((round_ * 6 / TAU * 5 - st["saw"] * 1.25) % 1.0 < 0.5) * (0.4 * gain))[:, None] * c["saw"]
    # --- sawdust down the front posts on each stab, and footlights along the back
    t = st["dust"] if act != "build" else (st["roll"] * 0.5) % 1.0 * (1.3 - st["rise"])  # pouring, in the build
    if t < 1.2 and act != "intro":
        i = st["posts"]
        fall = blob(st["y"][i], 0.9 - 1.6 * t, 0.3) * (st["grain"][i] < 0.5) * (1 - t / 1.2)
        rgb[i] += (c["magic"] - rgb[i]) * (fall * gain)[:, None]
    i, across = st["back"]
    lights = ((across * 3 + 0.5 + (n % 3) / 3.0) % 1.0 < 0.35) * (0.3 + 0.6 * thump * loud)
    rgb[i] += (lights * 0.6 * gain)[:, None] * c["magic"]
    t = st["tada"]
    if t < 1.0:
        rgb += (c["magic"] - rgb) * np.float32((1 - t) ** 2 * 0.55 * alive)
    f.light("tada", c["magic"], 0.3 + 0.7 * thump)
    f.light("mend", c["box"], 1.0 if f.pad["mend"].held else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
