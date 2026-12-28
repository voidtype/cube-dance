"""Two swings side by side in a playground at night, and two people working out whether to go over the bar.

Each side of the cube is one swing. The seat is a bright light with a trail behind it, pink on the left and
blue on the right, that runs along the floor rail and then climbs the post at the end of its swing, towards you
at the front and away at the back. Every kick is the bottom of a swing. The bass makes the trails longer. When
the voice comes in, white light reaches along the top bar at the front from each swing towards the other.

To begin with they swing against each other, one forward as the other goes back, and not very high. In the
breakdown they hang nearly still, and in the build they start to pump, higher each time. The drop is the moment
they fall into step and go over the top: right round the whole side of the cube, the two of them together, a full
circle every two beats.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Feeling For You", "artist": "CHANEY feat. FARLEY", "bpm": 126.0, "seconds": 226}
SWATCHES = {"hers": "#ff3880", "his": "#3090ff", "chain": "#ffc060", "reach": "#f4f6ff"}
KNOBS = {"height": Knob(1.0, 0.4, 1.5), "trail": Knob(1.0, 0.3, 2.5)}
PADS = {"over": Pad("hold", "reach"), "push": Pad("fire", "chain")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.12  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (112, "break"), (144, "build"), (160, "drop"), (304, "break"), (352, "build"), (368, "drop"), (464, "outro"))  # in beats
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
    swings = []
    for sx in (-1, 1):
        i = np.flatnonzero(x * sx > 0.72)
        b, d = y[i], z[i]
        loop = np.where(b < -0.8, d + 1, np.where(b > 0.8, 5 - d, np.where(d > 0, 3 + b, 7 - b)))  # 0 to 8, right round
        swings.append((i, loop.astype(np.float32), np.where(d > 0, 1.0, 0.6).astype(np.float32), np.zeros(len(i), np.float32)))
    bar = np.flatnonzero(top & (z > 0.72) & (np.abs(x) < 0.8))
    return begin(Hero("voice", 260, 1400), swings=swings, bar=(bar, x[bar]), high=0.3, clock=0.0, round=1.0, over=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    over = act == "drop" or f.pad["over"].held
    loud = act == "groove" or over
    hush = act == "build" and togo < 1.1
    st["over"] += beats
    if act == "drop" and st["new"] or f.pad["push"].pressed:
        st["over"] = 0.0
    # --- where in its swing: the kick is the bottom of it
    if loud:
        st["clock"] = n + min(1.0, st["kick"])
    elif not hush:
        st["clock"] += beats * (0.5 if act != "build" else 1.0)
    high = {"groove": 1.5, "break": 0.25, "intro": 0.6, "outro": 0.4}.get(act, 1.0)
    if act == "build":
        high = 0.3 + 2.2 * min(1.0, into / 15)
    st["high"] += (high * f.knob["height"] - st["high"]) * (1 - np.exp(-beats / 1.0))
    gain = alive * (0.2 if hush else 1.0)
    fade = np.float32(np.exp(-beats / ((0.35 + 0.6 * st["bass"]) * f.knob["trail"])))
    wide = 0.75 if over else 0.55
    sung = min(1.0, st["voice"] * 1.4)

    for k, (i, loop, face, glow) in enumerate(st["swings"]):
        if over:  # right round, together
            st["round"] = 1.0 + 4.0 * st["clock"]
            seat = (st["round"] * (-1 if nth >= 2 and k else 1)) % 8  # the second time they go round opposite ways
        else:  # back and forth, against each other
            seat = (1.0 + st["high"] * np.sin(np.pi * (st["clock"] + 0.5) + np.pi * k) * (1 if not hush else 0)) % 8
            if hush:
                seat = (1.0 - 2.6) % 8  # both held back, high up
        away = np.abs((loop - np.float32(seat) + 4) % 8 - 4)
        glow *= fade
        np.maximum(glow, np.clip((1 - away / wide) * 2, 0, 1), out=glow)
        tone = c["his"] if k else c["hers"]
        j = np.flatnonzero(glow > 0.03)
        hot = np.clip(1 - away[j] / wide, 0, 1)
        rgb[i[j]] = (glow[j] * (0.5 + 0.5 * hot) * face[j] * gain)[:, None] * (tone + (c["reach"] - tone) * (hot * 0.4)[:, None])
        rest = np.flatnonzero((glow <= 0.03) & (loop > 4.0) & (loop < 6.0))  # the bar it hangs from
        rgb[i[rest]] = (face[rest] * ((0.2 + 0.25 * thump) * gain))[:, None] * c["chain"]
    # --- reaching for each other along the top bar at the front
    i, across = st["bar"]
    reach = np.clip((np.abs(across) - (0.8 - 0.8 * sung)) * 6, 0, 1) * sung
    rgb[i] = (reach * gain * s.hero_light)[:, None] * c["reach"]
    t = st["over"]
    if t < 1.0:
        rgb += (c["reach"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("push", c["chain"], 0.3 + 0.7 * thump)
    f.light("over", c["reach"], 1.0 if over else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
