"""A shadow on a lit screen, and everybody asking who he is.

The front of the cube is a paper screen with a lamp behind it: all four front edges glow a warm cream, breathing
with the bass. He's the shadow on it: a dark gap in the glow, with a thin amber outline, that strolls along the
bottom of the screen and back, one step to every kick. Each time the voice asks who he is, he stops and lifts his
hat: a second small shadow pops up on the top edge above him. Behind the screen you can see the lamp itself, one
amber light at the back, and its beam along the top.

In the breakdown he stands still and the lamp gutters. In the build he walks towards the lamp, so his shadow
grows: it spreads along the screen in both directions until nearly all of it is dark and only a trembling rim is
left. The drop is the screen coming down, and there he is, in colour: a bright pink dancer where the shadow was,
jumping on the kick, with the lamp light gone teal all round him. Every eight bars he shows more: a partner
dancing opposite, and then the two of them running right round the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Who Is He? (Claptone Extended Remix)", "artist": "Alaia & Gallo, Kevin Haden, Claptone", "bpm": 121.0, "seconds": 335}
SWATCHES = {"screen": "#ffe0a8", "lamp": "#ff9a20", "him": "#ff2e9a", "light": "#18c8c0"}
KNOBS = {"stride": Knob(1.0, 0.3, 1.6), "lamp": Knob(1.0, 0.3, 1.5)}
PADS = {"hat": Pad("fire", "lamp"), "stand": Pad("hold", "screen")}
GLOW = 0.2
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
SWELL = 0
FIRST = 0.02  # seconds to the first beat
PLAN = ((0, "groove"), (224, "break"), (240, "build"), (256, "drop"), (352, "break"), (432, "build"), (448, "drop"), (640, "outro"))  # in beats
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
    front = np.flatnonzero(z > 0.72)
    a, b = x[front], y[front]
    rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))  # 0 to 8: bottom, right, top, left
    back = np.flatnonzero(z <= 0.72)
    return begin(Hero("voice", 260, 1400), front=(front, rim.astype(np.float32)),
                 back=(back, ((0.25 * np.pi - turn[back]) % TAU) / TAU, y[back], z[back], top[back], low[back], face[back]),
                 at=1.0, way=1.0, hat=9.0, shown=9.0, run=0.0)


def gap(rim, at, wide):
    """How deep in his shadow each light of the screen is: 1 in the middle, 0 outside."""
    return np.clip((wide - np.abs((rim - at + 4) % 8 - 4)) * 8, 0, 1)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    stand = f.pad["stand"].held or act == "break"
    loud = act in ("groove", "drop") and not stand
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not stand else -1
    st["hat"] += beats
    st["shown"] += beats
    if act == "drop" and st["new"]:
        st["shown"] = 0.0
    if (st["hero"].note and st["hat"] > 3.5 and act != "drop") or f.pad["hat"].pressed:
        st["hat"] = 0.0
    hat = st["hat"] < 1.6
    if loud and kind < 0 and not hat:
        st["at"] += beats * (0.05 + 0.5 * thump) * st["way"] * f.knob["stride"]
        if st["at"] > 1.65 or st["at"] < 0.35:
            st["way"] = -st["way"]
            st["at"] = float(np.clip(st["at"], 0.35, 1.65))
    elif act == "build":
        st["at"] += (1.0 - st["at"]) * (1 - np.exp(-beats / 2.0))
    if kind == 2:
        st["run"] += beats * (0.5 + 0.5 * thump)
    gain = alive * (0.15 if hush else 1.0)
    wide = 0.45 + (3.2 * st["rise"] if act == "build" else 0.0) + (0.3 if kind >= 0 else 0.0)
    jump = 0.25 * thump if kind >= 0 else 0.0

    # --- the screen, and him
    i, rim = st["front"]
    glow = (0.38 + 0.3 * st["bass"] + (0.06 * np.sin(into * 3) if stand else 0.0)) * f.knob["lamp"]
    spots = [st["at"]] if kind < 0 else [st["at"] + st["run"]] if kind == 0 else [st["at"] + st["run"], 8 - st["at"] - st["run"] + 0.0]
    if kind == 1:
        spots = [0.6, 1.4]
    dark = np.zeros(len(i), np.float32)
    for at in spots:
        np.maximum(dark, gap(rim, at, wide + jump), out=dark)
    if hat and kind < 0:
        np.maximum(dark, gap(rim, 5.0 - (st["at"] - 1.0), 0.12), out=dark)  # his hat, on the top edge above him
    edge = (dark > 0.02) & (dark < 0.98)
    if kind < 0:
        tremble = 1.0 if act != "build" else 0.6 + 0.4 * np.sin(np.pi * st["roll"] * 2)
        out = ((1 - dark) * glow * tremble * (alive if hush else gain))[:, None] * c["screen"]
        out[edge] = c["lamp"] * (0.9 * (alive if hush else gain))
    else:
        out = ((1 - dark) * ((rim * 4) % 1.0 < 0.5) * ((0.6 + 0.4 * thump) * gain))[:, None] * c["light"]
        out += (dark * (0.75 + 0.25 * thump) * gain)[:, None] * c["him"]
    rgb[i] = out
    # --- behind the screen: the lamp and its beam; in the drop, the light all round him
    i, round_, tall, depth, top_, low_, face = st["back"]
    if kind >= 0:
        wash = ((round_ * 8 + tall * 1.5 - into * 0.25) % 1.0 < 0.3) * (0.5 + 0.5 * thump)
        out = (wash * face * gain)[:, None] * c["light"]
        if kind == 2:
            runner = np.clip(1 - np.abs((round_ - st["run"] / 8 + 0.5) % 1.0 - 0.5) / 0.05, 0, 1) * low_
            out += (c["him"] - out) * (runner * face * gain)[:, None]
        rgb[i] = out
    else:
        lamp = top_ * (depth < -0.72) * np.clip(1 - np.abs((round_ - 0.5 + 0.5) % 1.0 - 0.5) / (0.04 + 0.05 * st["bass"]), 0, 1)
        beam = top_ * (np.abs(depth) < 0.72) * ((depth * 4 - into * 0.5) % 1.0 < 0.3) * (0.3 + 0.3 * st["bass"] + 0.4 * st["rise"])
        hall = low_ * ((round_ * 16) % 1.0 < 0.3) * (0.25 + 0.3 * st["bass"])
        rgb[i] = (np.clip(lamp + beam + hall, 0, 1) * face * f.knob["lamp"] * (alive if hush else gain))[:, None] * c["lamp"]
    t = st["shown"]
    if t < 1.0:
        rgb += (c["screen"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("hat", c["lamp"], 0.3 + 0.7 * thump)
    f.light("stand", c["screen"], 1.0 if stand else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
