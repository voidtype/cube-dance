"""An old slide projector in a dark front room, and somebody saying yes, that's how it was.

The front of the cube is the screen. A slide is a block of one warm colour that fills part of it: the left half,
the top, a border, a corner. The beam comes from the back: a pale line along the two top side bars with dust
drifting through it towards the screen. Every fourth kick is the click of the carousel: the screen goes dark for a
blink and the next slide drops in from the top. In between, the kick makes the picture judder a little, like a
slide that isn't sitting straight. When the voice says yes it was, the last slide comes back for a moment, paler.

In the breakdown the lamp cools and one slide just sits there. In the build the carousel is turned by hand, quicker
and quicker, a tick going round the top of the cube, while the beam gets brighter. The drop is the whole box of
slides at once: a new one on every kick. Every eight bars it's another box: slides that wipe across sideways, and
then two half-slides side by side.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yes It Was (Original Mix)", "artist": "Makito", "bpm": 124.0, "seconds": 403}
SWATCHES = {"amber": "#ff9a18", "rose": "#ff3d6a", "sea": "#18c8b0", "beam": "#fff4d8"}
KNOBS = {"judder": Knob(1.0, 0.0, 2.5), "beam": Knob(1.0, 0.0, 1.6)}
PADS = {"click": Pad("fire", "beam"), "linger": Pad("hold", "rose")}
TONES = ("amber", "rose", "sea")
PUNCH = 0.08
GLOW = 0.15
DIP = 0.45
LIFT = 0.82
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (96, "break"), (112, "build"), (128, "drop"), (288, "break"), (304, "build"), (320, "drop"), (512, "break"), (560, "build"), (576, "drop"), (768, "outro"))  # in beats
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
    screen = np.flatnonzero(z > 0.72)
    beam = np.flatnonzero(top & (np.abs(z) < 0.72))
    ring = np.flatnonzero(top)
    rest = np.flatnonzero((z <= 0.72) & ~top)
    return begin(Hero("voice", 260, 1400), screen=(screen, x[screen], y[screen]), beam=(beam, z[beam]),
                 ring=(ring, turn[ring] / TAU), rest=(rest, y[rest], face[rest]), slide=0, age=9.0, back=9.0, box=9.0)


def shape(k, a, b):
    """Which part of the screen slide k fills."""
    k %= 6
    return (a < 0.05, b > -0.1, np.maximum(np.abs(a), np.abs(b)) > 0.8, (a > -0.2) & (b < 0.3), np.abs(a) < 0.55, a + b > -0.15)[k]


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    linger = f.pad["linger"].held
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    st["age"] += beats
    st["back"] += beats
    st["box"] += beats
    if act == "drop" and st["new"]:
        st["box"] = 0.0
    click = loud and s.ear.beat and (act == "drop" or n % 4 == 0)
    if act == "build" and st["tick"] and int(st["roll"]) % 2 == 0:
        click = True
    if (click and not linger) or f.pad["click"].pressed:
        st["slide"], st["age"] = st["slide"] + 1, 0.0
    if st["hero"].note and st["back"] > 3.5 and act == "groove":
        st["back"] = 0.0
    gain = alive * (0.15 if hush else 1.0)
    k = st["slide"]

    # --- the screen
    i, a, b = st["screen"]
    shake = 0.05 * thump * f.knob["judder"] * (1 if n % 2 else -1)
    drop_in = min(1.0, st["age"] / (0.12 if act == "build" else 0.3))  # the new slide drops in from the top, after a blink of dark
    if kind == 1:
        lit = shape(k, a, b) & (a * (1 if k % 2 else -1) < -1.0 + 2.1 * drop_in)  # wiped across
        tone = c[TONES[k % 3]]
    elif kind == 2:
        lit = np.where(a < 0, shape(k, a * 2 + 1, b), shape(k + 3, a * 2 - 1, b))  # two half slides
        tone = np.where((a < 0)[:, None], c[TONES[k % 3]], c[TONES[(k + 1) % 3]])
    else:
        lit = shape(k, a + shake, b) & (b > 1.0 - 2.1 * drop_in)
        tone = c[TONES[k % 3]]
    level = (0.7 + 0.3 * thump) * (0.5 if act == "break" else 1.0)
    out = (lit * (level * gain))[:, None] * tone
    t = st["back"]
    if t < 2.0 and act == "groove":  # yes, it was: the last one again, paler
        ghost = shape(k - 1, a, b) & ~lit
        out += (ghost * ((1 - t / 2.0) * 0.5 * gain))[:, None] * (c[TONES[(k - 1) % 3]] * 0.5 + c["beam"] * 0.5)
    rgb[i] = out
    # --- the beam and the dust in it
    i, depth = st["beam"]
    dust = ((depth * 4 - into * 0.5) % 1.0 < 0.2) * 0.6
    lamp = (0.2 + 0.25 * thump * loud + 0.6 * st["rise"]) * f.knob["beam"]
    rgb[i] = ((lamp + dust * (0.3 + 0.7 * st["rise"])) * gain)[:, None] * c["beam"]
    # --- the carousel, turned by hand in the build; the room, lit by the slide
    if act == "build":
        i, turn = st["ring"]
        tick = np.clip(1 - np.abs((turn - st["roll"] / 16 + 0.5) % 1.0 - 0.5) * 14, 0, 1)
        rgb[i] += (c["beam"] - rgb[i]) * (tick * (alive if hush else gain))[:, None]
    i, tall, face = st["rest"]
    glow = ((tall * 3 + k * 0.5) % 1.0 < 0.35) * (tall < -0.2 + 0.5 * thump) * loud * 0.45
    rgb[i] = (glow * face * gain)[:, None] * c[TONES[k % 3]]
    t = st["box"]
    if t < 1.0:
        rgb += (c["beam"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("click", c["beam"], 0.3 + 0.7 * thump)
    f.light("linger", c["rose"], 1.0 if linger else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
