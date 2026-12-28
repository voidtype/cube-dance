"""A spinning top, the old tin kind with stripes, and a hand that keeps whipping it round again.

The cube is the top. Its stripes are red and blue and they travel round the floor and the top of the cube as it
turns; on the posts they pass as bands of colour, one post after another. Every kick is a lash of the whip and it
spins faster; between kicks it slows. A top that slows down starts to lean, and you can see it: the bright band
round its middle tips up on one side of the cube and down on the other, and the lean goes slowly round. The voice
is the hum of it, a yellow ring at the very top that swells when she sings.

In the breakdown nobody whips it, and it leans further and further. In the build a white cord is wound round it
from the floor to the top, quicker and quicker, pulled tight, and the colours drain away until there is only the
cord. The drop is the cord being pulled, and the top let fly: the whole cube is stripes, spiralling up every post
and racing round the floor, thrown forward by every kick, and on every kick a white rim bursts from its middle and
flies out to the top and the bottom. Every eight bars it turns around: the other way in yellow and blue, with the
rims closing in; and then it lurches round a notch on every kick, leaning hard, about to go over.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Turn Around (Hey What's Wrong With You)", "artist": "Phats & Small", "bpm": 132.0, "seconds": 212}
SWATCHES = {"red": "#ff2030", "blue": "#2060ff", "hum": "#ffc820", "cord": "#f4f6ff"}
KNOBS = {"lean": Knob(1.0, 0.0, 2.0), "stripes": Knob(1.0, 0.5, 2.0)}
PADS = {"whip": Pad("fire", "cord"), "topple": Pad("hold", "red")}
SWELL = 0
FIRST = 0.12  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (192, "break"), (240, "build"), (256, "drop"), (352, "break"), (368, "build"), (384, "drop"), (448, "outro"))  # in beats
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
    rails, posts, crown = np.flatnonzero((low | top) & ~post), np.flatnonzero(post), np.flatnonzero(top)
    return begin(Hero("voice", 260, 1400), rails=(rails, turn[rails], face[rails]), all=(turn, y, face),
                 posts=(posts, y[posts], turn[posts], face[posts]), crown=(crown, face[crown]),
                 spin=0.0, speed=1.0, lean=0.0, round=0.0, pulled=9.0)


def render(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    fall = f.pad["topple"].held
    loud = act in ("groove", "drop") and not fall
    hush = act == "build" and togo < 1.1
    fast = act == "drop" and not fall
    kind = (nth - 1 + int(into // 32)) % 3 if fast else -1
    rise = st["rise"] if act == "build" else 0.0
    st["pulled"] += beats
    if act == "drop" and st["new"]:
        st["pulled"] = 0.0
    # --- how fast it's turning, in stripes a beat, and how far it leans
    if (loud and s.ear.beat and s.drive > 0.3) or f.pad["whip"].pressed:
        st["speed"] = 1.0
    st["speed"] *= float(np.exp(-beats / (1.6 if loud else 9.0)))
    pace = 0.04 + 0.3 * st["speed"] + 0.3 * rise
    if fast:
        pace = 0.25 * (0.2 + 3.2 * thump) if kind == 2 else 0.4 + 1.0 * thump  # let fly: every kick throws it round
    way = -1 if kind == 1 else 1
    st["spin"] += beats * pace * way
    lean = (0.12 + 0.5 * (1 - st["speed"])) * f.knob["lean"] * (1.6 if not loud else 1.0)
    if fast or act == "build":
        lean = 0.55 * f.knob["lean"] if kind == 2 else 0.0
    st["lean"] += (lean - st["lean"]) * (1 - np.exp(-beats / 0.6))
    st["round"] += beats * (1.6 if kind == 2 else 0.35)
    gain = alive * (0.15 if hush else 1.0)
    one, two = (c["hum"], c["blue"]) if kind == 1 else (c["red"], c["blue"])
    punch = 0.55 + 0.45 * thump  # in the drop the whole top beats with the kick

    # --- the stripes going round the floor and the top
    i, turn, face = st["rails"]
    stripe = (turn / TAU * 3 * f.knob["stripes"] - st["spin"]) % 1.0
    if fast:  # red, blue, a gap: wide stripes, racing
        lit, level = stripe < 0.64, punch
    else:
        lit, level = stripe % 0.5 < 0.2, (0.45 + 0.4 * st["bass"]) if loud else 0.3 * (1 - 0.8 * rise)
    rgb[i] = (lit * face * (level * gain))[:, None] * np.where((stripe % (0.64 if fast else 1.0) < (0.32 if fast else 0.5))[:, None], one, two)
    # --- the posts: the stripes passing, or spiralling up when it's let fly; and the bright band round its middle
    i, tall, turn, face = st["posts"]
    if fast:
        stripe = (turn / TAU * 3 + tall * 0.9 * way - st["spin"]) % 1.0
        tone = np.where((stripe < 0.32)[:, None], one, two)
        out = ((stripe < 0.64) * face * (punch * gain))[:, None] * tone
    else:
        stripe = (turn / TAU * 3 - st["spin"]) % 1.0
        tone = np.where((stripe < 0.5)[:, None], one, two)
        middle = st["lean"] * np.cos(turn - st["round"])
        out = (np.clip(1 - np.abs(tall - middle) / 0.55, 0, 1) * face * ((0.3 + 0.2 * st["speed"]) * (1 - 0.8 * rise) * gain))[:, None] * tone
    if kind in (0, 1):  # a rim thrown out from the middle on every kick, or closing in when it turns around
        k = min(1.0, st["kick"] * 1.4)
        far = 0.12 + 0.88 * (k if kind == 0 else 1 - k)
        band = np.clip(1 - np.abs(np.abs(tall) - far) / 0.16, 0, 1) * (1 - 0.7 * k)
    else:
        middle = st["lean"] * np.cos(turn - st["round"])
        band = np.clip(1 - np.abs(tall - middle) / 0.22, 0, 1) * (0.0 if act == "build" else 0.7 if kind < 0 else 1.0)
    out += (c["cord"] - out) * (band * face * gain)[:, None]
    rgb[i] = out
    # --- the cord, wound round from the floor to the top in the build
    if act == "build":
        turn, tall, face = st["all"]
        wound = ((turn / TAU + tall * 2.0) % 1.0 < 0.2) * (tall < -1.0 + 2.1 * rise)
        tip = np.clip(1 - np.abs((turn / TAU - st["roll"] * 0.25) % 1.0 - 0.5) * 6, 0, 1) * (np.abs(tall - (-1.0 + 2.1 * rise)) < 0.25)
        cord = np.maximum(wound * 0.7, tip)
        rgb += (c["cord"] - rgb) * (cord * face * (alive if hush else gain))[:, None]
    # --- the hum
    i, face = st["crown"]
    hum = min(1.0, st["voice"] * 1.5) * s.hero_light
    rgb[i] += (c["hum"] - rgb[i]) * (face * (hum * 0.8 * gain))[:, None]
    t = st["pulled"]
    if t < 1.0:  # the cord comes off
        rgb += (c["cord"] - rgb) * np.float32((1 - t) ** 2 * 0.85 * alive)
    f.light("whip", c["cord"], 0.3 + 0.7 * thump)
    f.light("topple", c["red"], 1.0 if fall else 0.3)
