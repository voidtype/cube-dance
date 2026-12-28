"""A ladybird in long grass, deciding whether to fly.

The grass is the bottom of the cube: green blades up the lower part of every post, swaying with the bass, and green
along the floor. The ladybird is on the front of the cube: a red dome as long as half a bar, with dark spots on
its back and a small pale head. It crawls round the four front edges, and every kick is a scuttle forward. Each
stab of the lead it lifts its wing cases for a moment and the pale wings underneath flick out on either side.

In the breakdown it stops and cleans its feelers. In the build it climbs to the highest point it can find, the
middle of the top bar, and its wing cases open wider and wider, the red splitting apart down the middle while the
wings underneath buzz. It waits a beat. The drop is the take-off: it's away, flying laps round the top of the
cube with its wings a pale blur on both sides and the grass streaming past below. Every eight bars the flight
changes: a yellow one joins it, going the other way, and then it comes down and bounces from blade to blade.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Coccinelle (Original Mix)", "artist": "Calabasa", "bpm": 128.0, "seconds": 406}
SWATCHES = {"red": "#ff1a1a", "wing": "#fff0c4", "grass": "#24c83c", "yellow": "#ffd21e"}
KNOBS = {"grass": Knob(1.0, 0.0, 1.6), "scuttle": Knob(1.0, 0.4, 2.0)}
PADS = {"wings": Pad("fire", "wing"), "stop": Pad("hold", "grass")}
PUNCH = 0.15
GLOW = 0.2
DIP = 0.45
LIFT = 0.82
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (192, "break"), (208, "build"), (224, "drop"), (400, "break"), (464, "build"), (480, "drop"), (528, "build"), (544, "drop"), (592, "build"), (608, "drop"), (784, "build"), (800, "drop"), (848, "outro"))  # in beats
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
    rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))
    posts = np.flatnonzero(post & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor = np.flatnonzero(low & ~post)
    roof = np.flatnonzero(top)
    return begin(Hero("stab", 350, 2400), front=(front, rim.astype(np.float32)), posts=(posts, y[posts], which, x[posts], face[posts]),
                 floor=(floor, turn[floor] / TAU, face[floor]), roof=(roof, (((0.25 * np.pi - turn[roof]) % TAU) / TAU).astype(np.float32), face[roof]),
                 at=1.0, flick=9.0, fly=0.0, off=9.0, sway=0.0)


def bug(c, behind, long, open_, tone):
    """A ladybird by how far behind its nose each light is: (which lights, colours)."""
    b = behind / long
    head = b < 0.14
    back = (b >= 0.14) & (b < 1.0)
    spot = back & (((b - 0.14) * 3.5) % 1.0 > 0.62)
    split = back & (np.abs(b - 0.57) < 0.4 * open_)
    colour = np.where(head[:, None], c["wing"], np.where(split[:, None], c["wing"] * 0.9, tone))
    return (head | back) & ~(spot & ~split), colour


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    stop = f.pad["stop"].held or act == "break"
    loud = act in ("groove", "drop") and not stop
    hush = act == "build" and togo < 1.1
    kind = (nth - 1) % 3 if act == "drop" and not stop else -1
    st["flick"] += beats
    st["off"] += beats
    st["sway"] += beats * (0.3 + (1.5 if act == "drop" else 0.0))
    if act == "drop" and st["new"]:
        st["off"] = 0.0
    if (st["hero"].note and st["flick"] > 1.9 and act != "drop") or f.pad["wings"].pressed:
        st["flick"] = 0.0
    if loud and kind < 0:
        st["at"] = (st["at"] + beats * (0.04 + 0.55 * thump) * f.knob["scuttle"]) % 8
    elif act == "build":
        st["at"] += ((5.45 - st["at"] + 4) % 8 - 4) * (1 - np.exp(-beats / 2.0))  # up to the middle of the top bar
    st["fly"] += beats * (0.2 + 0.2 * thump)
    flick = max(0.0, 1 - st["flick"] / 0.7)
    open_ = st["rise"] if act == "build" else flick * 0.5
    gain = alive * (0.15 if hush else 1.0)

    # --- the grass
    i, tall, which, across, face = st["posts"]
    height = 0.0 + 0.2 * np.sin(which * 1.9) + 0.12 * st["bass"] + (0.55 if kind in (0, 1) else 0.0)
    lean = 0.15 * np.sin(st["sway"] + which * 1.3)
    blade = (tall < height) * ((tall * 5 + lean * (tall + 1) * 3 + which * 0.3 + (st["sway"] * 0.25 if act == "drop" else 0.0)) % 1.0 < 0.6)
    out = (blade * face * ((0.5 + 0.35 * st["bass"] + (0.3 * thump if act == "drop" else 0.0)) * f.knob["grass"] * gain))[:, None] * c["grass"]
    if kind == 2:  # bouncing from blade to blade
        k = min(1.0, st["kick"])
        hop = np.clip(1 - np.abs(tall - (-0.2 + 2.2 * k * (1 - k) * 2)) / 0.22, 0, 1) * (which == n % 4)
        out += (c["red"] - out) * (hop * face * gain)[:, None]
    rgb[i] = out
    i, turn, face = st["floor"]
    rgb[i] = (((turn * 20 - (st["sway"] * 0.3 if act == "drop" else 0)) % 1.0 < 0.5) * face * ((0.3 + 0.35 * st["bass"]) * f.knob["grass"] * gain))[:, None] * c["grass"]
    # --- the ladybird on the front
    i, rim = st["front"]
    if kind < 0:
        lit, colour = bug(c, (st["at"] - rim) % 8, 1.0, open_, c["red"])
        rgb[i[lit]] = colour[lit] * (alive if hush else gain)
        wing = np.clip(1 - np.abs(np.abs((st["at"] - 0.5 - rim + 4) % 8 - 4) - 0.75) / 0.25, 0, 1) * max(flick, st["rise"] * (0.6 + 0.4 * (int(st["roll"] * 2) % 2)))
        rgb[i] += (c["wing"] - rgb[i]) * (wing * (alive if hush else gain) * 0.8)[:, None]
    # --- flying
    i, round_, face = st["roof"]
    if kind in (0, 1):
        out = np.zeros((len(i), 3), np.float32)
        for b, (tone, way) in enumerate(((c["red"], 1), (c["yellow"], -1))[:1 + (kind == 1)]):
            behind = ((st["fly"] * way + b * 0.4 - round_ * way)) % 1.0
            lit, colour = bug(c, behind, 0.26, 0.0, tone)
            blur = np.clip(1 - np.abs(behind - 0.1) / 0.3, 0, 1) * (~lit) * (0.5 + 0.5 * (int(into * 8) % 2))
            out += (c["wing"] - out) * (blur * face * gain * 0.7)[:, None]
            out[lit] = colour[lit] * (gain * face[lit])[:, None]
        rgb[i] = out
    elif kind < 0:
        rgb[i] = np.maximum(rgb[i], (((round_ * 12) % 1.0 < 0.25) * face * ((0.18 + 0.2 * st["bass"]) * gain))[:, None] * c["yellow"])
    t = st["off"]
    if t < 1.0:
        rgb += (c["wing"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("wings", c["wing"], 0.3 + 0.7 * thump)
    f.light("stop", c["grass"], 1.0 if stop else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
