"""The control tower of an airport at night, with everything under control.

The radar is the top of the cube: a green arm that sweeps steadily round it, once every four beats, leaving a
glow that fades behind it. The runway is the floor: two rows of amber lights down the sides, with a white pulse
that runs along them towards the crowd on every kick, the way approach lights do. Each stab of the lead is an
aircraft coming in: a white landing light that sinks down one of the back posts and rolls out along the runway to
the front. The red light on the tower winks on the top front corners, one side and then the other.

In the breakdown there's nothing in the sky and the radar turns alone. In the build they stack up: aircraft
circling round the top of the cube in a queue that gets longer and faster, while the sweep speeds up and the
runway lights run quicker. Then the drop: cleared to land, all of them, a landing light down every post on every
kick and the runway streaming. Every eight bars the wind changes: take-offs, everything running upwards and away,
and then two runways in use, the posts taking turns in pairs.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Deep Control (Original Mix)", "artist": "Ugo Banchi", "bpm": 127.0, "seconds": 319}
SWATCHES = {"radar": "#28f078", "runway": "#ffa41c", "landing": "#f6f9ff", "tower": "#ff2030"}
KNOBS = {"sweep": Knob(1.0, 0.5, 2.0), "runway": Knob(1.0, 0.0, 1.6)}
PADS = {"land": Pad("fire", "landing"), "hold": Pad("hold", "radar")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.13  # seconds to the first beat
PLAN = ((0, "groove"), (112, "break"), (144, "build"), (160, "drop"), (208, "break"), (224, "build"), (240, "drop"), (320, "break"), (432, "build"), (448, "drop"), (528, "break"), (544, "build"), (560, "drop"))  # in beats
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
    roof = np.flatnonzero(top)
    sides = np.flatnonzero(low & (np.abs(z) < 0.9))
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    beacon = np.flatnonzero((y > 0.86) & (z > 0.86) & (np.abs(x) > 0.86))
    return begin(Hero("stab", 350, 2400), roof=(roof, (((0.25 * np.pi - turn[roof]) % TAU) / TAU).astype(np.float32), face[roof]),
                 sides=(sides, (1 - z[sides]) / 2, np.abs(x[sides]) > 0.72, x[sides] > 0, face[sides]),
                 posts=(posts, y[posts], which, face[posts]), beacon=(beacon, x[beacon] > 0),
                 sweep=0.0, came=9.0, side=0, stack=0.0, clear=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    hold = f.pad["hold"].held or act == "break"
    loud = act in ("groove", "drop") and not hold
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not hold else -1
    st["came"] += beats
    st["clear"] += beats
    if act == "drop" and st["new"]:
        st["clear"] = 0.0
    if (st["hero"].note and st["came"] > 3.0 and act in ("groove", "intro")) or f.pad["land"].pressed:
        st["came"], st["side"] = 0.0, 1 - st["side"]
    st["sweep"] += beats * 0.25 * f.knob["sweep"] * (1 + 2.5 * st["rise"] + (1.0 if act == "drop" else 0.0))
    st["stack"] += beats * (0.1 + 0.5 * st["rise"])
    gain = alive * (0.15 if hush else 1.0)
    up = kind == 1

    # --- the radar, and the stack in the build
    i, round_, face = st["roof"]
    behind = (st["sweep"] - round_) % 1.0
    glow = np.clip(1 - behind / 0.8, 0, 1) ** 1.5
    out = (glow * face * ((0.8 + 0.2 * thump) * (alive if hush else gain)))[:, None] * c["radar"]
    if act == "build":
        for k in range(1 + int(st["rise"] * 5.99)):
            blip = np.clip(1 - np.abs((round_ - st["stack"] + k * 0.09 + 0.5) % 1.0 - 0.5) / 0.022, 0, 1)
            out += (c["landing"] - out) * (blip * face * gain)[:, None]
    rgb[i] = out
    # --- the runway
    i, along, edge, right, face = st["sides"]
    lamp = ((along * 10) % 1.0 < 0.55) * edge * (0.55 + 0.35 * st["bass"])
    k = st["kick"] if loud else (st["roll"] % 1.0 if act == "build" else 9.0)
    run = np.clip(1 - np.abs(along - (1.2 - 1.4 * k if not up else -0.2 + 1.4 * k)) / 0.2, 0, 1) * edge * (k < 1.0)
    out = (lamp * face * (f.knob["runway"] * gain))[:, None] * c["runway"]
    out += (c["landing"] - out) * (run * face * (f.knob["runway"] * gain))[:, None]
    t = st["came"] - 0.8
    if 0 < t < 1.6:
        roll = np.clip(1 - np.abs(along - (1.0 - t / 1.6)) / 0.12, 0, 1) * edge * (right == bool(st["side"]))
        out += (c["landing"] - out) * (roll * face * gain)[:, None]
    rgb[i] = out
    # --- the posts: aircraft coming down (or going up)
    i, tall, which, face = st["posts"]
    out = (((tall * 5) % 1.0 < 0.25) * face * ((0.3 + 0.3 * st["bass"]) * gain))[:, None] * c["radar"]  # the tower
    t = st["came"]
    if t < 0.8 and kind < 0:
        light = np.clip(1 - np.abs(tall - (1.0 - 2.5 * t)) / 0.2, 0, 1) * (which == (2 if st["side"] else 3))
        out += (c["landing"] - out) * (light * face * gain)[:, None]
    if kind >= 0:
        on = ((which < 2) == (n % 2 == 0)) if kind == 2 else True
        k = min(1.0, st["kick"])
        height = (1.1 - 2.4 * k) if not up else (-1.1 + 2.4 * k)
        tail = np.clip(1 - ((tall - height) * (-1 if up else 1)) / 0.6, 0, 1) * (((tall - height) * (-1 if up else 1)) > -0.05) * on
        out = (tail * face * gain)[:, None] * c["landing"]
        strobe = ((tall * 5) % 1.0 < 0.25) * (0.25 + 0.3 * thump) * ~np.asarray(tail > 0.05)
        out += (strobe * face * gain)[:, None] * c["radar"]
    elif act == "build":
        out = (((tall * 5 - st["roll"] * 0.25) % 1.0 < 0.2) * (tall > 1.0 - 1.9 * st["rise"]) * face * (0.5 * gain))[:, None] * c["radar"]
    rgb[i] = out
    # --- the red light on the tower
    i, right = st["beacon"]
    wink = (right == bool((n // 2) % 2)) * (0.4 + 0.6 * thump) if not hold else 0.5 + 0.5 * np.sin(into * 3)
    rgb[i] = c["tower"] * (np.asarray(wink, np.float32).reshape(-1, 1) * (alive if hush else gain))
    t = st["clear"]
    if t < 1.0:
        rgb += (c["landing"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("land", c["landing"], 0.3 + 0.7 * thump)
    f.light("hold", c["radar"], 1.0 if hold else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
