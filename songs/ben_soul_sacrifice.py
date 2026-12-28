"""A geyser. The floor of the cube is a hot pool, and something underneath it is losing patience.

The pool is teal, slopping round the floor with the bass. Every kick sends a short spurt of water up two of the
posts, front and then back, and it falls again. Each stab of the lead is a breath of white steam along the top of
the cube.

In the breakdown the water goes still and the rock under it starts to glow orange. In the build it boils: the
glow climbs most of the way up the posts with bubbles racing up through it faster and faster, the pool churns, and
steam bursts along the top. Then nothing, for one beat. The drop is the eruption: four columns all the way up the
posts, orange hot at the bottom and blue and teal above, surging with every kick and bursting out along the top in
white spray. In the second eruption the columns take it in turns, corner to corner, and swap colours as they go.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Soul Sacrifice", "artist": "Dombresky", "bpm": 126.0, "seconds": 232}
SWATCHES = {"water": "#28c0ff", "pool": "#00b098", "steam": "#f0f8ff", "rock": "#ff5a10"}
KNOBS = {"height": Knob(1.0, 0.5, 1.2), "steam": Knob(1.0, 0.0, 1.8)}
PADS = {"erupt": Pad("fire", "steam"), "simmer": Pad("hold", "rock")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.06  # seconds to the first beat
PLAN = ((0, "groove"), (96, "break"), (144, "build"), (160, "drop"), (256, "break"), (304, "build"), (328, "drop"))  # in beats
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
    jets = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
        j = np.flatnonzero(top & (x * sx > -0.2) & (z * sz > -0.2))
        jets.append((i, y[i], j, (np.abs(x[j] - sx) + np.abs(z[j] - sz)).astype(np.float32), 1.0 if sz > 0 else 0.6))
    floor, roof = np.flatnonzero(low & ~post), np.flatnonzero(top)
    return begin(Hero("stab", 350, 2200), jets=jets, floor=(floor, turn[floor], face[floor]),
                 roof=(roof, np.abs(np.abs(x[roof]) - np.abs(z[roof])), face[roof]),
                 up=[-1.0] * 4, shot=[9.0] * 4, slop=0.0, puff=9.0, flow=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    simmer = f.pad["simmer"].held
    loud = act in ("groove", "drop") and not simmer
    hush = act == "build" and togo < 1.1
    blown = act == "drop" and not simmer
    st["puff"] += beats
    st["flow"] += beats * 2.5
    if (st["hero"].note and st["puff"] > 1.4) or (st["tick"] and st["rise"] > 0.4 and int(st["roll"]) % 2 == 0):
        st["puff"] = 0.0
    shoot = []
    if loud and s.ear.beat and s.drive > 0.3:
        pair = (0, 2) if n % 2 else (1, 3)  # corner to corner
        shoot = [0, 1, 2, 3] if blown and nth < 2 else list(pair) if blown else [0, 1] if n % 2 else [2, 3]
    if blown and st["new"] or f.pad["erupt"].pressed:
        shoot = [0, 1, 2, 3]
    gain = alive * (0.12 if hush else 1.0)
    brew = 0.5 * min(1.0, into / 32) if act == "break" else 0.5 + 0.5 * st["rise"] if act == "build" else 1.0 if simmer else 0.0

    # --- the pool
    i, turn, face = st["floor"]
    st["slop"] += beats * (0.2 + 4.0 * st["rise"] if brew else 0.3 + 1.5 * st["bass"])  # it churns as it boils
    wave = np.clip((0.5 + 0.5 * np.sin(turn * 3 - st["slop"]) - 0.3) * 2, 0, 1)
    level = (0.35 if blown else 0.45 + 0.4 * st["bass"]) * (1 - 0.3 * brew)
    rgb[i] = (wave * face * (level * gain))[:, None] * c["pool"] + ((1 - wave) * face * ((0.7 * brew + 0.3 * blown * thump) * gain))[:, None] * c["rock"]

    for k, (i, tall, j, out, face) in enumerate(st["jets"]):
        if k in shoot:
            st["shot"][k] = 0.0
        st["shot"][k] += beats
        t = st["shot"][k]
        kicked = float(np.exp(-t / (0.9 if blown else 0.45)))
        if blown:
            goal = -1.0 + 2.1 * f.knob["height"] * (0.45 + 0.55 * kicked)
        elif loud:
            goal = -1.0 + 0.95 * kicked
        else:
            goal = -1.0
        st["up"][k] += (goal - st["up"][k]) * (1 - np.exp(-beats / (0.06 if goal > st["up"][k] else 0.3)))
        top = st["up"][k]
        streak = 0.7 + 0.3 * ((tall * 3 - st["flow"]) % 1.0 < 0.5)
        column = np.clip((top - tall) * 6, 0, 1) * streak
        cool = c["pool"] if (k + (n // 2 if nth >= 2 else 0)) % 2 else c["water"]
        paint = np.where((tall < -0.45 + 0.35 * kicked)[:, None], c["rock"], cool) if blown else c["water"]
        rgb[i] = (column * face * gain)[:, None] * paint
        rgb[i] += (c["steam"] - rgb[i]) * (blob(tall, top, 0.14) * (top > -0.9) * face * gain)[:, None]  # its white head
        if brew:  # the rock heating up under it
            heat = np.clip((-1.0 + 1.7 * brew - tall) * 5, 0, 1) * (0.6 + 0.4 * np.sin(st["flow"] + k) ** 2)
            bubble = (heat > 0) * ((tall * 2.5 - st["roll"] * 0.5 - k * 0.3) % 1.0 < 0.2) * (act == "build")
            rgb[i] += (c["steam"] - rgb[i]) * (bubble * face * (0.8 * gain))[:, None]
            rgb[i] += (heat * face * gain)[:, None] * c["rock"]
        if top > 0.9:  # and it bursts out along the top
            spray = np.clip((1.0 * kicked - out) * 5, 0, 1) * ((out * 6 + st["flow"]) % 1.0 < 0.6)
            rgb[j] = np.maximum(rgb[j], (spray * face * gain)[:, None] * c["steam"])
    # --- steam: a breath along the top from the middle of every side
    t = st["puff"]
    if t < 1.5 and not blown:
        i, mid, face = st["roof"]
        drift = blob(mid, 1.0 - 0.7 * t, 0.25) * ((1 - t / 1.5) * 0.7 * f.knob["steam"] * gain * s.hero_light)
        rgb[i] += (drift * face)[:, None] * c["steam"]
    f.light("erupt", c["steam"], 0.3 + 0.7 * thump)
    f.light("simmer", c["rock"], 1.0 if simmer else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
