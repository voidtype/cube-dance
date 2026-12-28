"""The level meters on an old mixing desk, begging to be pushed into the red.

Each post is a meter made of chunky segments: green at the bottom, amber above, red at the very top. The front
left one is the bass, the front right is the voice, and the back two are the top end and the whole mix. Each has a
white dot that sticks at its highest point and then sinks. The kick has a meter of its own lying along the
floor at the front, opening out from the middle. The lead plays the same way along the top bar, in amber.

For a long time the desk is well behaved and nothing goes past amber. Every eight bars it changes how it shows the
levels: bars, then only the dots, then bars again with the kick on all four floor rails. In the build one hand
pushes every fader up together. The drop is the moment it all goes into the red: every meter slams to the top,
and the red segments spread along the top of the cube from every corner.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Beggin (Original Mix)", "artist": "Block & Crown", "bpm": 126.0, "seconds": 260}
SWATCHES = {"green": "#20e060", "amber": "#ffb020", "red": "#ff2030", "peak": "#f4f8ff"}
KNOBS = {"gain": Knob(1.0, 0.5, 1.6), "hold": Knob(1.0, 0.3, 3.0)}
PADS = {"clip": Pad("fire", "red"), "mute": Pad("hold", "green")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (256, "break"), (272, "build"), (288, "drop"), (368, "build"), (384, "drop"), (512, "outro"))  # in beats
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
    meters = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & ~top & (x * sx > 0) & (z * sz > 0))
        j = np.flatnonzero(top & (x * sx > -0.05) & (z * sz > -0.05))
        meters.append((i, ((y[i] + 1) / 1.8).astype(np.float32), j, (np.abs(x[j] - sx) + np.abs(z[j] - sz)).astype(np.float32),
                       1.0 if sz > 0 else 0.6))
    kick, lead = np.flatnonzero(low & ~post), np.flatnonzero(top & (z > 0.72) & ~post)
    return begin(Hero("stab", 350, 2200), meters=meters, lead=(lead, np.abs(x[lead]) / 0.72),
                 kicks=(kick, (np.minimum(np.abs(x[kick]), np.abs(z[kick])) / 0.72).astype(np.float32), z[kick] > 0.72, face[kick]),
                 level=[0.0] * 4, peak=[0.0] * 4, played=0.0, red=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive = st["thump"], st["alive"]
    ear, mute = s.ear, f.pad["mute"].held
    hush = act == "build" and togo < 1.1
    hot = act == "drop" and not mute
    st["red"] += beats
    if hot and st["new"] or f.pad["clip"].pressed:
        st["red"] = 0.0
    look = int(into // 32) % 3 if act == "groove" else 0  # bars, dots, bars with the kick all round
    push = f.knob["gain"] * (1.5 if hot else 0.85)
    heard = (st["bass"], min(1.0, st["voice"] * 1.5), float(ear.air), 0.35 + 0.5 * s.drive * (0.6 + 0.4 * thump))
    gain = alive * (0.15 if hush else 1.0)
    st["played"] += (min(1.0, st["hero"].level * 1.5) - st["played"]) * (1 - np.exp(-beats / 0.15))

    for k, (i, tall, j, out, face) in enumerate(st["meters"]):
        want = min(1.0, heard[k] * push)
        if act == "build":  # one hand on every fader
            want = min(1.0, 0.1 + 0.8 * into / max(into + togo, 1.0)) * (0.92 + 0.08 * np.sin(into * 9 + k))
        elif act in ("break", "intro", "outro") or mute:
            want *= 0.35
        elif not hot:
            want = min(want, 0.8)  # nothing past amber yet
        rate = 0.05 if want > st["level"][k] else 0.3
        st["level"][k] += (want - st["level"][k]) * (1 - np.exp(-beats / rate))
        st["peak"][k] = max(st["level"][k], st["peak"][k] - beats * 0.12 / f.knob["hold"])
        level, peak = st["level"][k], st["peak"][k]
        cell = (tall * 12) % 1.0 < 0.72
        tone = np.where((tall > 0.86)[:, None], c["red"], np.where((tall > 0.6)[:, None], c["amber"], c["green"]))
        bar = (tall < level) * cell * (0.3 if look == 1 else 1.0)
        rgb[i] = (bar * face * gain)[:, None] * tone
        dot = blob(tall, peak, 0.045)
        rgb[i] += (c["peak"] - rgb[i]) * (dot * face * gain)[:, None]
        if hot:  # past the top: red runs out along the top of the cube from this corner
            over = np.clip((level - 0.8) * 5, 0, 1) * (0.6 + 0.4 * thump)
            spill = (out < 0.95 * over) * ((out * 6) % 1.0 < 0.72)
            rgb[j] = (spill * face * gain)[:, None] * c["red"]
    # --- the kick along the floor, opening out from the middle of each rail
    i, mid, front, face = st["kicks"]
    reach = thump * (1.0 if hot else 0.8)
    show = (mid < reach) * ((mid * 6) % 1.0 < 0.72) * (front | (look == 2) | hot)
    tone = np.where((mid > 0.8)[:, None], c["red"], np.where((mid > 0.5)[:, None], c["amber"], c["green"]))
    rgb[i] = (show * face * gain * (0.4 if mute else 1.0))[:, None] * tone
    # --- the lead along the top bar at the front
    if not hot:
        i, mid = st["lead"]
        rgb[i] = ((mid < st["played"]) * ((mid * 6) % 1.0 < 0.72) * (gain * s.hero_light))[:, None] * c["amber"]
    t = st["red"]
    if t < 1.0:
        rgb += (c["red"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("clip", c["red"], 0.3 + 0.7 * thump)
    f.light("mute", c["green"], 1.0 if mute else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
