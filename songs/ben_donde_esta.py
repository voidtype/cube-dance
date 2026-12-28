"""A weather vane on a roof, asking the wind where it is.

The vane is a gold arrow through the middle of the cube, with a short red tail on the other end. Every kick knocks
it round to point somewhere new, and it swings round and settles there. The wind is the bass: teal
streaks that blow along the top and the floor of the cube the way the arrow points, brighter when the bass is
loud. Each stab of the lead makes the arrow head flare white.

In the breakdown the wind drops and the vane creaks slowly round. In the build it starts to swing, further each
time. It stops dead for a beat, and the drop is the storm arriving: the vane is knocked a quarter turn on by every
kick, and the wind tears along every bar. In the second storm it spins the other way every two bars.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "DÓNDE ESTÁ (Extended Mix)", "artist": "YOURS", "bpm": 122.0, "seconds": 316}
SWATCHES = {"arrow": "#ffb020", "tail": "#ff2848", "wind": "#18c8b0", "flare": "#f0f6ff"}
KNOBS = {"arrow": Knob(1.0, 0.5, 2.0), "wind": Knob(1.0, 0.0, 2.0)}
PADS = {"gust": Pad("fire", "flare"), "calm": Pad("hold", "wind")}
WAYS = (0.0, 0.25, 0.5, 0.25, 0.0, 0.75, 0.5, 0.75)  # where it points after each kick, in turns
PUNCH = 0.15
GLOW = 0.15
DIP = 0.45
LIFT = 0.82
SWELL = 3
FIRST = 0.02  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (176, "build"), (192, "drop"), (448, "break"), (496, "build"), (512, "drop"))  # in beats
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
    rails = np.flatnonzero((low | top) & ~post)
    flat = np.abs(x[rails]) < 0.72  # a rail that runs left to right
    return begin(Hero("stab", 350, 2200), cos=np.cos(turn), sin=np.sin(turn), face=face, y=y,
                 rails=(rails, np.where(flat, x[rails], z[rails]), flat, face[rails]),
                 aim=0.0, goal=0.0, speed=0.0, blown=[0.0, 0.0], flare=9.0, storm=9.0, way=1.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    calm = f.pad["calm"].held
    loud = act in ("groove", "drop") and not calm
    hush = act == "build" and togo < 1.1
    for key in ("flare", "storm"):
        st[key] += beats
    if st["hero"].note and st["flare"] > 1.4 and loud:
        st["flare"] = 0.0
    if act == "drop" and st["new"] or f.pad["gust"].pressed:
        st["storm"], st["flare"] = 0.0, 0.0
    # --- where the arrow points: a spring, so it overshoots and shivers
    if act == "drop" and not calm:
        if nth >= 2 and s.ear.beat and n % 8 == 0:
            st["way"] = -st["way"]
        if s.ear.beat:  # on round to the next corner
            st["goal"] = np.round((st["goal"] - np.pi / 4) / (np.pi / 2)) * np.pi / 2 + np.pi / 4 + st["way"] * np.pi / 2
    elif loud:
        if s.ear.beat:
            st["goal"] = TAU * WAYS[n % 8] + np.pi / 4
    elif act == "build" and not hush:
        st["goal"] = np.pi / 4 + 1.4 * min(1.0, into / 12) * np.sin(np.pi * into / 2)  # swinging further
    elif not hush:
        st["goal"] += np.pi / 16 * beats
    left = min(beats, 1.0)
    while left > 0:
        d = min(left, 0.03)
        st["speed"] += ((st["goal"] - st["aim"]) * 90 - 19.0 * st["speed"]) * d
        st["aim"] += st["speed"] * d
        left -= d
    gain = alive * (0.15 if hush else 1.0)
    cs, sn = np.float32(np.cos(st["aim"])), np.float32(np.sin(st["aim"]))

    # --- the wind along the top and the floor, the way the arrow points
    i, where_, flat, face = st["rails"]
    gust = 0.9 if act == "drop" else 0.45 if loud else 0.08 + 1.2 * st["rise"]  # steady, so the streaks slide and never jump
    st["blown"][0] += beats * gust * f.knob["wind"] * float(cs)  # each rail gets as much wind as runs along it
    st["blown"][1] += beats * gust * f.knob["wind"] * float(sn)
    streak = ((where_ * 1.5 - np.where(flat, st["blown"][0], st["blown"][1]).astype(np.float32)) % 1.0 < (0.5 if act == "drop" else 0.3)) * 0.7
    rgb[i] = (streak * face * ((0.55 + 0.2 * st["bass"] if loud else 0.3 + 0.6 * st["rise"]) * gain))[:, None] * c["wind"]
    # --- the arrow
    along = st["cos"] * cs + st["sin"] * sn  # 1 at the head, -1 at the tail
    wide = (0.5 if act == "drop" else 0.34) * f.knob["arrow"]
    edge = np.float32(np.cos(wide))
    head = np.clip((along - edge) / (1 - edge) * 3, 0, 1) * st["face"]
    j = np.flatnonzero(head > 0)
    white = max(0.0, 1 - st["flare"] / 0.7)
    rgb[j] = (head[j] * gain)[:, None] * (c["arrow"] + (c["flare"] - c["arrow"]) * white)
    tip = j[st["y"][j] > 0.8]  # the point of it is always a little white
    rgb[tip] += (c["flare"] - rgb[tip]) * 0.5
    edge = np.float32(np.cos(wide * (1.0 if act == "drop" and into // 32 % 2 == 1 else 0.5)))  # now and then the tail is as big as the head
    feather = np.clip((-along - edge) / (1 - edge) * 3, 0, 1) * st["face"]
    j = np.flatnonzero(feather > 0)
    rgb[j] = (feather[j] * gain)[:, None] * c["tail"]
    t = st["storm"]
    if t < 1.0:
        rgb += (c["flare"] - rgb) * np.float32((1 - t) ** 2 * 0.55 * alive)
    f.light("gust", c["flare"], 0.3 + 0.7 * thump)
    f.light("calm", c["wind"], 1.0 if calm else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
