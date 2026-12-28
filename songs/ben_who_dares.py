"""A tightrope walker with no net, and a crowd that doesn't dare look away.

The rope is the top bar at the front of the cube, a thin cream line. She's the bright white figure on it, and every
kick is one step along. She carries a long balancing pole, and you see its two ends as red marks on the front
posts: when she leans, one drops and the other rises, and each step sets them rocking before they settle. The crowd
is the floor, rows of teal faces swaying with the bass. When the voice comes in they gasp, and a pale wave runs out
along the floor from under her feet.

In the breakdown she stands still in the middle and the pole only drifts. In the build comes the drum roll: she
wobbles faster and wider, the crowd goes dark from the back to the front, and a gold spotlight climbs the posts to
find her. Everything holds for a beat. The drop is the moment she lets go and dances: back and forth across the
whole rope every two beats, with the pole ends flying. Every eight bars the act changes: a partner crosses the back
rope the other way, and then she turns somersaults, a ring of light going right round the front of the cube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Who Dares to Believe in Me", "artist": "Marco Lys & Plaster Hands", "bpm": 125.0, "seconds": 231}
SWATCHES = {"walker": "#fff0f6", "pole": "#ff3050", "crowd": "#18b0c0", "spot": "#ffc040"}
KNOBS = {"wobble": Knob(1.0, 0.3, 2.0), "crowd": Knob(1.0, 0.0, 1.6)}
PADS = {"gasp": Pad("fire", "crowd"), "freeze": Pad("hold", "spot")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (192, "break"), (208, "build"), (224, "drop"), (272, "build"), (288, "drop"), (320, "break"), (368, "build"), (384, "drop"))  # in beats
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
    ropes = [(np.flatnonzero(top & (z * sz > 0.72)), sz) for sz in (1, -1)]
    posts = np.flatnonzero(post & ~top & ~low)
    floor = np.flatnonzero(low)
    front = np.flatnonzero(z > 0.72)
    a, b = x[front], y[front]
    rim = np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b)))
    return begin(Hero("voice", 260, 1400), ropes=[(i, x[i] * sz, 1.0 if sz > 0 else 0.6) for i, sz in ropes],
                 posts=(posts, y[posts], np.where(x[posts] > 0, 1.0, -1.0), z[posts] > 0, face[posts]),
                 floor=(floor, x[floor], z[floor], face[floor]), loop=(front, rim.astype(np.float32)),
                 at=-0.6, way=1.0, tilt=0.0, sway=0.0, gasp=9.0, let=9.0, clock=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    freeze = f.pad["freeze"].held
    loud = act in ("groove", "drop") and not freeze
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not freeze else -1
    st["gasp"] += beats
    st["let"] += beats
    st["clock"] += beats
    if (st["hero"].note and st["gasp"] > 3.5 and act != "drop") or f.pad["gasp"].pressed:
        st["gasp"] = 0.0
    if act == "drop" and st["new"]:
        st["let"] = 0.0
    # --- where she is on the rope, and how she's leaning
    if kind >= 0:
        st["at"] = 0.8 * np.sin(np.pi * (n + min(1.0, st["kick"])) / 2)  # across and back every two beats
    elif act == "groove":
        if s.ear.beat and s.drive > 0.3:
            st["at"] += 0.11 * st["way"]
            st["sway"] += 0.5 * (1 if n % 2 else -1)  # each step sets the pole rocking
            if abs(st["at"]) > 0.72:
                st["way"] = -st["way"]
    else:
        st["at"] += (0.0 - st["at"]) * (1 - np.exp(-beats / 3.0))
    if act == "build" and not hush:
        st["sway"] = (0.3 + 1.3 * st["rise"]) * np.sin(np.pi * st["roll"])  # faster and wider
    else:
        st["sway"] *= float(np.exp(-beats / 0.5))
    lean = st["sway"] * f.knob["wobble"] + (0.9 * np.cos(np.pi * (n + min(1.0, st["kick"])) / 2) if kind >= 0 else 0.15 * np.sin(st["clock"] * 0.7))
    st["tilt"] += (lean - st["tilt"]) * (1 - np.exp(-beats / 0.12))
    gain = alive * (0.15 if hush else 1.0)
    here = float(np.clip(st["at"], -0.85, 0.85))

    # --- the crowd
    i, across, depth, face = st["floor"]
    dark = depth < -1.0 + 2.1 * st["rise"]  # they go dark from the back, in the build
    faces = ((across * 5 + depth * 5 + 0.25 * np.sin(st["clock"] * 0.8)) % 1.0 < 0.5) * (0.55 + 0.45 * st["bass"]) * ~dark
    t = st["gasp"]
    if t < 2.0:
        far = np.abs(across - here) + (1 - depth)
        faces = np.maximum(faces, np.clip(1 - np.abs(far - 2.2 * t) * 3, 0, 1) * (1 - t / 2.0) * 1.2)
    rgb[i] = (faces * face * (f.knob["crowd"] * gain))[:, None] * c["crowd"]
    # --- the pole: its two ends on the front posts (and the back ones, when her partner's up there)
    i, tall, side, front, face = st["posts"]
    tip = 0.15 - 0.6 * st["tilt"] * side * np.where(front, 1, -1)
    end = np.clip(1 - np.abs(tall - tip) / 0.2, 0, 1) * (front | (kind == 1))
    tent = ((tall * 3 + 0.5 * front) % 1.0 < 0.5) * (tall < -0.1) * (0.3 + 0.3 * st["bass"]) * (act != "build")  # the stripes of the big top
    out = (np.maximum(end, tent) * face * gain)[:, None] * c["pole"]
    if act == "build":  # the spotlight climbing to find her
        beam = np.clip((-1.0 + 2.1 * st["rise"] - tall) * 3, 0, 1) * ((tall * 3 - st["roll"] * 0.25) % 1.0 < 0.5) * front
        out += (beam * (0.6 * (alive if hush else gain)))[:, None] * c["spot"]
    rgb[i] = out
    # --- the rope and the walker (and her partner on the back rope)
    for k, (i, across, face) in enumerate(st["ropes"]):
        on = k == 0 or kind == 1
        spot = here if k == 0 else -here
        sag = np.clip(1 - np.abs(across - spot) / 0.5, 0, 1) * on
        line = (0.16 + 0.25 * sag + 0.2 * thump * loud) * (k == 0 or kind == 1)
        rgb[i] = (line * face * gain)[:, None] * c["spot"]
        figure = np.clip((0.17 - np.abs(across - spot)) * 14, 0, 1) * on
        rgb[i] += (c["walker"] - rgb[i]) * (figure * face * (alive if hush else gain))[:, None]
    if kind == 2:  # a somersault: once round the front of the cube every bar
        i, rim = st["loop"]
        turn_ = ((n + min(1.0, st["kick"])) * 2.0) % 8
        whirl = np.clip(1 - ((turn_ - rim) % 8) / 1.6, 0, 1)
        rgb[i] += (c["walker"] - rgb[i]) * (whirl * gain)[:, None]
    t = st["let"]
    if t < 1.0:
        rgb += (c["spot"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("gasp", c["crowd"], 0.3 + 0.7 * thump)
    f.light("freeze", c["spot"], 1.0 if freeze else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
