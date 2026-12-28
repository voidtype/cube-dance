"""A wishing well, and what comes up when you let the bucket down deep inside.

The cube is the shaft of the well. Its walls are rings of warm stone, short amber bands up every post that slide
upwards as the bucket goes down: every kick lets out another arm's length of rope. The winch is the top of the
cube, gold teeth turning with it. Far below is the water, a dark blue shine round the floor that moves with the
bass. Each time the voice comes in somebody drops a coin: a gold glint falls down one of the front posts and a
ring spreads over the water where it lands.

In the breakdown the bucket hangs still and the water glimmers. The build is the haul: the winch turns faster and
faster and bright water climbs every post, from the floor to the top. For a beat it's all held there. The drop is
the bucket tipped out: water pours down all four posts in sheets on every kick and floods the floor. Every eight
bars the wish changes: coins raining down in gold, and then the well filling up and overflowing from the top.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All We Need (Deep Inside) (Original Mix)", "artist": "AYYBO", "bpm": 127.0, "seconds": 317}
SWATCHES = {"stone": "#ff8a1e", "water": "#18d8e8", "deep": "#1640ff", "coin": "#ffd838"}
KNOBS = {"stone": Knob(1.0, 0.0, 1.6), "pour": Knob(1.0, 0.4, 2.0)}
PADS = {"wish": Pad("fire", "coin"), "still": Pad("hold", "deep")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.03  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (176, "build"), (188, "drop"), (352, "break"), (400, "build"), (412, "drop"))  # in beats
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
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    return begin(Hero("voice", 260, 1400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, turn[floor], x[floor], z[floor], face[floor]), roof=(roof, turn[roof] / TAU, face[roof]),
                 grain=np.random.default_rng(36).random(len(posts)).astype(np.float32),
                 rope=0.0, coin=9.0, side=0, winch=0.0, off=9.0, glim=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    still = f.pad["still"].held or act == "break"
    loud = act in ("groove", "drop") and not still
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not still else -1
    st["coin"] += beats
    st["off"] += beats
    st["glim"] += beats * 0.3
    if act == "drop" and st["new"]:
        st["off"] = 0.0
    if (st["hero"].note and st["coin"] > 1.9 and act != "drop") or f.pad["wish"].pressed:
        st["coin"], st["side"] = 0.0, 1 - st["side"]
    pace = (0.05 + 0.5 * thump) if loud else 0.0 if hush or still else -(0.1 + 1.4 * st["rise"] ** 2)
    st["rope"] += beats * pace
    st["winch"] += beats * pace * 0.25
    gain = alive * (0.15 if hush else 1.0)

    # --- the walls going past, and whatever is in the shaft
    i, tall, which, face = st["posts"]
    wall = ((tall * 3 - st["rope"] + which * 0.5) % 1.0 < 0.3) * (0.3 + 0.3 * thump) * f.knob["stone"] * (0.5 if act == "drop" else 1.0)
    out = (wall * face * gain)[:, None] * c["stone"]
    if act == "build":  # hauled up: bright water climbing
        full = np.clip((-1.0 + 2.1 * st["rise"] - tall) * 4, 0, 1) * (0.55 + 0.25 * np.sin(tall * 9 - st["roll"] * 1.5))
        out += (c["water"] - out) * (full * face * (alive if hush else gain))[:, None]
    if kind in (0, 2):
        t = min(1.0, st["kick"]) * f.knob["pour"]
        if kind == 0:  # poured out in sheets, two posts and then the other two
            sheet = (tall > 1.0 - 3.0 * t) * (tall < 1.6 - 2.2 * t) * (which % 2 == n % 2)
        else:  # filling up, and over the top
            sheet = (tall < -1.0 + 2.0 * ((into % 32) / 32) + 0.3 * thump) * ((tall * 6 + st["glim"] * 4) % 1.0 < 0.7)
        out += (c["water"] - out) * (sheet * face * gain)[:, None]
    if kind == 1:  # coins raining down
        rain = (st["grain"] < 0.5) * (((tall + st["grain"] * 2 + into * 0.9) % 0.5) < 0.08)
        out += (c["coin"] - out) * (rain * face * gain)[:, None]
    t = st["coin"]
    if t < 0.6:
        glint = np.clip(1 - np.abs(tall - (1.0 - 3.6 * t)) / 0.12, 0, 1) * (which == st["side"])
        out += (c["coin"] - out) * (glint * face * gain)[:, None]
    rgb[i] = out
    # --- the water at the bottom
    i, turn, across, depth, face = st["floor"]
    shine = 0.5 + 0.5 * np.sin(turn * 4 + st["glim"] * TAU) * np.sin(turn * 3 - st["glim"] * 4)
    level = 0.3 + 0.5 * st["bass"] + (0.4 * thump if act == "drop" else 0.0)
    out = (shine * face * (level * gain))[:, None] * (c["water"] if act == "drop" else c["deep"])
    t = st["coin"] - 0.55
    if 0 < t < 2.0:
        far = np.abs(across - (0.9 if st["side"] else -0.9)) + np.abs(depth - 0.9)
        ring = np.clip(1 - np.abs(far - 1.6 * t) * 4, 0, 1) * (1 - t / 2.0)
        out += (c["coin"] - out) * (ring * face * gain)[:, None]
    rgb[i] = out
    # --- the winch
    i, turn, face = st["roof"]
    teeth = ((turn - st["winch"]) * 8) % 1.0 < 0.3
    level = (0.25 + 0.35 * thump) if loud else 0.2 + 0.7 * st["rise"]
    rgb[i] = (teeth * face * (level * gain))[:, None] * (c["water"] if kind == 2 else c["coin"])
    t = st["off"]
    if t < 1.0:
        rgb += (c["water"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("wish", c["coin"], 0.3 + 0.7 * thump)
    f.light("still", c["deep"], 1.0 if still else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
