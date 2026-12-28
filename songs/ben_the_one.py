"""A hole in one. One green, one flag, one ball.

The floor of the cube is the green, striped light and dark the way it's mown, rippling with the bass. The flag is
at the front on the right: a thin white pole up that post with a red flag at the top that snaps out along the top
bar on every kick, as if there's a wind. Each stab of the lead is a tee shot from the far back corner: a white
ball that climbs the back left post, flies across the top of the cube and drops down the flagpole, and a ring
spreads over the green where it lands. They all land close. None goes in.

In the breakdown the wind drops and the flag hangs. The build is the putt: one ball rolling along the front of the
green towards the hole, slower than you can stand, while the flag flutters faster and the green goes dark behind
it. It stops on the lip. The drop is the ball going in: gold shoots up the flagpole and out along the top, and the
green beats with the kick. Every eight bars the celebration changes: balls jumping out of the hole up every post
in turn, and then a flag flying on all four.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The One (Original Mix)", "artist": "VNSSA, Dominique Gomez, Mz Worthy", "bpm": 130.0, "seconds": 291}
SWATCHES = {"green": "#18d050", "ball": "#f6faff", "flag": "#ff2838", "gold": "#ffc820"}
KNOBS = {"wind": Knob(1.0, 0.0, 2.0), "green": Knob(1.0, 0.0, 1.6)}
PADS = {"tee": Pad("fire", "ball"), "calm": Pad("hold", "green")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.10  # seconds to the first beat
PLAN = ((0, "groove"), (96, "break"), (112, "build"), (128, "drop"), (256, "break"), (368, "build"), (384, "drop"), (624, "outro"))  # in beats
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
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)  # 1 the flag, 3 the tee
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    away = np.abs(x[roof] - 1) + np.abs(z[roof] - 1)  # along the top, from the flag corner
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, x[floor], z[floor], face[floor]), roof=(roof, away / 4, x[roof], z[roof], face[roof]),
                 shot=9.0, sunk=9.0, wave=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    calm = f.pad["calm"].held or act == "break"
    loud = act in ("groove", "drop") and not calm
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not calm else -1
    st["shot"] += beats
    st["sunk"] += beats
    st["wave"] += beats * (0.25 + 1.5 * st["rise"])
    if act == "drop" and st["new"]:
        st["sunk"] = 0.0
    if (st["hero"].note and st["shot"] > 3.0 and act in ("groove", "intro")) or f.pad["tee"].pressed:
        st["shot"] = 0.0
    gain = alive * (0.15 if hush else 1.0)
    t = st["shot"] / 2.4  # the flight: up the back post, over the top, down the pole
    wind = (0.3 + 0.7 * thump) * f.knob["wind"] if loud else 0.1 if calm else 0.3 + 0.5 * abs(np.sin(np.pi * st["roll"]))

    # --- the green
    i, across, depth, face = st["floor"]
    mown = ((across + depth) * 2.5 + 0.15 * np.sin(st["wave"])) % 1.0 < 0.5
    dark = (depth < -1.0 + 2.0 * st["rise"]) if act == "build" else False
    level = (0.3 + 0.4 * st["bass"] + (0.3 * thump if act == "drop" else 0.0)) * f.knob["green"]
    out = ((0.45 + 0.55 * mown) * ~np.asarray(dark) * face * (level * gain))[:, None] * (c["gold"] if kind == 1 and n % 2 else c["green"])
    land = st["shot"] - 2.4
    if 0 < land < 2.0:
        far = np.abs(across - 0.9) + np.abs(depth - 0.9)
        out += (c["ball"] - out) * (np.clip(1 - np.abs(far - 1.5 * land) * 4, 0, 1) * (1 - land / 2.0) * face * gain)[:, None]
    if act == "build":  # the putt, along the front
        putt = np.clip(1 - np.abs(across - (-0.9 + 1.75 * st["rise"])) / 0.1, 0, 1) * (depth > 0.72)
        out += (c["ball"] - out) * (putt * (alive if hush else gain))[:, None]
    rgb[i] = out
    # --- the posts: the pole, the ball going up and coming down, and the party
    i, tall, which, face = st["posts"]
    pole = (which == 1) | (kind == 2)
    out = (pole * ((tall * 6) % 1.0 < (0.35 if kind == 2 else 0.75)) * face * (0.45 * gain))[:, None] * c["ball"]
    if kind >= 0:
        shoot = np.clip(1 - np.abs(tall - (-1.0 + 2.6 * min(1.0, st["kick"]))) / 0.4, 0, 1) * ((which == 1) | (kind == 2))
        out += (c["gold"] - out) * (shoot * face * gain)[:, None]
    if kind == 1:  # balls jumping out, up each post in turn
        k = min(1.0, st["kick"])
        hop = np.clip(1 - np.abs(tall - (-1.0 + 6.0 * k * (1 - k))) / 0.14, 0, 1) * (which == n % 4)
        out += (c["ball"] - out) * (hop * face * gain)[:, None]
    if t < 1.0:
        up = np.clip(1 - np.abs(tall - (-1.0 + 6.0 * t)) / 0.14, 0, 1) * (which == 3) * (t < 0.34)
        down = np.clip(1 - np.abs(tall - (1.0 - 6.0 * (t - 0.67))) / 0.14, 0, 1) * (which == 1) * (t > 0.67)
        out += (c["ball"] - out) * ((up + down) * face * gain)[:, None]
    rgb[i] = out
    # --- the top: the flag, and the ball flying over
    i, away, ax, az, face = st["roof"]
    flags = (((np.abs(np.abs(ax) - 1) + np.abs(np.abs(az) - 1)) / 4) if kind == 2 else away) < 0.07 + 0.11 * wind
    flap = 0.7 + 0.3 * np.sin(away * 60 - st["wave"] * 6)
    out = (flags * flap * face * (alive if hush else gain))[:, None] * c["flag"]
    if kind >= 0:
        ray = ((away * 6 - st["sunk"] * 0.5) % 1.0 < 0.25) * ~flags * (0.3 + 0.5 * thump)
        out += (ray * face * gain)[:, None] * c["gold"]
    if 0.33 < t < 0.67:
        fly = np.clip(1 - np.abs((1 - away * 2) - (t - 0.33) * 3) / 0.08, 0, 1)
        out += (c["ball"] - out) * (fly * face * gain)[:, None]
    rgb[i] = out
    t = st["sunk"]
    if t < 1.0:
        rgb += (c["gold"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("tee", c["ball"], 0.3 + 0.7 * thump)
    f.light("calm", c["green"], 1.0 if calm else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
