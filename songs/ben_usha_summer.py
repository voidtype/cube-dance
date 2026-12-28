"""The last day of summer heat, and the first rain of the monsoon.

The ground is the floor of the cube, baked amber and shimmering with the bass. The sky is the top: a few indigo
clouds that drift slowly round it. For a long time it only threatens. Each stab of the lead is one fat raindrop: a
pale streak down one post, and where it lands a patch of the ground turns green and spreads a little, then dries
back to amber. The kick is thunder a long way off, a dull pulse in the clouds.

In the breakdown the air is still and the ground just glows. In the build the clouds close in until they cover the
whole sky, the wind gets up, and the drops come quicker and quicker. Everything stops for one beat. The drop is the
rain: it comes down every post at once in long streaks, the whole ground turns green and splashes white on every
kick. Every eight bars the weather turns: the rain blows sideways, one post after another, and then the sun comes
out between showers and gold light climbs the posts through it.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Usha Summer (Original Mix)", "artist": "UN*DEUX", "bpm": 125.0, "seconds": 284}
SWATCHES = {"heat": "#ff8a12", "rain": "#a8dcff", "cloud": "#4838ff", "green": "#18d048"}
KNOBS = {"rain": Knob(1.0, 0.4, 2.0), "heat": Knob(1.0, 0.0, 1.6)}
PADS = {"drop": Pad("fire", "rain"), "still": Pad("hold", "heat")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (112, "build"), (128, "drop"), (192, "break"), (288, "build"), (312, "drop"))  # in beats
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
    corners = ((-1, 1), (1, 1), (1, -1), (-1, -1))
    far = np.stack([np.abs(x[floor] - a) + np.abs(z[floor] - b) for a, b in corners]).astype(np.float32)
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, face[posts]), floor=(floor, turn[floor], far, face[floor]),
                 roof=(roof, turn[roof] / TAU, face[roof]), grain=np.random.default_rng(56).random(len(posts)).astype(np.float32),
                 fell=[9.0] * 4, who=0, said=9.0, fall=0.0, drift=0.0, burst=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    still = f.pad["still"].held or act == "break"
    loud = act in ("groove", "drop") and not still
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not still else -1
    st["fell"] = [t + beats for t in st["fell"]]
    st["said"] += beats
    st["burst"] += beats
    if act == "drop" and st["new"]:
        st["burst"] = 0.0
    if (st["hero"].note and st["said"] > 0.9 and act in ("groove", "intro")) or f.pad["drop"].pressed or (act == "build" and st["tick"] and not hush):
        st["said"], st["who"] = 0.0, (st["who"] + 1 + (n % 2) * 2) % 4
        st["fell"][st["who"]] = 0.0
    st["fall"] += beats * 1.4 * f.knob["rain"]
    st["drift"] += beats * (0.02 + 0.2 * st["rise"])
    gain = alive * (0.15 if hush else 1.0)

    # --- the ground
    i, turn, far, face = st["floor"]
    shimmer = 0.55 + 0.45 * np.sin(turn * 6 + into * 0.8) * np.sin(turn * 4 - into * 0.5)
    level = (0.6 + 0.4 * st["bass"]) * f.knob["heat"]
    if kind >= 0:
        out = (shimmer * face * ((0.4 + 0.3 * thump) * gain))[:, None] * c["green"]
        splash = (np.floor(turn * 9) % 3 == n % 3) * thump * 0.8
        out += (c["rain"] - out) * (splash * face * gain)[:, None]
    else:
        out = (shimmer * face * (level * gain))[:, None] * c["heat"]
        for k in range(4):
            t = st["fell"][k] - 0.5
            if 0 < t < 6.0:
                wet = np.clip((min(1.0, t * 2) * 0.9 - far[k]) * 5, 0, 1) * (1 - t / 6.0)
                out += (c["green"] * (0.6 + 0.3 * st["bass"]) - out) * (wet * face * gain)[:, None]
        rgb[i] = out
    rgb[i] = out
    # --- the rain
    i, tall, which, face = st["posts"]
    out = np.zeros((len(i), 3), np.float32)
    if kind >= 0:
        on = (which == n % 4) | (which == (n + 1) % 4) if kind == 1 else True
        streak = (((tall + st["fall"] + st["grain"] * 0.15 + which * 0.31) % 0.5) < 0.2) * on
        out = (streak * (0.55 + 0.45 * thump) * face * gain)[:, None] * c["rain"]
        if kind == 2:  # the sun between showers
            sun = np.clip(1 - np.abs(tall - (-1.0 + 2.2 * min(1.0, st["kick"]))) / 0.4, 0, 1)
            out += (c["heat"] - out) * (sun * face * gain)[:, None]
    else:
        for k in range(4):
            t = st["fell"][k]
            if t < 0.5:
                out += (np.clip(1 - np.abs(tall - (1.0 - 4.0 * t)) / 0.3, 0, 1) * (tall > 1.0 - 4.0 * t - 0.05) * (which == k) * face * gain)[:, None] * c["rain"]
        if act == "build":  # the wind getting up
            gust = ((tall * 2 + which * 0.25 - st["roll"] * 0.25) % 1.0 < 0.12) * st["rise"]
            out += (gust * face * (0.6 * gain))[:, None] * c["cloud"]
    rgb[i] = out
    # --- the sky
    i, turn, face = st["roof"]
    cover = 0.25 + 0.75 * st["rise"] if act == "build" else 1.0 if kind >= 0 else 0.55
    cloud = np.clip(np.sin(TAU * (turn * 2 - st["drift"])) * 0.5 + np.sin(TAU * (turn * 3 + st["drift"] * 0.6)) * 0.5 + cover * 1.6 - 0.6, 0, 1)
    level = 0.5 + 0.35 * thump * loud + 0.3 * st["rise"]
    rgb[i] = (cloud * face * (level * (alive if hush else gain)))[:, None] * c["cloud"]
    t = st["burst"]
    if t < 1.0:
        rgb += (c["rain"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("drop", c["rain"], 0.3 + 0.7 * thump)
    f.light("still", c["heat"], 1.0 if still else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
