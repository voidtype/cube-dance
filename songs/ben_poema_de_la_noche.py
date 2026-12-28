"""A poem of the night: the lamplighter going down a street at dusk, lighting the gas lamps one by one.

The street is the floor of the cube and the lamps are up at the top: one on each corner and one in the middle of
each bar, eight in all. The lamplighter is the small pale flame that walks round the street, a step on every kick.
When he comes under a lamp he reaches up with his pole and it blooms: a pool of gold that spreads along the bar and
a little way down the post. A lit lamp slowly burns lower, so he never finishes: by the time he's been all the way
round, the first ones need him again. Above the lamps is the night, deep blue and breathing with the bass. Each
stab of the lead is a moth that flutters round whichever lamp was lit last.

In the breakdown he sits down and the lamps burn low. In the build dusk comes on fast: the blue drains away, he
hurries, and the lamps gutter. For a beat it's dark. The drop is the whole street alight at once, every lamp
beating gold with the kick and moths round all of them. Through the long night it keeps changing: the lamps take
turns, odd and even, then strings of small lights run between them, and then a fog drifts through and softens
everything.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Poema De La Noche (Calabasa Remix)", "artist": "Lost.Act", "bpm": 126.0, "seconds": 482}
SWATCHES = {"gas": "#ffb22a", "night": "#2238e0", "moth": "#f6f6ff", "ember": "#ff5a12"}
KNOBS = {"pool": Knob(1.0, 0.5, 1.6), "night": Knob(1.0, 0.0, 1.6)}
PADS = {"light": Pad("fire", "gas"), "rest": Pad("hold", "night")}
LAMPS = 8
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.47  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (144, "build"), (164, "drop"), (496, "break"), (640, "build"), (656, "drop"), (992, "outro"))  # in beats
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
    round_ = (((0.25 * np.pi - turn) % TAU) / TAU).astype(np.float32)
    upper = np.flatnonzero(~low)
    # how far each light is from each lamp, going along the top bars and down the posts
    drop_ = (1 - y[upper]) * 0.5
    gap = np.stack([np.abs((round_[upper] - k / LAMPS + 0.5) % 1.0 - 0.5) * 8 + drop_ * 2.5 for k in range(LAMPS)]).astype(np.float32)
    floor = np.flatnonzero(low)
    return begin(Hero("stab", 350, 2400), upper=(upper, gap, round_[upper], y[upper], face[upper]),
                 floor=(floor, round_[floor], face[floor]), grain=np.random.default_rng(62).random(len(upper)).astype(np.float32),
                 lit=np.zeros(LAMPS), at=0.0, last=0, moth=9.0, fog=0.0, dawn=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    rest = f.pad["rest"].held or act == "break"
    loud = act in ("groove", "drop") and not rest
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not rest else -1
    st["moth"] += beats
    st["dawn"] += beats
    st["fog"] += beats * 0.06
    if act == "drop" and st["new"]:
        st["dawn"] = 0.0
    if st["hero"].note and st["moth"] > 0.9:
        st["moth"] = 0.0
    lit = st["lit"]
    lit *= float(np.exp(-beats / (24.0 if not rest else 60.0)))
    walk = beats * ((0.012 + 0.05 * thump) if loud and kind < 0 else (0.02 + 0.12 * st["rise"]) if act == "build" and not hush else 0.0)
    was = int(st["at"] * LAMPS + 0.5)
    st["at"] = (st["at"] + walk) % 1.0
    now = int(st["at"] * LAMPS + 0.5)
    if now != was or f.pad["light"].pressed:
        st["last"] = now % LAMPS
        lit[st["last"]] = 1.0
    if kind >= 0:
        lit[:] = 1.0
    elif hush:
        lit *= float(np.exp(-beats / 0.3))
    gain = alive * (0.15 if hush else 1.0)

    # --- the lamps, their pools of light, and the night above
    i, gap, round_, tall, face = st["upper"]
    night = (tall > 0.8) * ((round_ * 40) % 1.0 < 0.5) * (0.22 + 0.25 * st["bass"]) * f.knob["night"] * (1 - st["rise"])
    out = (night * face * gain)[:, None] * c["night"]
    pool = np.zeros(len(i), np.float32)
    for k in range(LAMPS):
        level = lit[k]
        if kind == 0:
            level *= 0.45 + 0.55 * thump * ((k + n) % 2)
        elif kind >= 1:
            level *= 0.6 + 0.4 * thump
        if act == "build":
            level *= 0.8 + 0.2 * np.sin(into * 2.0 + k * 2)
        if level > 0.02:
            np.maximum(pool, np.clip(level * f.knob["pool"] * 0.9 - gap[k], 0, 1) * (0.5 + 0.5 * level), out=pool)
    warm = c["ember"] + (c["gas"] - c["ember"]) * np.clip(pool * 1.6, 0, 1)[:, None]
    out += (warm - out) * (np.clip(pool * 2, 0, 1) * face * gain)[:, None]
    if kind == 1:  # strings of small lights between the lamps
        string = (tall > 0.8) * ((round_ * 48 - into * 0.25) % 1.0 < 0.3) * (pool < 0.2) * (0.35 + 0.3 * thump)
        out += (c["gas"] - out) * (string * face * gain)[:, None]
    if kind == 2:  # fog
        fog = np.clip(np.sin(TAU * (round_ * 2 - st["fog"]) + tall * 3) * 0.5 + 0.2, 0, 1) * 0.5
        out += (c["moth"] * 0.6 - out) * (fog * face * gain)[:, None]
    t = st["moth"]
    if t < 1.2:  # a moth
        which = range(LAMPS) if kind >= 0 else (st["last"],)
        for k in which:
            flutter = (gap[k] < 1.1) & ((st["grain"] * 29 + np.floor(t * 6) * 0.37 + k * 0.1) % 1.0 < 0.06)
            out[flutter] = c["moth"] * gain * s.hero_light
    rgb[i] = out
    # --- the street, and the lamplighter
    i, round_, face = st["floor"]
    cobble = ((round_ * 32) % 1.0 < 0.5) * (0.12 + 0.2 * st["bass"] + (0.3 * thump if kind >= 0 else 0.0))
    out = (cobble * face * gain)[:, None] * (c["gas"] if kind >= 0 else c["night"])
    if kind < 0:
        man = np.clip(1 - np.abs((round_ - st["at"] + 0.5) % 1.0 - 0.5) / 0.03, 0, 1)
        out += (c["moth"] - out) * (man * (alive if hush else gain))[:, None]
    rgb[i] = out
    t = st["dawn"]
    if t < 1.0:
        rgb += (c["gas"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("light", c["gas"], 0.3 + 0.7 * thump)
    f.light("rest", c["night"], 1.0 if rest else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
