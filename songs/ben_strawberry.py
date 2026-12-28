"""A blender full of strawberries, and somebody who can't leave the pulse button alone.

The cube is the jug. Whole strawberries sit up the posts, red with a green top, and the two steel blades lie on
the floor. Every kick is a jab at the button: the blades jump round and the berries are thrown up the posts and
fall back. The bass is how fast the blades keep turning between jabs. Each stab of the keys splashes pink up to
the top of the jug.

It goes on like that for a long time, and it shows: every eight bars the berries are chopped smaller and there
are more of them, and the pink at the bottom of the jug is deeper. In the breakdown the hand comes off the button,
and it's the keys that make the berries jump, a few at a time. In the build the jabs come faster and faster, the
blades wind up and the pink climbs the jug. The drop is the moment the dial goes to full: no berries left, only
pink, climbing the posts in a wave that races round the jug with white froth on top of it. Every eight bars it
blends another way: two waves going backwards with red bits in them, then the whole jug surging on the kick.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strawberry (Original Mix)", "artist": "Mark Funk, Danny Cruz", "bpm": 122.0, "seconds": 305}
SWATCHES = {"berry": "#ff1838", "leaf": "#30d850", "pink": "#ff5c98", "steel": "#f2f0ff"}
KNOBS = {"chunks": Knob(1.0, 0.5, 1.6), "froth": Knob(1.0, 0.0, 1.8)}
PADS = {"pulse": Pad("fire", "steel"), "full": Pad("hold", "pink")}
SPOTS = ((0, -0.45), (1, -0.15), (2, -0.5), (3, -0.2), (1, -0.7), (0, 0.1), (3, -0.75), (2, 0.05),
         (0, -0.8), (1, 0.3), (2, -0.25), (3, 0.25))  # which post each berry is on, and where it rests
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.07  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (304, "break"), (336, "build"), (360, "drop"), (608, "outro"))  # in beats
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
    sides = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
        j = np.flatnonzero(top & (x * sx > -0.1) & (z * sz > -0.1))
        sides.append((i, y[i], j, (np.abs(x[j] - sx) + np.abs(z[j] - sz)).astype(np.float32), 1.0 if sz > 0 else 0.6,
                      float(np.arctan2(sz, sx))))
    floor = np.flatnonzero(low & ~post)
    return begin(Hero("stab", 350, 2200), sides=sides, floor=(floor, turn[floor], face[floor]),
                 blade=0.0, jab=9.0, tossed=[9.0, 9.0], splash=9.0, swirl=0.0, on=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    full = act == "drop" or f.pad["full"].held
    loud = act == "groove" or full
    hush = act == "build" and togo < 1.1
    for key in ("jab", "splash", "on"):
        st[key] += beats
    st["tossed"] = [t + beats for t in st["tossed"]]
    if act == "build" and st["tick"] and not hush:  # faster and faster
        st["jab"], st["tossed"][int(st["roll"]) % 2] = 0.0, 0.0
    if act == "break" and st["hero"].note and min(st["tossed"]) > 0.4:  # the keys make them jump
        st["tossed"][int(into * 2) % 2] = 0.0
    if (s.ear.beat and s.drive > 0.3 and loud) or f.pad["pulse"].pressed:
        st["jab"], st["tossed"][n % 2] = 0.0, 0.0
    if st["hero"].note and st["splash"] > 1.4 and (loud or act == "break") or (st["tick"] and st["rise"] > 0.5 and int(st["roll"]) % 4 == 0):
        st["splash"] = 0.0
    if act == "drop" and st["new"]:
        st["on"] = 0.0
    stage = min(3, int(into // 32)) if act == "groove" else 0 if act == "intro" else 3  # how chopped it is
    gain = alive * (0.15 if hush else 1.0)

    # --- the blades on the floor: two arms, a jab on the kick and the bass between
    spin = (4.0 if full else 1.2 * st["bass"] + 3.0 * float(np.exp(-st["jab"] / 0.2))) if loud else 0.0
    if act == "build":
        spin = 0.0 if hush else 0.5 + 5.0 * st["rise"] ** 2 + 2.0 * float(np.exp(-st["jab"] / 0.2))
    elif act == "break":
        spin = 0.3 + 1.5 * min(1.0, st["voice"] * 2)
    kind = int(into // 32) % 3 if act == "drop" else 0  # how it's blending
    st["blade"] = (st["blade"] + spin * beats) % np.pi
    i, turn, face = st["floor"]
    arm = np.maximum(near(turn, st["blade"], 0.35), near(turn, st["blade"] + np.pi, 0.35))
    rgb[i] = (arm * face * ((0.45 + 0.55 * thump) * gain))[:, None] * c["steel"]
    if full:
        rgb[i] += ((1 - arm) * face * ((0.35 + 0.4 * st["bass"]) * gain))[:, None] * c["pink"]

    st["swirl"] = (st["swirl"] + (np.pi / 2) * (0.4 + 1.6 * thump) * beats) % TAU
    many = (4, 6, 9, 12)[stage]
    size = (0.2, 0.15, 0.11, 0.08)[stage] * f.knob["chunks"]
    for k, (i, tall, j, out, face, angle) in enumerate(st["sides"]):
        if full:  # a wave of pink going round the jug, with froth on it
            top = (-0.1 + 0.75 * np.cos(angle - st["swirl"]) + 0.15 * thump, 0.0 + 0.6 * np.cos(2 * (angle + st["swirl"])) + 0.15 * thump, -0.15 + 0.95 * thump)[kind]
            body = np.clip((top - tall) * 6, 0, 1) * (0.75 + 0.25 * ((tall * 4 + st["swirl"]) % 1.0 < 0.5))
            rgb[i] = (body * face * gain)[:, None] * c["pink"]
            if kind:  # with bits of berry going round in it
                bits = (body > 0) * ((tall * 2 - st["swirl"] * 0.6 + k * 0.25) % 1.0 < 0.18)
                rgb[i] += (c["berry"] - rgb[i]) * (bits * face * gain)[:, None]
            froth = blob(tall, top, 0.12) * f.knob["froth"]
            rgb[i] += (c["steel"] - rgb[i]) * (np.clip(froth, 0, 1) * face * gain)[:, None]
            if top > 0.55:  # and over the rim
                rgb[j] = ((out < 1.6 * (top - 0.55)) * face * gain)[:, None] * c["pink"]
            continue
        deep = -1.0 + 0.22 * stage + 0.05 * thump + 0.9 * st["rise"]  # the pink in the jug, climbing in the build
        jug = (np.clip((deep - tall) * 8, 0, 1) * (0.7 * face * gain))[:, None] * c["pink"]
        for m, (where_, rest) in enumerate(SPOTS[:many]):
            if where_ != k:
                continue
            t = st["tossed"][m % 2]
            up = rest + (0.55 if loud else 0.35 + 0.3 * st["rise"]) * np.sin(np.pi * min(t * (1.1 + 2.0 * st["rise"]), 1.0))  # up, and back
            berry = blob(tall, up, size)
            jug += (c["berry"] * (face * gain) - jug) * np.clip(berry * 3, 0, 1)[:, None]
            jug += (c["leaf"] * (face * gain) - jug) * np.clip(blob(tall, up + size, size * 0.45) * 3, 0, 1)[:, None]
        rgb[i] = jug
        t = st["splash"]
        if t < 1.0:
            rgb[j] += ((out < 0.5) * face * ((1 - t) * 0.8 * gain * s.hero_light))[:, None] * c["pink"]
    t = st["on"]
    if t < 1.0:
        rgb += (c["steel"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("pulse", c["steel"], 0.3 + 0.7 * thump)
    f.light("full", c["pink"], 1.0 if full else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
