"""A festival of lights: rows of little oil lamps, and a hope that none of them goes out.

All round the floor of the cube, and in niches up the posts, stand small clay lamps, each with one flame: amber at the base and pale gold at
the tip, every one flickering in its own time. Somebody is going round with a taper, and on every kick it lights
the next lamp, so the ring of flames grows through the song; when the floor is full it starts on a second row round
the top. The flames stretch a little with the bass. Whenever the voice comes in, a breeze passes round the cube:
the flames it reaches bend low and turn to red embers, and then they pick up again. They always pick up again.

In the breakdown they burn low and steady. In the build the taper runs: lamps are lit up all four posts, faster
and faster, until the breeze comes back harder than before and for a beat there's nothing but embers. The drop is
every lamp blazing, tall and bright, leaping together on the kick. Every eight bars the lights change: tall and
short by turns, like a wave going round, and then the lamps set afloat, drifting round the floor on blue water.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Asha Forever (Extended Mix)", "artist": "UN*DEUX", "bpm": 124.0, "seconds": 330}
SWATCHES = {"flame": "#ff8610", "tip": "#fff0a8", "ember": "#d01c0c", "water": "#1c40e0"}
KNOBS = {"flicker": Knob(1.0, 0.0, 2.5), "breeze": Knob(1.0, 0.3, 2.0)}
PADS = {"breeze": Pad("fire", "ember"), "shelter": Pad("hold", "tip")}
LAMPS = 24  # round the floor, and the same again round the top
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (176, "build"), (192, "drop"), (240, "build"), (256, "drop"), (352, "break"), (400, "build"), (416, "drop"), (528, "outro"))  # in beats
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
    rings = []
    for m in (low, top):
        i = np.flatnonzero(m)
        round_ = ((0.25 * np.pi - turn[i]) % TAU) / TAU
        rings.append((i, round_.astype(np.float32), face[i]))
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    return begin(Hero("voice", 260, 1400), rings=rings, posts=(posts, y[posts], which, face[posts]),
                 lit=14.0, wind=9.0, drift=0.0, clock=0.0, blaze=9.0)


def flames(c, place, lit, tall, flick, clock, bent):
    """Lamps along a ring: (brightness, colours). place counts lamps; bent is how far the breeze has each one down."""
    lamp = np.floor(place)
    part = place % 1.0
    alive_ = lamp < lit
    quiver = 0.5 + 0.5 * np.sin(clock * (2.0 + (lamp * 0.618) % 1.0) + lamp * 2.4)
    size = (0.42 + 0.5 * tall + 0.12 * flick * quiver) * (1 - 0.7 * bent)
    body = (part < size) * alive_
    tone = np.where((part > size * 0.6)[:, None], c["tip"], c["flame"])
    tone = tone + (c["ember"] - tone) * np.asarray(bent, np.float32).reshape(-1, 1)
    return body * (0.75 + 0.25 * quiver), tone


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    shelter = f.pad["shelter"].held
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    st["wind"] += beats
    st["blaze"] += beats
    st["clock"] += beats * 2.0
    if act == "drop" and st["new"]:
        st["blaze"] = 0.0
    if ((st["hero"].note and st["wind"] > 5.0 and act != "drop") or f.pad["breeze"].pressed) and not shelter:
        st["wind"] = 0.0
    if act == "groove" and s.ear.beat:
        st["lit"] = st["lit"] + 1 if st["lit"] < 2 * LAMPS + 16 else 14.0
    elif act in ("intro", "break") and st["new"]:
        st["lit"] = 14.0
    if kind == 2:
        st["drift"] += beats * 0.03
    gain = alive
    w = st["wind"]
    lit = 2 * LAMPS if act in ("drop", "build") else st["lit"]

    for k, (i, round_, face) in enumerate(st["rings"]):
        place = ((round_ + (st["drift"] if k == 0 else 0)) % 1.0) * LAMPS
        gust = np.clip(1 - np.abs(round_ * 2.5 - (w - 0.2) * 1.6) / 0.6, 0, 1) * f.knob["breeze"] if w < 3.0 else 0.0
        if hush:
            gust = 0.95
        tall = 0.25 * st["bass"]
        if kind == 0:
            tall = 0.45 * thump
        elif kind == 1:
            tall = 0.45 * thump * ((np.floor(place) + n) % 2)
        elif act == "break":
            tall = -0.08
        body, tone = flames(c, place, lit - k * LAMPS, tall, f.knob["flicker"], st["clock"], np.clip(gust, 0, 0.95))
        out = (body * face * gain)[:, None] * tone
        if kind == 2 and k == 0:  # afloat
            out += ((body == 0) * (0.3 + 0.3 * np.sin(TAU * (round_ * 6 - into * 0.25))) * face * gain)[:, None] * c["water"]
        rgb[i] = out
    # --- the posts: lamps lit up them in the build, and their glow in the drop
    i, tall_, which, face = st["posts"]
    if act == "build":
        place = (tall_ + 0.9) / 1.8 * 8
        reach = 8 * st["rise"]
        body, tone = flames(c, place + which * 0.37, reach + which * 0.37, 0.1, f.knob["flicker"], st["clock"], 0.95 if hush else 0.0)
        rgb[i] = (body * face * gain)[:, None] * tone
    elif kind >= 0:
        place = (tall_ + 0.9) / 1.8 * 6
        body, tone = flames(c, place, 99, 0.35 * thump * ((which + n) % 2 if kind == 1 else 1), f.knob["flicker"], st["clock"], 0.0)
        rgb[i] = (body * face * gain)[:, None] * (c["water"] * 0.9 if kind == 2 else tone)
    else:  # three in niches on every post
        body, tone = flames(c, (tall_ + 0.9) / 1.8 * 3, 99, 0.2 * st["bass"] - (0.1 if act == "break" else 0.0), f.knob["flicker"], st["clock"], 0.9 * max(0.0, 1 - abs(w - 1.2)) if w < 3.0 else 0.0)
        rgb[i] = (body * face * gain)[:, None] * tone
    t = st["blaze"]
    if t < 1.0:
        rgb += (c["tip"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("breeze", c["ember"], 0.3 + 0.7 * thump)
    f.light("shelter", c["tip"], 1.0 if shelter else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
