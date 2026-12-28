"""A ballerina in a music box who can't dance any more until somebody winds her up.

She is the pink figure that turns round the posts of the cube: a pale head, a body, and a tutu that flares out
along the floor and the top when she spins. Each kick steps her to the next post. The gold comb of the music box
is the top bar at the front, and each note of the voice plucks one tooth of it. The spring is the mint band round
the floor, and it runs down as she dances: a little shorter every beat, until she's turning slowly in the dark.

Then the key turns. In the build the spring winds back round the floor in clicks, faster and faster, with her
held still. The drop is the moment it's let go: she is on two posts at once, opposite each other, spinning twice
round the cube every bar with her tutu right out, and the whole comb ringing. The spring starts running down again.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dance No More (Extended Mix)", "artist": "Kaleena Zanders, Sunday Scaries", "bpm": 127.02, "seconds": 202}
SWATCHES = {"dancer": "#ff4890", "skin": "#ffe8dc", "comb": "#ffc040", "spring": "#40e8b0"}
KNOBS = {"tutu": Knob(1.0, 0.3, 1.8), "spring": Knob(1.0, 0.4, 2.0)}
PADS = {"wind": Pad("hold", "spring"), "pluck": Pad("fire", "comb")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 3
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (64, "break"), (80, "build"), (97, "drop"), (160, "break"), (176, "build"), (193, "drop"), (224, "break"), (272, "build"), (289, "drop"), (416, "outro"))  # in beats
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
    spots = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
        j = np.flatnonzero((low | top) & ~post & ((x * sx > 0.72) | (z * sz > 0.72)) & (x * sx > -0.2) & (z * sz > -0.2))
        spots.append((i, y[i], j, (np.abs(x[j] - sx) + np.abs(z[j] - sz)).astype(np.float32), y[j] > 0,
                      1.0 if sz > 0 else 0.6))
    floor, comb = np.flatnonzero(low & ~post), np.flatnonzero(top & (z > 0.72) & ~post)
    return begin(Hero("voice", 260, 1400), spots=spots, floor=(floor, ((turn[floor] - np.pi / 2) % TAU) / TAU, face[floor]),
                 comb=(comb, np.floor((x[comb] + 0.72) / 1.44 * 12).clip(0, 11).astype(int)), rung=np.full(12, 9.0),
                 shown=np.zeros(4), wound=1.0, plucked=9.0, tooth=0, free=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    winding = f.pad["wind"].held or act == "build"
    loud = act in ("groove", "drop") and not winding
    st["plucked"] += beats
    st["free"] += beats
    st["rung"] += beats
    if act == "drop" and st["new"]:
        st["free"], st["wound"] = 0.0, 1.0
    # --- the spring: it runs down as she dances and is wound back in clicks
    if winding:
        clicks = 2 if togo > 8 else 4
        goal = np.floor(into * clicks) / max((into + togo) * clicks, 1.0) if act == "build" else 1.0
        st["wound"] = max(st["wound"], min(1.0, goal)) if act == "build" else min(1.0, st["wound"] + beats / 4)
    elif loud:
        st["wound"] = max(0.12, st["wound"] - beats / (96.0 * f.knob["spring"]))
    elif act in ("break", "outro"):
        st["wound"] = max(0.05, st["wound"] - beats / 24.0)
    power = st["wound"] if not winding else 0.0
    if (st["hero"].note and st["plucked"] > 0.45) or f.pad["pluck"].pressed:
        st["plucked"] = 0.0
        st["tooth"] = (st["tooth"] * 5 + 3) % 12
        st["rung"][st["tooth"]] = 0.0
    if act == "drop" and s.ear.beat:
        st["rung"][(n * 5) % 12] = 0.0  # the whole comb going
    gain = alive

    # --- the spring round the floor
    i, round_, face = st["floor"]
    coil = (round_ < st["wound"]) * ((round_ * 40) % 1.0 < 0.6)
    tick = 0.5 + 0.5 * thump if loud else 1.0 if winding and (into * 2) % 1.0 < 0.5 else 0.45
    rgb[i] = (coil * face * (0.85 * tick * gain))[:, None] * c["spring"]
    # --- the comb
    i, tooth = st["comb"]
    ring = np.exp(-st["rung"] / 0.8)[tooth] * ((tooth % 2 == 0) * 0.3 + 0.7)
    rgb[i] = ((0.16 + 0.84 * ring) * gain * s.hero_light)[:, None] * c["comb"]
    # --- the dancer: which posts she's on now
    here = np.zeros(4)
    if act == "drop" and not winding:
        step = n if nth != 3 else -n  # the last time she goes round the other way
        here[step % 4] = here[(step + (1 if nth == 2 else 2)) % 4] = 1.0  # opposite each other, or side by side
    elif loud:
        here[(n // 2) % 4 if st["wound"] < 0.4 else n % 4] = 1.0  # slower as the spring goes
    elif winding:
        here[0] = 1.0  # held still, facing the front
    else:
        here[int(into / 4) % 4] = 1.0
    st["shown"] += (here - st["shown"]) * (1 - np.exp(-beats / 0.14))
    flare = (0.25 + 0.75 * power * (0.5 + 0.5 * thump)) * (1.4 if act == "drop" else 1.0) * f.knob["tutu"]
    for k, (i, tall, j, out, high, face) in enumerate(st["spots"]):
        on = float(st["shown"][k])
        if on < 0.03:
            continue
        body = np.clip((0.55 - np.abs(tall + 0.05)) * 6, 0, 1) * (0.55 + 0.45 * ((tall * 3 + 0.5) % 1.0 < 0.75))
        rgb[i] = (body * face * (on * (0.5 + 0.5 * max(power, 0.3)) * gain))[:, None] * c["dancer"]
        head = blob(tall, 0.68, 0.12)
        rgb[i] += (c["skin"] - rgb[i]) * (np.clip(head * 2, 0, 1) * face * on * gain)[:, None]
        skirt = np.clip((1.1 * flare - out) * 5, 0, 1) * np.where(high, 0.5, 1.0)
        rgb[j] += (c["dancer"] - rgb[j]) * (skirt * face * on * gain)[:, None]
    t = st["free"]
    if t < 1.0:
        rgb += (c["skin"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("wind", c["spring"], 0.25 + 0.75 * st["wound"])
    f.light("pluck", c["comb"], 0.3 + 0.7 * thump)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
