"""A tower of wooden blocks, and somebody who always wants to take just one more.

The four posts are the tower: nine wooden blocks stacked up each one, with a thin gap between them, amber and
cream by turns. Every kick the tower sways, and the further up a block is the more it moves. Each stab of the lead
is a block being pulled out: it flashes white, slides away, and leaves a hole. The block goes on top: the top bar
at the front gets one piece longer. The more holes there are, the wider the tower sways, and when it can't take any
more the holes fill in and the game starts again. The table is the floor, a steady teal.

In the breakdown nobody dares touch it. In the build they can't stop: blocks come out on every tick, faster and
faster, the tower swings right over, and the edges of the table turn red. It hangs for a beat. The drop is the
crash: blocks falling down every post on every kick and bouncing round the floor. Every eight bars it's built
again and knocked down another way: from the bottom up, and then two posts at a time.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Just A Little Bit More", "artist": "Mau P", "bpm": 128.0, "seconds": 214}
SWATCHES = {"wood": "#ff9a1e", "pale": "#ffe2a8", "table": "#12b0a8", "risk": "#ff2030"}
KNOBS = {"sway": Knob(1.0, 0.0, 2.5), "table": Knob(1.0, 0.0, 1.6)}
PADS = {"pull": Pad("fire", "pale"), "steady": Pad("hold", "table")}
LAYERS = 9
PICKS = (13, 30, 6, 22, 17, 33, 2, 26, 10, 19, 35, 8, 28, 15, 4, 24, 31, 11, 21, 1)
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (64, "break"), (80, "build"), (96, "drop"), (192, "break"), (208, "build"), (224, "drop"), (320, "break"), (368, "build"), (388, "drop"), (448, "outro"))  # in beats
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
    floor = np.flatnonzero(low)
    bar = np.flatnonzero(top & (z > 0.72))
    rest = np.flatnonzero(top & (z <= 0.72))
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, np.where(x[posts] > 0, 1.0, -1.0), face[posts]),
                 floor=(floor, turn[floor] / TAU, face[floor]), bar=(bar, x[bar]), rest=(rest, turn[rest] / TAU, face[rest]),
                 gone=np.zeros(36, bool), when=np.full(36, 9.0), pulls=0, pulled=9.0, lean=0.0, crash=9.0, fall=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    steady = f.pad["steady"].held or act == "break"
    loud = act in ("groove", "drop") and not steady
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else -1
    st["pulled"] += beats
    st["crash"] += beats
    st["when"] += beats
    if act == "drop" and st["new"]:
        st["crash"] = 0.0
    if st["new"] and act != "build":
        st["gone"][:] = False
        st["pulls"] = 0
    pull = (st["hero"].note and st["pulled"] > 0.9 and act == "groove") or f.pad["pull"].pressed or (act == "build" and st["tick"] and not hush)
    if pull:
        if st["gone"].sum() >= (14 if act == "groove" else 26):
            st["gone"][:] = False
        k = PICKS[st["pulls"] % len(PICKS)]
        st["gone"][k], st["when"][k], st["pulls"], st["pulled"] = True, 0.0, st["pulls"] + 1, 0.0
    holes = int(st["gone"].sum())
    wide = (0.03 + 0.012 * holes) * f.knob["sway"]
    want = wide * ((1 if n % 2 else -1) * thump if loud else np.sin(np.pi * st["roll"] / 2) * (1 + 2 * st["rise"]) if act == "build" and not hush else 0.0)
    st["lean"] += (want - st["lean"]) * (1 - np.exp(-beats / 0.2))
    st["fall"] += beats * (1.5 if kind != 1 else -1.5)
    gain = alive * (0.15 if hush else 1.0)

    # --- the tower
    i, tall, which, side, face = st["posts"]
    if kind >= 0:  # coming down
        on = (which % 2 == n % 2) if kind == 2 else True
        slot = ((tall + 0.9) / 1.8 * LAYERS + st["fall"] + which * 0.5)
        block = (slot % 1.0 < 0.75) & (np.floor(slot) % 2 == 0) & on
        tone = np.where((np.floor(slot) % 2 == 0)[:, None], c["wood"], c["pale"])
        rgb[i] = (block * (0.6 + 0.4 * thump) * face * gain)[:, None] * tone
    else:
        shift = st["lean"] * side * (tall + 1.0) * 2.2  # it sways more the higher you go
        slot = (tall + 0.9 + shift) / 1.8 * LAYERS
        layer = np.clip(np.floor(slot), 0, LAYERS - 1).astype(int)
        block = (slot % 1.0 < 0.8) & (slot >= 0) & (slot < LAYERS)
        key = layer * 4 + which
        there = ~st["gone"][key]
        flash = np.clip(1 - st["when"][key] / 0.5, 0, 1) * st["gone"][key]
        tone = np.where(((layer + which) % 2 == 0)[:, None], c["wood"], c["pale"])
        out = (block * there * face * ((0.7 + 0.2 * thump) * (alive if hush else gain)))[:, None] * tone
        out += (c["pale"] - out) * (block * flash * face * gain)[:, None]
        rgb[i] = out
    # --- the table
    i, turn, face = st["floor"]
    if kind >= 0:  # blocks bouncing round it
        hop = ((turn * 12 - st["fall"] * 0.5) % 1.0 < 0.4) * (0.4 + 0.6 * thump)
        rgb[i] = (hop * face * gain)[:, None] * np.where(((turn * 12 - st["fall"] * 0.5) % 2.0 < 1.0)[:, None], c["wood"], c["pale"])
    else:
        danger = st["rise"] if act == "build" else min(1.0, holes / 16) * 0.6
        tone = c["table"] + (c["risk"] - c["table"]) * np.float32(danger)
        rgb[i] = (((turn * 8) % 1.0 < 0.8) * face * ((0.35 + 0.35 * st["bass"]) * f.knob["table"] * gain))[:, None] * tone
    # --- the blocks that came out, along the top
    i, across = st["bar"]
    place = (across + 0.8) / 1.6
    taken = (place < min(1.0, holes / 14)) & ((place * 14) % 1.0 < 0.75) if kind < 0 else ((place * 7 + st["fall"] * 0.25) % 1.0 < 0.5)
    rgb[i] = (taken * ((0.7 + 0.3 * thump) * (alive if hush else gain)))[:, None] * c["pale"]
    i, turn, face = st["rest"]
    rgb[i] = (((turn * 8 + n * 0.5) % 1.0 < 0.3) * face * ((0.5 * thump * (kind >= 0) + 0.4 * st["rise"]) * gain))[:, None] * c["risk"]
    t = st["crash"]
    if t < 1.0:
        rgb += (c["pale"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("pull", c["pale"], 0.3 + 0.7 * thump)
    f.light("steady", c["table"], 1.0 if steady else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
