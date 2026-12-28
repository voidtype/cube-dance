"""A loom weaving a cloth, and the pattern in the cloth is the song.

The four posts are the warp: fine threads of indigo that stand the whole height of the cube. The shuttle is the
bright cream light that flies along the floor rails, one side of the cube to a beat, and every kick it reaches a
corner and the beater thumps: the thread it carried is packed onto the cloth, which grows up the posts from the
floor, one row a beat, in bands of orange and magenta. The bass makes the warp threads shake. Each stab of the
drums is a knot, a cream stitch that stays in the cloth at that height.

Once the cloth is as tall as the loom it never stops moving: each new row pushes the whole pattern down a row onto
the roller at the floor, so the bands keep travelling down the posts. In the breakdown the loom stops and you look
at what's been made. In the build the shuttle races round the floor faster and faster, the warp pulls tight and
bright, and the beater hammers at the edge of the cloth. The drop is a second shuttle going the other way and the
cloth reaching the top of the loom and out along the top of the cube, two rows a beat. The second time the bands
are edged with cream.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fara (extended mix)", "artist": "O'Flynn", "bpm": 128.0, "seconds": 302}
SWATCHES = {"warp": "#3838e0", "orange": "#ff7010", "magenta": "#ff2890", "shuttle": "#fff0d0"}
KNOBS = {"shuttle": Knob(1.0, 0.5, 2.0), "weave": Knob(1.0, 0.5, 2.0)}
PADS = {"knot": Pad("fire", "shuttle"), "unpick": Pad("hold", "warp")}
ROWS = 24
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.10  # seconds to the first beat
PLAN = ((0, "intro"), (128, "groove"), (320, "break"), (352, "build"), (368, "drop"), (384, "break"), (432, "build"), (448, "drop"), (576, "outro"))  # in beats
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
    warp = np.flatnonzero(post | top)
    corner = np.minimum(np.abs(x[warp]) - 1, 0) + np.minimum(np.abs(z[warp]) - 1, 0)  # 0 at a post, down to -1 mid-rail
    height = np.where(post[warp], (y[warp] + 1) / 2 * 0.72, 0.72 - corner * 0.28)  # up the post, then along the top
    floor = np.flatnonzero(low & ~post)
    return begin(Hero("stab", 350, 2200), warp=(warp, height.astype(np.float32), face[warp], post[warp]),
                 floor=(floor, ((turn[floor] + 0.75 * np.pi) % TAU) / (TAU / 4), face[floor]),
                 grain=np.random.default_rng(5).random(len(warp)).astype(np.float32),
                 cloth=np.zeros(ROWS, int), rows=0.0, knot=9.0, off=9.0, run=0.0, woven=0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    unpick = f.pad["unpick"].held
    loud = act in ("groove", "drop") and not unpick
    hush = act == "build" and togo < 1.1
    st["knot"] += beats
    st["off"] += beats
    if act == "drop" and st["new"]:
        st["off"], st["rows"] = 0.0, 0.0
        st["cloth"][:] = 0
    # --- the cloth grows a row on each kick (two in the drop), and comes off when it's full
    was = int(st["rows"])
    if loud:
        st["rows"] += beats * (2.0 if act == "drop" else 1.0) * f.knob["weave"] * (1.0 if s.drive > 0.3 else 0.0)
    elif unpick:
        st["rows"] = max(0.0, st["rows"] - beats * 4)
    top_row = ROWS if act == "drop" else 14  # it only reaches the top of the cube in the drop
    while st["rows"] >= top_row:  # full: the whole cloth winds down a row onto the roller
        st["rows"] -= 1.0
        st["cloth"][:-1] = st["cloth"][1:]
        st["cloth"][top_row - 1:] = 0
        st["woven"] += 1
    for r in range(min(int(st["rows"]) + 1, ROWS)):
        if st["cloth"][r] == 0:
            band = (r + st["woven"]) % 6
            st["cloth"][r] = 3 if act == "drop" and nth >= 2 and band % 3 == 0 else 1 + band // 3  # orange and magenta
    if (st["hero"].note and st["knot"] > 3.7 and loud) or f.pad["knot"].pressed:
        st["knot"] = 0.0
        st["cloth"][min(int(st["rows"]), ROWS - 1)] = 3
    gain = alive * (0.2 if hush else 1.0)

    # --- the warp, and the cloth on it
    i, height, face, on_post = st["warp"]
    row = np.minimum((height * ROWS).astype(int), ROWS - 1)
    made = st["cloth"][row] * (height * ROWS < st["rows"] + 0.001)
    shake = (st["grain"] < 0.45 + 0.3 * st["bass"] + 0.4 * st["rise"]) * on_post
    rgb[i] = (shake * face * ((0.14 + 0.3 * st["bass"] + 0.6 * st["rise"]) * gain))[:, None] * c["warp"]
    weft = (height * ROWS) % 1.0 < 0.62
    for kind, tone in ((1, c["orange"]), (2, c["magenta"]), (3, c["shuttle"])):
        j = np.flatnonzero((made == kind) & weft)
        rgb[i[j]] = (face[j] * (0.85 * gain))[:, None] * tone
    beaten = blob(height * ROWS, st["rows"], 1.2) * (thump if act != "build" else 1 - st["roll"] % 1.0)  # the newest row, thumped home
    rgb[i] += (c["shuttle"] - rgb[i]) * (np.clip(beaten, 0, 1) * face * 0.8 * gain)[:, None]
    # --- the shuttle along the floor, one side to a beat
    i, round_, face = st["floor"]
    if loud:
        st["run"] = n + min(1.0, st["kick"])
    elif act == "build" and not hush:
        st["run"] += beats * (0.5 + 3.5 * st["rise"] ** 2)  # racing
    elif not hush and act != "break":
        st["run"] += beats * 0.25
    size = 0.22 * f.knob["shuttle"]
    for way in ((1, -1) if act == "drop" else (1,)):
        at = (way * st["run"]) % 4
        behind = ((at - round_) * way) % 4
        thread = np.clip(1 - behind / 1.2, 0, 1) * 0.3
        rgb[i] = np.maximum(rgb[i], (np.maximum(np.clip(1 - behind / size, 0, 1), thread) * face * gain)[:, None] * c["shuttle"])
    t = st["off"]
    if t < 1.0:
        rgb += (c["shuttle"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("knot", c["shuttle"], 0.3 + 0.7 * thump)
    f.light("unpick", c["warp"], 1.0 if unpick else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
