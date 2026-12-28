"""An arcade dance machine, and the song is one credit on it.

The posts of the cube are the lanes of the screen. White arrows climb them in time, one landing at the top on every
beat, and when it lands the pad under that post lights up on the floor: pink on the left, blue on the right. The
bass makes the lanes glow. Every stab of the brass is a PERFECT, a gold streak along the top bar at the front, and it
adds to the combo meter that creeps round the top of the cube.

In the verses only the front two lanes are playing. In the build all four come in, the arrows crowd together and
the meter fills. It freezes for one beat, and then the chorus is the bonus round: the whole cube turns into the
pad, in big tiles, and does the four moves of the song, four bars each. Swing it is left then right. Shake it is the
two diagonals. Move it goes round one corner at a time. Make it stacks all four up from the floor. In the break the
game is paused. In the last chorus the moves change twice as often, and every PERFECT lights the meter gold.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Who Do You Think You Are", "artist": "Spice Girls", "bpm": 117.98, "seconds": 240}
SWATCHES = {"pink": "#ff1c8c", "blue": "#1090ff", "gold": "#ffb010", "arrow": "#fff2e0"}
KNOBS = {"scroll": Knob(1.0, 0.6, 2.0), "glow": Knob(1.0, 0.0, 2.0)}
PADS = {"perfect": Pad("fire", "gold"), "bonus": Pad("hold", "pink")}
FIRST = 0.43  # seconds to the first beat
PLAN = ((0, "peep"), (16, "verse"), (80, "build"), (112, "chorus"), (176, "verse"), (192, "build"), (224, "chorus"),
        (288, "break"), (304, "build"), (336, "last"), (456, "peep"))  # in beats
TAU = 2 * np.pi
TWO = ((0, 1, 0, 1, 0, 0, 1, 1), (0, 0, 1, 1, 0, 1, 0, 1), (0, 1, 1, 0, 0, 1, 1, 0))  # steps for the front two lanes
FOUR = ((0, 1, 2, 3, 0, 2, 1, 3), (0, 3, 1, 2, 3, 2, 1, 0))  # and for all four
MOVES = (((0, 3), (1, 2)), ((0, 2), (1, 3)), ((0,), (1,), (2,), (3,)), ((0, 1, 2, 3),))  # swing, shake, move, make


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / 1.3
    x, y, z = p.T
    corner = np.where(z > 0, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3))  # front left, front right, and round
    lanes = []
    for k in range(4):
        post = np.flatnonzero((corner == k) & (np.abs(x) > 0.72) & (np.abs(z) > 0.72))
        lanes.append((post, y[post], np.flatnonzero((corner == k) & (y < -0.8)), (y[post] > 0.84).astype(np.float32)))
    kind = np.argmin(np.abs(p), axis=1)
    run = p[np.arange(len(p)), kind]  # how far along its own bar each light is
    face = np.where(z > 0, 1.0, 0.65).astype(np.float32)
    top, bar = np.flatnonzero(y > 0.8), np.flatnonzero((y > 0.8) & (z > 0.72))
    return {"hero": Hero("stab", 350, 2200), "score": Score(fade=False), "lanes": lanes, "corner": corner, "y": y,
            "face": face, "tile": (((run * 2.5 + 0.5) % 1.0 < 0.5) * face).astype(np.float32),
            "top": (top, (((0.75 * np.pi - np.arctan2(z[top], x[top])) % TAU) / TAU).astype(np.float32)),
            "bar": (bar, np.abs(x[bar])),
            "act": 0, "into": 0.0, "wait": 0.0, "new": False, "n": 0, "kick": 9.0, "bass": 0.0, "voice": 0.0,
            "pad": np.zeros(4, np.float32), "lit": np.zeros(4, np.float32), "stack": 0, "combo": 0.0,
            "perfect": 9.0, "bonus": 9.0, "hit": 0}


def where(f, st, s, beats):
    """The part of the song, from the deck. It only turns over on a beat that's heard."""
    song, st["into"], st["new"], at = f.track, st["into"] + beats, False, None
    togo = 99.0
    if song is not None and song.elapsed is not None and abs((song.duration or 0) - SONG["seconds"]) < 6:
        at = max(0.0, (song.elapsed - FIRST) * SONG["bpm"] / 60)
        now = max(i for i, (b, _) in enumerate(PLAN) if b <= at + 0.2)
        togo = PLAN[now + 1][0] - at if now + 1 < len(PLAN) else 99.0
    else:  # nobody to ask: eight bars of each, and paused when the beat goes
        now = 7 if s.calm > 6 else (1, 2, 3, 3)[int(s.ear.beats // 32) % 4]
    if now != st["act"]:
        st["wait"] += beats
        if s.ear.beat or s.ear.kick or st["wait"] > 1:
            st["act"], st["into"], st["wait"], st["new"] = now, 0.0, 0.0, True
    if at is not None and now == st["act"]:
        st["into"] = max(0.0, at - PLAN[now][0])  # so a loop or a jump lands in the right place
    return PLAN[st["act"]][1], st["into"], togo


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    act, into, togo = where(f, st, s, beats)
    alive = float(0.12 + 0.88 * min(1.0, 3 * f.energy))
    for key in ("kick", "perfect", "bonus"):
        st[key] += beats
    st["bass"] += float(ear.rumble * s.drive - st["bass"]) * (1 - np.exp(-beats / 0.12))
    st["voice"] += float(h.level - st["voice"]) * (1 - np.exp(-beats / 0.3))
    bonus = act in ("chorus", "last") or f.pad["bonus"].held
    four = bonus or act == "build"
    span = 8 if act == "last" else 16  # beats to each move
    move = int(into // span) % 4
    steps = FOUR if four else TWO
    if st["new"]:
        st["combo"] = 0.0
        if bonus:
            st["bonus"], st["stack"] = 0.0, 0
    st["pad"] *= np.float32(np.exp(-beats / 0.5))
    st["lit"] *= np.float32(np.exp(-beats / 0.7))
    if ear.beat and (s.drive > 0.3 or bonus):
        st["kick"], st["n"] = 0.0, st["n"] + 1
        n = st["n"]
        st["hit"] = steps[(n // 8) % len(steps)][n % 8]  # the arrow that has just landed
        st["pad"][st["hit"]] = 1.0
        if bonus:
            groups = MOVES[move]
            st["lit"][list(groups[n % len(groups)])] = 1.0
            st["stack"] = st["stack"] % 4 + 1
    n = st["n"]
    thump = float(np.exp(-st["kick"] / 0.35)) if s.drive > 0.3 or bonus else 0.0
    if (h.note and st["perfect"] > 1.4 and act not in ("break", "peep") and st["bonus"] > 2) or f.pad["perfect"].pressed:
        st["perfect"], st["combo"] = 0.0, st["combo"] + 1
        if f.pad["perfect"].pressed:
            st["pad"][:] = 1.0
    dark = act == "build" and togo < 1.1  # it freezes for a beat
    gain = alive * (0.15 if dark else 1.0)
    lane = (c["pink"], c["blue"] * 1.15, c["pink"], c["blue"] * 1.15)
    y, face = st["y"], st["face"]

    if bonus:
        # --- the bonus round: the whole cube is the pad, a quarter to each corner
        shade = np.stack(lane).astype(np.float32) * (st["lit"] * np.float32(gain))[:, None]
        rgb[:] = shade[st["corner"]] * st["tile"][:, None]
        if move == 3:  # make it: they stack up from the floor, a quarter of the way a beat
            rgb *= np.clip((np.float32(-1.0 + 0.5 * st["stack"]) - y) * 8, 0, 1)[:, None]
    else:
        # --- the game: glowing lanes, and the pad under each lights when its arrow lands
        for k in range(4 if four else 2):
            post, tall, pad, head = st["lanes"][k]
            glow = (0.1 + 0.3 * st["bass"]) * f.knob["glow"] * (0.5 if act in ("break", "peep") else 1.0)
            if k < 2:  # only the front two lanes glow: the back two are arrows and pads
                rgb[post] = (face[post] * np.float32(glow * gain))[:, None] * lane[k]
            rgb[pad] = (st["tile"][pad] * (st["pad"][k] * np.float32(gain)))[:, None] * lane[k]
        # --- the combo meter goes round the top from the front left, and the build fills it
        full = 0.25 * min(1.0, st["combo"] / 12)  # in the verse it only gets along the front
        if act == "build":
            full = max(full, min(1.0, into / 30))
        elif act == "break":
            full = 1.0
        i, round_ = st["top"]
        level = (0.25 + 0.6 * min(1.0, st["voice"] * 1.4)) if act == "break" else 0.55 + 0.25 * thump
        rgb[i] = ((round_ < full) * st["tile"][i] * np.float32(level * gain))[:, None] * c["gold"]

    # --- the arrows: one lands at the top of its lane on every beat
    now = n + min(1.0, st["kick"])
    apart = 0.5 * f.knob["scroll"] * (0.6 if act == "build" and into >= 16 else 1.0)
    for j in range(1, int(2.0 / apart) + 2):
        k = steps[((n + j) // 8) % len(steps)][(n + j) % 8]
        post, tall, pad, head = st["lanes"][k]
        mark = np.clip((0.1 - np.abs(tall - np.float32(1.0 - (n + j - now) * apart))) * 18, 0, 1)
        rgb[post] += (c["arrow"].astype(np.float32) - rgb[post]) * (mark * face[post] * np.float32(gain))[:, None]
    if st["kick"] < 0.25 and (s.drive > 0.3 or bonus):  # it lands
        post, tall, pad, head = st["lanes"][st["hit"]]
        rgb[post] += (c["arrow"].astype(np.float32) - rgb[post]) * (head * face[post] * np.float32(gain))[:, None]

    # --- PERFECT: a gold streak along the top bar at the front, from the middle out
    t = st["perfect"]
    if t < 0.8:
        i, out = st["bar"]
        streak = np.clip(1 - np.abs(out - 1.5 * t) * 3, 0, 1) * np.float32((1 - t / 0.8) * gain)
        rgb[i] += (c["gold"].astype(np.float32) - rgb[i]) * streak[:, None]
        if act == "last":  # and the whole meter
            i, round_ = st["top"]
            rgb[i] += (c["gold"].astype(np.float32) - rgb[i]) * (st["tile"][i] * np.float32((1 - t / 0.8) * 0.7 * gain))[:, None]
    t = st["bonus"]
    if t < 1.0:  # the bonus round opens
        rgb += (c["gold"].astype(np.float32) - rgb) * np.float32((1 - t) ** 2 * 0.6 * alive)
    f.light("perfect", c["gold"], 0.3 + 0.7 * thump)
    f.light("bonus", c["pink"], 1.0 if bonus else 0.3)
