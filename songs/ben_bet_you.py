"""Four dice, a green table, and somebody who keeps saying I bet you.

Each post is a die: a red block in the middle of the post with white pips on it, between one and six, counted up
from the bottom. The table is the floor, green baize that glows with the bass. Every kick the dice are shaken:
they jump up their posts and drop back. Each stab of the lead is a throw: one die, the next one round, tumbles
and lands showing a new number. The stake is the top bar at the front, a row of gold chips that gets one longer
with every throw until the bar is full, and then the house takes them.

In the breakdown the dice are gathered up and turned slowly over while the baize drifts. The build is the cup: the table goes dark and the dice fade until
only their pips are left, rattling up and down faster and faster, while gold chips pile up round the top of the
cube. They hang in the air for a beat. The drop is the win. The dice come down as sixes and the payout comes up
under them: on every kick two of them are thrown high on a stack of gold chips while the other two land, and
where a die lands a green ring runs out across the table. Chips race round the top. Every eight bars there's
another game: all four leap together, counting from one to six; and then the dice are out of the cup and rolling
round the table, with chips pouring down every post.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bet You (I Do) - Extended Mix", "artist": "CHANEY", "bpm": 128.0, "seconds": 311}
SWATCHES = {"die": "#ff2030", "pip": "#f8faff", "baize": "#10c060", "chip": "#ffc61a"}
KNOBS = {"shake": Knob(1.0, 0.0, 2.0), "table": Knob(1.0, 0.0, 1.6)}
PADS = {"throw": Pad("fire", "pip"), "hold": Pad("hold", "baize")}
ROLLS = (3, 5, 2, 6, 1, 4, 6, 2, 5, 3, 1, 4)
CORNERS = ((-1, 1), (1, 1), (1, -1), (-1, -1))
SWELL = 0
FIRST = 0.47  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (80, "build"), (99, "drop"), (160, "break"), (208, "build"), (227, "drop"), (288, "build"), (307, "drop"), (368, "break"), (448, "build"), (467, "drop"), (656, "outro"))  # in beats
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
    dice = []
    for sx, sz in CORNERS:
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0) & ~low & ~top)
        dice.append((i, y[i], 1.0 if sz > 0 else 0.6))
    floor = np.flatnonzero(low)
    away = np.stack([np.abs(x[floor] - sx) + np.abs(z[floor] - sz) for sx, sz in CORNERS]).astype(np.float32)
    ring = (((0.75 * np.pi - turn[floor]) % TAU) / TAU).astype(np.float32)  # round the table, from the front left corner
    roof = np.flatnonzero(top & ~post)
    return begin(Hero("stab", 350, 2400), dice=dice, floor=(floor, x[floor], z[floor], face[floor], away, ring),
                 roof=(roof, x[roof], z[roof] > 0.72, turn[roof] / TAU, face[roof]),
                 shows=[3, 5, 2, 6], thrown=[9.0] * 4, who=0, throws=0, said=9.0, won=9.0, rolled=0.0)


def render(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    hold = f.pad["hold"].held or act == "break"
    loud = act in ("groove", "drop") and not hold
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not hold else -1
    rise = st["rise"] if act == "build" else 0.0
    st["thrown"] = [t + beats for t in st["thrown"]]
    st["said"] += beats
    st["won"] += beats
    if act == "drop" and st["new"]:
        st["won"] = 0.0
    if (st["hero"].note and st["said"] > 0.9 and act in ("groove", "intro")) or f.pad["throw"].pressed:
        st["said"], st["who"], st["throws"] = 0.0, (st["who"] + 1) % 4, st["throws"] + 1
        st["thrown"][st["who"]] = 0.0
        st["shows"][st["who"]] = ROLLS[st["throws"] % len(ROLLS)]
    st["rolled"] += beats * (0.04 + 0.28 * thump)
    gain = alive * (0.15 if hush else 1.0)
    here = alive if hush else gain
    lag = max(into - 0.12, 0.0)  # the beat as it is heard
    ph, hops = lag % 1.0, int(lag)  # in the drop the dice go by the beat itself, from the first one
    hop = 4 * ph * (1 - ph)
    punch = 0.65 + 0.35 * max(thump, (1 - ph) ** 2)  # and everything beats with the kick

    # --- the dice
    for k, (i, tall, face) in enumerate(st["dice"]):
        if kind == 2:  # the dice are out on the table: chips pour down the posts
            pour = (tall * 3 + st["won"] * 1.5 + k * 0.25) % 1.0 < 0.6
            rgb[i] = (pour * face * (punch * gain))[:, None] * c["chip"]
            continue
        t = st["thrown"][k]
        pips, size, base = st["shows"][k], 1.1, -0.55
        if kind >= 0:  # thrown high on a stack of chips, two at a time or all together
            up = kind == 1 or (k + hops) % 2 == 0
            size, base = 0.8, -0.8 + (0.8 * hop if up else 0.0)
            pips = 1 + int(ph * 14 + k) % 6 if up and ph < 0.7 else 6 if kind == 0 else 1 + hops % 6
        elif act == "build":
            base += (0.35 + 0.35 * rise) * abs(np.sin(np.pi * (st["roll"] / 2 + k / 4))) if not hush else 0.6
            pips = 1 + (int(st["roll"]) * 5 + k * 2) % 6
        else:
            base += 0.22 * thump * f.knob["shake"] * loud * (1 if (k + n) % 2 else 0.4)
            if hold:  # gathered up, and turned slowly over
                base += 0.3 * np.sin(st["won"] * np.pi / 2 + k * np.pi / 2)
                pips = 1 + int(st["won"] / 2 + k * 1.5) % 6
            if t < 0.6:
                base += 0.5 * np.sin(np.pi * t / 0.6)
                pips = 1 + int(t * 20 + k) % 6 if t < 0.4 else pips
        on = tall - base
        block = (on > 0) & (on < size)
        slot = on / size * 6
        pip = block & (np.floor(slot) < pips) & (slot % 1.0 > 0.3) & (slot % 1.0 < 0.75)
        level = punch if kind >= 0 else 0.7 * (1 - 0.9 * rise)  # in the cup only the pips show
        out = ((block & ~pip) * face * (level * (0.95 if kind >= 0 else 0.75) * here))[:, None] * c["die"]
        out += (pip * face * (here * (1 - 0.3 * rise)))[:, None] * c["pip"]
        if kind >= 0:
            stack = (on <= 0) & ((tall * 9) % 1.0 < 0.6)
            rain = (on >= size) & ((tall * 4 + st["won"] * 2.0 + k * 0.3) % 1.0 < 0.5)  # and more chips falling
            out += ((stack * 0.9 + rain * 0.7) * face * (punch * gain))[:, None] * c["chip"]
        rgb[i] = out
    # --- the table
    i, across, depth, face, away, ring = st["floor"]
    felt = 1.0 * (((across + depth) * 3 + (st["won"] * 0.25 if hold or act == "build" else 0.0)) % 1.0 < (0.75 if kind >= 0 else 0.55))
    level = felt * ((0.3 + 0.4 * st["bass"]) * (1 - rise) if kind < 0 else 0.2 + 0.6 * punch)
    if kind in (0, 1):  # a ring runs out from where each die has just landed
        for k in range(4):
            if kind == 1 or (k + hops) % 2 == 1:
                np.maximum(level, np.clip(1 - np.abs(away[k] - 2.2 * ph) / 0.4, 0, 1) * (1 - 0.6 * ph), out=level)
    out = (level * face * (f.knob["table"] * gain))[:, None] * c["baize"]
    if kind == 2:  # the dice rolling round the table
        for k in range(4):
            b = ((st["rolled"] + k / 4 - ring) % 1.0) / 0.12
            block = b < 1
            pip = block & ((b * 6) % 1.0 > 0.45) & ((b * 6) % 1.0 < 0.75)
            out[block] = c["die"] * (0.75 * punch * gain)
            out[pip] = c["pip"] * gain
        out *= face[:, None] ** 0.5
    rgb[i] = out
    # --- the stake
    i, across, front, turn, face = st["roof"]
    count = st["throws"] % 9
    place = (across + 0.72) / 1.44 * 8
    chips = front * (np.floor(place) < count) * (place % 1.0 < 0.65)
    if act == "build":
        chips = ((turn * 32) % 1.0 < 0.65) * (turn < rise * 0.6) * 0.5
    elif kind >= 0:  # racing round, the other way in the second game
        chips = ((turn * 32 + st["won"] * (-1.5 if kind == 1 else 1.5)) % 1.0 < 0.75) * punch
    rgb[i] = (chips * face * here)[:, None] * c["chip"]
    t = st["won"]
    if t < 1.0:  # the win
        rgb += (c["chip"] - rgb) * np.float32((1 - t) ** 2 * 0.85 * alive)
    f.light("throw", c["pip"], 0.3 + 0.7 * thump)
    f.light("hold", c["baize"], 1.0 if hold else 0.3)
