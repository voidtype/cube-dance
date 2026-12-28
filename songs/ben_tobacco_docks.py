"""A crane on a dock at night, moving containers round the quay faster than anyone can count them.

The four posts are stacks of containers, in rust red and sea blue, and the water in the dock laps round the floor
with the bass. The crane takes the top container off one stack, hoists it up the post on a white cable, runs it
along the top of the cube under a yellow trolley, and lowers it onto the next stack, where it lands on the kick. It
takes a bar to move one. A floodlight on the floor follows the trolley. Each stab of the lead is a new container
arriving off a ship.

In the breakdown the crane stops and an amber beacon turns slowly round the top. In the build the beacon spins
faster and faster and every stack is hoisted off the ground, swinging. The drop is the ship's horn: two cranes
working opposite corners at twice the speed, so there's always a container in the air. Every eight bars after that
the quay changes over: the floor becomes a conveyor of containers going round, and then it's back to the water.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tobacco Docks (Radio Edit)", "artist": "Anatta", "bpm": 128.0, "seconds": 239}
SWATCHES = {"rust": "#ff4420", "sea": "#1890ff", "trolley": "#ffc820", "hook": "#f2f6ff"}
KNOBS = {"stack": Knob(1.0, 0.6, 1.3), "water": Knob(1.0, 0.0, 1.8)}
PADS = {"land": Pad("fire", "hook"), "horn": Pad("fire", "trolley")}
BOX = 0.125  # how tall one container is, where a post is 1 tall
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (144, "build"), (160, "drop"), (256, "break"), (368, "build"), (384, "drop"), (496, "outro"))  # in beats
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
    ring = ((0.75 * np.pi - turn) % TAU) / (np.pi / 2)  # 0 at the front left corner, 1 front right, and on round
    stacks = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & ~top & (x * sx > 0) & (z * sz > 0))
        stacks.append((i, ((y[i] + 1) / 1.8).astype(np.float32), 1.0 if sz > 0 else 0.6))
    floor, beam = np.flatnonzero(low & ~post), np.flatnonzero(top)
    return begin(Hero("stab", 350, 2200), stacks=stacks, floor=(floor, ring[floor], turn[floor], face[floor]),
                 beam=(beam, ring[beam], face[beam]), height=[3, 2, 4, 1], flying=[], move=-1, clock=0.0,
                 landed=[9.0] * 4, lap=0.0, last=9.0, horn=9.0, beacon=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 2 if act == "drop" else 0
    st["last"] += beats
    st["horn"] += beats
    st["landed"] = [t + beats for t in st["landed"]]
    st["lap"] += beats * (0.25 + 0.6 * st["bass"])
    st["beacon"] = (st["beacon"] + beats * (0.25 + 2.5 * st["rise"] ** 2)) % 4
    if act == "drop" and st["new"] or f.pad["horn"].pressed:
        st["horn"] = 0.0
    # --- the crane: a move takes a bar, or half a bar in the drop
    if loud:
        st["clock"] = (n + min(1.0, st["kick"])) / (2 if act == "drop" else 4)
    move, part = int(st["clock"]), st["clock"] % 1.0
    if move != st["move"] or not loud:
        for a in st["flying"]:  # the ones in the air land
            st["height"][(a + 1) % 4] += 1
            st["landed"][(a + 1) % 4] = 0.0
        st["flying"], st["move"] = [], move
        for crane in range(2 if act == "drop" else 1 if loud else 0):
            a = (move + 2 * crane) % 4
            if st["height"][a] > 0:
                st["height"][a] -= 1
                st["flying"].append(a)
    if (st["hero"].note and st["last"] > 1.9 and loud) or f.pad["land"].pressed:  # one more, off the ship
        st["last"] = 0.0
        k = min(range(4), key=lambda q: st["height"][q])
        st["height"][k] += 1
        st["landed"][k] = 0.0
        tall = max(range(4), key=lambda q: st["height"][q])
        if sum(st["height"]) > 16:
            st["height"][tall] -= 3  # and a lorry takes three away
    lift = 0.22 * st["rise"] * (1 + 0.15 * np.sin(np.pi * st["roll"]))  # all hoisted off the ground in the build
    gain = alive * (0.2 if hush else 1.0)
    box = BOX * f.knob["stack"]

    # --- the dock: water, or a conveyor of containers
    i, ring, turn, face = st["floor"]
    if kind == 1:
        slide = ring * 3 - st["clock"] * 1.5
        belt = (slide % 1.0 < 0.62) * (0.75 + 0.25 * thump)
        rgb[i] = (belt * face * gain)[:, None] * np.where((np.floor(slide) % 2 < 1)[:, None], c["rust"], c["sea"])
    else:
        wave = np.clip(np.sin(turn * 4 + st["lap"]) * np.sin(turn * 3 - st["lap"] * 0.6) * 2, 0, 1)
        rgb[i] = (wave * face * ((0.4 + 0.6 * st["bass"]) * f.knob["water"] * gain))[:, None] * c["sea"]
    # --- the gantry along the top, and the beacon when the crane's stopped
    j, across, front = st["beam"]
    rgb[j] = (front * (0.07 * gain))[:, None] * c["hook"]
    if not loud:
        away = np.abs((across - st["beacon"] + 2) % 4 - 2)
        rgb[j] += (c["trolley"] - rgb[j]) * (np.clip((0.35 - away) * 6, 0, 1) * front * (alive if hush else gain))[:, None]
    # --- the stacks
    for k, (i, tall, face) in enumerate(st["stacks"]):
        up = tall - lift
        cell = np.floor(up / box)
        full = (up >= 0) & (cell < st["height"][k]) & ((up / box) % 1.0 < 0.84)
        tone = np.where(((cell + k) % 2 < 1)[:, None], c["rust"], c["sea"])
        rgb[i] = (full * face * gain)[:, None] * tone
        t = st["landed"][k]
        if t < 0.8:  # the one that has just landed
            newest = (cell == st["height"][k] - 1) & (up >= 0)
            rgb[i] += (c["hook"] - rgb[i]) * (newest * (1 - t / 0.8) * face * gain)[:, None]
    # --- the containers in the air: up the post, along the top, down the next post
    for a in st["flying"]:
        b = (a + 1) % 4
        tone = c["sea"] if (st["move"] + a) % 2 else c["rust"]
        if part < 0.3 or part >= 0.7:
            k = a if part < 0.3 else b
            rest = st["height"][k] * box
            at = rest + (0.9 - rest) * (part / 0.3 if part < 0.3 else (1 - part) / 0.3)
            i, tall, face = st["stacks"][k]
            crate = (tall >= at) & (tall < at + box * 0.9)
            cable = (tall >= at + box) * ((tall * 14) % 1.0 < 0.5) * 0.45
            rgb[i] = np.maximum(rgb[i], (cable * face * gain)[:, None] * c["hook"])
            rgb[i] += (tone - rgb[i]) * (crate * face * gain)[:, None]
            where_ = float(k)
        else:
            where_ = a + (part - 0.3) / 0.4
            away = np.abs((across - where_ + 2) % 4 - 2)
            rgb[j] += (c["trolley"] - rgb[j]) * (np.clip((0.3 - away) * 12, 0, 1) * front * gain)[:, None]
            rgb[j] += (tone - rgb[j]) * (np.clip((0.15 - away) * 20, 0, 1) * front * gain)[:, None]
        i, ring, turn, face = st["floor"]  # the floodlight under the trolley
        pool = np.clip((0.35 - np.abs((ring - where_ + 2) % 4 - 2)) * 4, 0, 1) * (0.45 + 0.4 * thump)
        rgb[i] += (c["hook"] - rgb[i]) * (pool * face * gain)[:, None]
    t = st["horn"]
    if t < 1.0:
        rgb += (c["trolley"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("land", c["hook"], 0.3 + 0.7 * thump)
    f.light("horn", c["trolley"], 0.3 + 0.7 * max(0.0, 1 - st["horn"]))


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
