"""A signal box at a junction, and a train that goes whichever way the points send it.

The edges of the cube are the track. The train is a white headlamp pulling a long line of amber carriages, and it
runs round the floor of the cube, a quarter of the way on every kick. Every corner is a junction with a signal on
it: red, except the one the train is coming to, which shows green. Each stab of the lead is the signalman throwing
a lever. At the next corner the points change and the train takes a new direction: up the post, and on round the
top of the cube; the next time, back down again.

In the breakdown the train waits at a red signal with its lamp dimmed. In the build a second train is let onto the
same line, coming the other way: the two run at each other faster and faster while every signal flashes red. The
drop is the levers all thrown at the last moment: four trains at once, round the floor, round the top and round the
front and the back of the cube, crossing at every corner on green. Every eight bars the timetable changes: they all
reverse, and then they run at double speed.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Direction (Extended) (Extended)", "artist": "Gilos", "bpm": 125.0, "seconds": 346}
SWATCHES = {"lamp": "#f8fbff", "train": "#ffa020", "stop": "#ff1828", "go": "#28e860"}
KNOBS = {"length": Knob(1.0, 0.4, 2.0), "speed": Knob(1.0, 0.5, 1.6)}
PADS = {"lever": Pad("fire", "go"), "red": Pad("hold", "stop")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 1
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (128, "break"), (176, "build"), (192, "drop"), (320, "break"), (336, "build"), (352, "drop"), (416, "break"), (432, "build"), (448, "drop"), (704, "outro"))  # in beats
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
    round_ = (((0.25 * np.pi - turn) % TAU) / TAU).astype(np.float32)  # 0 at the front right, on round by the back
    which = np.where(z > 0, np.where(x > 0, 0, 3), np.where(x > 0, 1, 2))
    corner = (np.abs(x) > 0.86) & (np.abs(y) > 0.86) & (np.abs(z) > 0.86)
    rims = []
    for sz in (1, -1):
        m = z * sz > 0.72
        a, b = x * sz, y
        rims.append((m, (np.where(b < -0.8, a + 1, np.where(b > 0.8, 5 - a, np.where(a > 0, 3 + b, 7 - b))) / 8).astype(np.float32)))
    return begin(Hero("stab", 350, 2400), round=round_, tall=y.astype(np.float32), low=low & ~corner, top=top & ~corner, post=post & ~low & ~top,
                 which=which, corner=np.flatnonzero(corner), cq=which[corner], cy=y[corner] > 0, face=face, rims=rims,
                 age=np.full(len(x), 99.0, np.float32), lead=np.zeros(len(x), bool),
                 on="low", at=0.05, climb=0.0, lever=False, pulled=9.0, laps=[0.0] * 4, off=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    red = f.pad["red"].held or act == "break"
    loud = act in ("groove", "drop") and not red
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not red else -1
    st["pulled"] += beats
    st["off"] += beats
    if act == "drop" and st["new"]:
        st["off"] = 0.0
    if (st["hero"].note and st["pulled"] > 3.5 and act == "groove") or f.pad["lever"].pressed:
        st["pulled"], st["lever"] = 0.0, True
    age, lead = st["age"], st["lead"]
    age += np.float32(beats)
    lead[:] = False
    speed = f.knob["speed"]
    step = beats * (0.05 + 0.4 * thump) * speed if loud else 0.0
    if act == "build":
        step = beats * (0.1 + 0.5 * st["rise"] ** 2) * speed * (0.0 if hush else 1.0)

    def mark(mask, where_, was, now):
        """The head has gone from was to now along a loop: light what it passed."""
        gone = (where_ - was) % 1.0
        hit = mask & (gone <= (now - was) % 1.0 + 0.004)
        age[hit] = 0.0
        lead[mask & (np.abs((where_ - now + 0.5) % 1.0 - 0.5) < 0.012)] = True

    if kind >= 0:  # four trains on four loops
        pace = beats * (0.12 + 0.2 * thump) * speed * (2.0 if kind == 2 else 1.0) * (-1 if kind == 1 else 1)
        loops = ((st["low"], st["round"]), (st["top"] | False, st["round"]), st["rims"][0], st["rims"][1])
        for k, (mask, where_) in enumerate(loops):
            was = st["laps"][k]
            st["laps"][k] = now = (was + pace * (1 if k % 2 == 0 else -1)) % 1.0
            lo, hi = (was, now) if (now - was) % 1.0 < 0.5 else (now, was)
            mark(mask if k < 2 else mask, where_, lo, hi)
            lead[mask & (np.abs((where_ - now + 0.5) % 1.0 - 0.5) < 0.012)] = True
    elif st["on"] in ("low", "top"):
        was, now = st["at"], st["at"] + step
        if st["lever"] and int(was * 4 + 0.5) != int(now * 4 + 0.5):  # at a corner, with the points changed
            st["lever"], st["climb"], st["was"] = False, 0.0, st["on"]
            st["on"], st["at"] = "post", (int(now * 4 + 0.5) % 4) / 4
        else:
            st["at"] = now % 1.0
            mark(st[st["on"]], st["round"], was % 1.0, now % 1.0)
            if act == "build":  # the other train, coming the other way
                other = (0.5 - st["at"] * 1.0 + 0.25) % 1.0
                mark(st["top" if st["on"] == "low" else "low"], st["round"], other, (other + step) % 1.0)
    else:
        was = st["climb"]
        st["climb"] = now = was + step * 2.0
        up = st["was"] == "low"
        post_ = st["post"] & (st["which"] == int(st["at"] * 4 + 0.5) % 4)
        height = (st["tall"] + 1) / 2 if up else (1 - st["tall"]) / 2
        hit = post_ & (height >= was - 0.01) & (height <= now + 0.01)
        age[hit] = 0.0
        lead[post_ & (np.abs(height - now) < 0.03)] = True
        if now >= 1.0:
            st["on"] = "top" if up else "low"
    # --- the trains: lit for a while after the head has passed
    long = (2.6 if kind < 0 else 1.1) * f.knob["length"] * (0.6 if red else 1.0)
    gain = alive * (0.15 if hush else 1.0)
    car = np.clip(1.15 - age / long, 0, 1) * ((age * 3.0) % 1.0 < 0.8)
    rgb[:] = (car * st["face"] * ((0.7 + 0.3 * thump) * gain))[:, None] * c["train"]
    rails = (st["low"] | st["top"]) & ((st["round"] * 48) % 1.0 < 0.25)  # the sleepers
    rgb[rails] = np.maximum(rgb[rails], c["train"] * np.float32(0.25 * gain))
    rgb[lead] = c["lamp"] * (alive * (0.5 if red else 1.0))
    # --- the signals
    i = st["corner"]
    ahead = int(st["at"] * 4 + 0.5 + (0.5 if st["on"] != "post" else 0)) % 4
    green = (st["cq"] == ahead) & (st["cy"] == (st["on"] == "top")) if kind < 0 and act != "build" and not red else np.ones(len(i), bool) * (kind >= 0)
    blink = 1.0 if act != "build" else 0.3 + 0.7 * (int(st["roll"] * 2) % 2)
    rgb[i] = np.where(green[:, None], c["go"], c["stop"] * blink) * (st["face"][i] * (0.5 + 0.5 * thump) * (alive if hush else gain))[:, None]
    t = st["off"]
    if t < 1.0:
        rgb += (c["go"] - rgb) * np.float32((1 - t) ** 2 * 0.35 * alive)
    f.light("lever", c["go"], 0.3 + 0.7 * thump)
    f.light("red", c["stop"], 1.0 if red else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
