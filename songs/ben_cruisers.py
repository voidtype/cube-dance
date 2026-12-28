"""Four scooters on the seafront, each with far too many lamps, out for a cruise.

Each post is a scooter seen from the front: a stack of round white headlamps and spotlights, five high, with a red
tail light glowing at the bottom. Every kick the lamps come on one more up the stack, and at the top they start
again, so the four stacks are always climbing, each a step behind the one before. The indicators are the amber
dashes along the floor, winking left and then right with the beat. Each stab of the lead is somebody's horn: that
scooter's whole stack flares at once and its mirrors glint along the top.

In the breakdown they wait at the lights, lamps low, engines ticking over. In the build they rev: the stacks
flicker higher and faster, the tail lights brighten, and the amber runs right round the floor. The drop is the
lights changing and all of them pulling away: headlamps streaming round the top of the cube and red tail lights
round the floor, in procession. Every eight bars the ride changes: back the other way, and then weaving, the
lamps swinging from the top down the posts and back.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cruisers", "artist": "Adaru", "bpm": 125.0, "seconds": 295}
SWATCHES = {"lamp": "#fbfbf0", "tail": "#ff1a28", "wink": "#ffa81a", "chrome": "#38d0d8"}
KNOBS = {"lamps": Knob(1.0, 0.5, 1.4), "cruise": Knob(1.0, 0.4, 2.0)}
PADS = {"horn": Pad("fire", "lamp"), "wait": Pad("hold", "tail")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "groove"), (64, "break"), (80, "build"), (96, "drop"), (176, "break"), (208, "build"), (224, "drop"), (288, "break"), (368, "build"), (384, "drop"), (608, "outro"))  # in beats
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
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    return begin(Hero("stab", 350, 2400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, x[floor], ((0.25 * np.pi - turn[floor]) % TAU) / TAU, face[floor]),
                 roof=(roof, ((0.25 * np.pi - turn[roof]) % TAU) / TAU, face[roof]), horn=9.0, who=0, ride=0.0, go=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    wait = f.pad["wait"].held or act == "break"
    loud = act in ("groove", "drop") and not wait
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not wait else -1
    st["horn"] += beats
    st["go"] += beats
    if act == "drop" and st["new"]:
        st["go"] = 0.0
    if (st["hero"].note and st["horn"] > 1.9 and act != "drop") or f.pad["horn"].pressed:
        st["horn"], st["who"] = 0.0, (st["who"] + 1) % 2
    if kind >= 0:
        st["ride"] += beats * (0.1 + 0.15 * thump) * f.knob["cruise"] * (-1 if kind == 1 else 1)
    horn = max(0.0, 1 - st["horn"] / 1.2)
    gain = alive * (0.15 if hush else 1.0)

    # --- the scooters: stacks of lamps on the posts
    i, tall, which, face = st["posts"]
    slot = (tall + 0.8) / 1.7 * 5 * f.knob["lamps"]
    lamp = (slot >= 0) & (slot < 5) & (slot % 1.0 > 0.2) & (slot % 1.0 < 0.8)
    rung = np.floor(slot)
    if kind >= 0:
        sweep = 0.5 + 0.5 * np.sin(TAU * (st["ride"] * 2 + which * 0.25)) if kind == 2 else -1.0
        on = (np.abs(slot / 5 - sweep) < 0.35) if kind == 2 else (rung <= (n + which) % 5)
        level = 0.5 + 0.5 * thump
    elif act == "build":
        on = rung <= (int(st["roll"]) + which) % (2 + int(3.99 * st["rise"]))
        level = 0.5 + 0.5 * st["rise"]
    elif wait:
        on, level = rung == 0, 0.5 + 0.2 * np.sin(into * 8 + which)
    else:
        on = rung <= (n + which) % 5
        level = 0.75 + 0.25 * thump
    blast = (which == st["who"]) * horn * s.hero_light
    out = (lamp * np.maximum(on * level, blast) * face * (alive if hush else gain))[:, None] * c["lamp"]
    tail = (tall < -0.84) * (0.5 + 0.5 * st["bass"] + 0.5 * st["rise"])
    out += (np.clip(tail, 0, 1) * face * gain)[:, None] * c["tail"]
    rgb[i] = out
    # --- the floor: indicators, or tail lights in procession
    i, across, round_, face = st["floor"]
    if kind >= 0:
        behind = ((st["ride"] - round_) * 4) % 1.0
        rgb[i] = (np.clip(1 - behind / 0.75, 0, 1) * face * gain)[:, None] * c["tail"]
    else:
        side = (across > 0) == bool(n % 2)
        wink = ((round_ * 16) % 1.0 < 0.5) * (side | (act == "build")) * (thump if loud else 0.25 + 0.75 * (int(st["roll"] * 2) % 2) * st["rise"])
        rgb[i] = (wink * face * gain)[:, None] * c["wink"]
    # --- the top: mirrors glinting, or the headlamps streaming round
    i, round_, face = st["roof"]
    if kind >= 0:
        behind = ((round_ - st["ride"] * (1 if kind != 2 else -1)) * 4) % 1.0
        beam = np.clip(1 - behind / 0.7, 0, 1)
        rgb[i] = (beam * face * gain)[:, None] * c["lamp"]
    else:
        glint = ((round_ * 12 + into * 0.125) % 1.0 < 0.2) * (0.25 + 0.3 * st["bass"] + 0.7 * horn)
        rgb[i] = (glint * face * gain)[:, None] * c["chrome"]
    t = st["go"]
    if t < 1.0:
        rgb += (c["lamp"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("horn", c["lamp"], 0.3 + 0.7 * thump)
    f.light("wait", c["tail"], 1.0 if wait else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
