"""An ice rink between sessions, and the machine that makes it smooth again.

The floor of the cube is the ice. After the skaters it's a mess: broken, scratchy flecks of white, different every
beat. The machine is the yellow block with a bright headlamp that drives round the rink, and every kick it chugs
forward. Behind it the ice is new: a calm, unbroken band of deep blue that follows it round and slowly wears away
again. The boards round the rink are low on the posts, and each stab of the lead is a skater who can't wait: a
pink streak that cuts along the top of the cube and leaves fresh scratches.

In the breakdown the machine parks and its beacon blinks. In the build the skaters pour back on: pink streaks
quicker and quicker, scratches all the way round and climbing the posts, while the machine revs at the front. The
drop is the whole rink done at once, so smooth it looks wet: one long wave of blue gliding round the floor and up
and down every post. Every eight bars the ice changes: two skaters carving round the top, and then the wave
running the other way under white floodlights.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "So Smooth (Original Mix)", "artist": "Malikk", "bpm": 127.0, "seconds": 332}
SWATCHES = {"smooth": "#1848ff", "scratch": "#dff2ff", "machine": "#ffc818", "skater": "#ff4aa8"}
KNOBS = {"scratches": Knob(1.0, 0.0, 2.0), "glide": Knob(1.0, 0.4, 2.0)}
PADS = {"skater": Pad("fire", "skater"), "park": Pad("hold", "machine")}
GLOW = 0.5
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (112, "build"), (128, "drop"), (144, "build"), (160, "drop"), (208, "break"), (240, "build"), (264, "drop"), (368, "break"), (416, "build"), (440, "drop"), (560, "build"), (576, "drop"), (640, "outro"))  # in beats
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
    floor, roof = np.flatnonzero(low), np.flatnonzero(top)
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    rng = np.random.default_rng(46)
    return begin(Hero("stab", 350, 2400), floor=(floor, (((0.25 * np.pi - turn[floor]) % TAU) / TAU).astype(np.float32), face[floor]),
                 roof=(roof, turn[roof] / TAU, face[roof]), posts=(posts, y[posts], which, face[posts]),
                 grain=rng.random(len(floor)).astype(np.float32), grit=rng.random(len(posts)).astype(np.float32),
                 at=0.1, skate=9.0, glide=0.0, done=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    park = f.pad["park"].held or act == "break"
    loud = act in ("groove", "drop") and not park
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not park else -1
    st["skate"] += beats
    st["done"] += beats
    if act == "drop" and st["new"]:
        st["done"] = 0.0
    if (st["hero"].note and st["skate"] > 1.9 and act == "groove") or f.pad["skater"].pressed or (act == "build" and st["tick"] and st["skate"] > 0.9):
        st["skate"] = 0.0
    if loud and kind < 0:
        st["at"] = (st["at"] + beats * (0.01 + 0.07 * thump)) % 1.0
    st["glide"] += beats * 0.125 * f.knob["glide"] * (-1 if kind == 2 else 1)
    gain = alive * (0.15 if hush else 1.0)
    step = n + np.floor(st["kick"] * 2) * 0.5 if act != "build" else st["roll"]
    amount = (0.3 + 0.5 * st["rise"]) * f.knob["scratches"]

    # --- the rink
    i, round_, face = st["floor"]
    if kind >= 0:
        wave = 0.5 + 0.5 * np.sin(TAU * (round_ * 2 - st["glide"]))
        rgb[i] = ((0.25 + 0.75 * wave ** 2) * face * ((0.7 + 0.3 * thump) * gain))[:, None] * c["smooth"]
    else:
        behind = (st["at"] - round_) % 1.0
        fresh = np.clip(1 - behind / 0.55, 0, 1) * (act != "build")
        rough = ((st["grain"] * 53 + step * 0.31) % 1.0 < amount) * (fresh < 0.3)
        out = (fresh * face * ((0.5 + 0.4 * st["bass"]) * gain))[:, None] * c["smooth"]
        out += (rough * face * ((0.5 + 0.3 * thump) * gain))[:, None] * c["scratch"]
        body = (behind < 0.06) | (behind > 0.985)
        lamp = behind > 0.985
        chug = 0.7 + 0.3 * thump if not park else 0.6
        out[body] = c["machine"] * (chug * (alive if hush else gain))
        out[lamp] = c["scratch"] * (alive if hush else gain)
        if park or act == "build":  # the beacon
            beacon = (behind > 0.02) & (behind < 0.04) & (int(into * (2 + 6 * st["rise"])) % 2 == 0)
            out[beacon] = c["scratch"] * alive
        rgb[i] = out
    # --- the boards, and in the drop the wave on the posts
    i, tall, which, face = st["posts"]
    if kind >= 0:
        wave = 0.5 + 0.5 * np.sin(TAU * (tall * 0.5 + which * 0.25 - st["glide"] * 2))
        lit = (0.15 + 0.85 * wave ** 3) * (0.6 + 0.4 * thump)
        tone = c["scratch"] if kind == 2 else c["smooth"]
        rgb[i] = (lit * face * gain * (0.6 if kind == 2 else 1.0))[:, None] * tone
    else:
        boards = (tall < -0.4) * ((tall * 9) % 1.0 < 0.6) * (0.5 + 0.3 * st["bass"])
        cut = ((st["grit"] * 53 + step * 0.31) % 1.0 < amount) * (tall < -1.0 + 2.0 * st["rise"]) * (act == "build")
        rgb[i] = (boards * face * gain)[:, None] * c["smooth"] + (cut * face * gain)[:, None] * c["scratch"]
    # --- the skaters, along the top
    i, turn, face = st["roof"]
    t = st["skate"]
    out = (((turn * 8) % 1.0 < 0.3) * face * ((0.3 + 0.3 * st["bass"]) * gain))[:, None] * c["scratch"]  # the floodlights
    if kind == 1:
        for sk in range(2):
            behind = (st["glide"] * 4 + sk * 0.5 - turn) % 1.0
            out += (c["skater"] - out) * (np.clip(1 - behind / 0.18, 0, 1) * face * gain)[:, None]
    elif kind >= 0:
        out = (((turn * 8) % 1.0 < 0.3) * face * ((0.3 + 0.5 * thump) * gain))[:, None] * c["scratch"]
    elif t < 1.5:
        behind = (t * 0.5 + (n % 4) * 0.25 - turn) % 1.0
        out += (c["skater"] - out) * (np.clip(1 - behind / 0.2, 0, 1) * (1 - t / 1.5) * face * (alive if hush else gain))[:, None]
    rgb[i] = out
    t = st["done"]
    if t < 1.0:
        rgb += (c["scratch"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("skater", c["skater"], 0.3 + 0.7 * thump)
    f.light("park", c["machine"], 1.0 if park else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
