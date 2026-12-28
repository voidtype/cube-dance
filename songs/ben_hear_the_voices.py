"""A bell tower with a bell in each corner of the cube, a red rope down each post, and a robot in the belfry.

Every kick rings the next bell round. Its rope is pulled, so the red grip on it drops down the post and climbs
back, the bell at the top of the post glows bronze, and the sound of it runs out along the top of the cube both
ways. The bass is the hum of the tower in the floor. The voices are a robot's, so they come out as code: each
syllable punches a new pattern of pale blocks up all four posts, and a mouth of blocks opens along the top bar at
the front, wider the louder it speaks.

Before the drop the bells ring in plain rounds: one, two, three, four. In the breakdown one bell tolls. In the
build the ringing runs round the tower faster and faster while the ropes are hauled lower and lower, and then all
four are held down for a beat. The drop is the moment they're let go: all four at once, then two bells on every
kick, in a pattern that changes every bar. In the second drop the bells answer each other on the half beat as well,
bronze and then red.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hear The Voices (Original Mix)", "artist": "Dutchican Soul, Greg Van Bueren", "bpm": 122.0, "seconds": 350}
SWATCHES = {"bell": "#ffa020", "rope": "#ff2048", "hum": "#2030d0", "voice": "#d0f4ff"}
KNOBS = {"ring": Knob(1.0, 0.4, 2.0), "voices": Knob(1.0, 0.0, 1.6)}
PADS = {"peal": Pad("fire", "bell"), "toll": Pad("hold", "hum")}
ROWS = ((0, 1, 2, 3), (1, 0, 3, 2), (1, 3, 0, 2), (3, 1, 2, 0))  # the order they ring in, a new row every bar
GLOW = 0.2
PUNCH = 0.15
DIP = 0.45
LIFT = 0.82
SWELL = 2
FIRST = 0.49  # seconds to the first beat
PLAN = ((0, "groove"), (160, "break"), (176, "build"), (191, "drop"), (352, "break"), (432, "build"), (447, "drop"))  # in beats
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
    ropes = []
    for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        i = np.flatnonzero(post & (x * sx > 0) & (z * sz > 0))
        ropes.append((i, y[i], 1.0 if sz > 0 else 0.6, np.abs((turn[top] - np.arctan2(sz, sx) + np.pi) % TAU - np.pi)))
    posts, floor, mouth = np.flatnonzero(post & ~top), np.flatnonzero(low), np.flatnonzero(top & (z > 0.72) & ~post)
    corner = (x[posts] > 0).astype(int) + 2 * (z[posts] < 0)
    block = np.floor((y[posts] + 1) * 4).astype(int)
    return begin(Hero("voice", 260, 1400), ropes=ropes, top=(np.flatnonzero(top), face[top]),
                 posts=(posts, (block + 3 * corner) % 8, ((y[posts] + 1) * 4) % 1.0 < 0.8, face[posts]),
                 mouth=(mouth, np.floor(np.abs(x[mouth]) / 0.72 * 6) / 6), floor=(floor, turn[floor], face[floor]),
                 rung=[9.0] * 4, word=0b10110100, hum=0.0, told=0, next=0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1  # all four ropes held down
    if st["hero"].note:  # a new word of code for each syllable
        st["word"] = (st["word"] * 5 + 3 + int(st["hero"].pitch * 13)) % 256 | 1
    ring = []
    if loud and s.ear.beat and s.drive > 0.3 and not f.pad["toll"].held:
        row = ROWS[(n // 4) % 4] if act == "drop" else ROWS[0]
        ring = [row[n % 4], row[(n + 2) % 4]] if act == "drop" else [row[n % 4]]
    elif act == "drop" and nth >= 2 and st["kick"] - beats < 0.5 <= st["kick"]:
        ring = [(n + 1) % 4]  # the answer, on the half beat
    elif act == "build" and st["tick"] and not hush:  # round the tower, faster and faster
        st["next"] = (st["next"] + 1) % 4
        ring = [st["next"]]
    elif act not in ("groove", "drop", "build") or f.pad["toll"].held:  # one bell tolls
        if int(into / 4) != st["told"]:
            ring = [0]
        st["told"] = int(into / 4)
    if act == "drop" and st["new"] or f.pad["peal"].pressed:
        ring = [0, 1, 2, 3]
    gain = alive * (0.15 if hush else 1.0)

    # --- the hum of the tower in the floor
    i, turn, face = st["floor"]
    st["hum"] += beats * (0.4 + 2.0 * st["rise"])
    swell = 0.5 + 0.5 * np.sin(turn * 2 + st["hum"])
    rgb[i] = (swell * face * ((0.15 + 0.5 * st["rise"] + (0.9 if act == "drop" else 0.5) * st["bass"]) * gain))[:, None] * c["hum"] * 1.2
    # --- the robot's voice: blocks of code up the posts, and its mouth along the top bar
    speak = min(1.0, st["voice"] * 1.7) * f.knob["voices"] * s.hero_light
    if speak > 0.2:
        i, bit, solid, face = st["posts"]
        code = ((st["word"] >> bit) & (st["word"] >> ((bit + 3) % 8) | bit % 2) & 1) * solid
        rgb[i] = (code * face * (speak * gain))[:, None] * c["voice"]
        i, out = st["mouth"]
        rgb[i] = ((out < min(1.0, st["hero"].level * 1.5)) * (speak * gain))[:, None] * c["voice"]
    # --- the four bells
    j, face = st["top"]
    sound, echo = np.zeros(len(j), np.float32), np.zeros(len(j), np.float32)
    for k, (i, tall, front, away) in enumerate(st["ropes"]):
        if k in ring:
            st["rung"][k] = 0.0
        st["rung"][k] += beats
        t = st["rung"][k]
        pull = 1.0 if hush else np.sin(np.pi * min(t / 1.4, 1.0))  # down the post and back
        low = 0.35 - 0.6 * st["rise"]  # hauled lower as the build goes on
        grip = blob(tall, low - (1.0 - 0.6 * st["rise"]) * pull, 0.2) * (((tall * 9) % 1.0 < 0.6) * 0.5 + 0.5)
        rgb[i] += (c["rope"] - rgb[i]) * (grip * front * gain)[:, None]
        glow = (tall > 0.8) * (0.25 + 0.75 * float(np.exp(-t / 0.9)))
        if act == "drop":  # in the peal the whole post rings with it
            glow = np.maximum(glow, 0.7 * float(np.exp(-t / 0.5)))
        red = act == "drop" and nth >= 2 and k % 2 == 1
        rgb[i] += ((c["rope"] if red else c["bell"]) - rgb[i]) * (glow * front * gain)[:, None]
        far = 1.5 * f.knob["ring"]
        if t < far:  # the sound of it goes out along the top, both ways
            wave = blob(away, 0.2 + 1.6 * t / f.knob["ring"], 0.7 if act == "drop" else 0.35) * (1 - t / far)
            np.maximum(echo if red else sound, wave, out=echo if red else sound)
    rgb[j] += (c["bell"] - rgb[j]) * (sound * face * gain)[:, None]
    rgb[j] += (c["rope"] - rgb[j]) * (echo * face * gain)[:, None]
    f.light("peal", c["bell"], 0.3 + 0.7 * thump)
    f.light("toll", c["hum"], 1.0 if f.pad["toll"].held else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
