"""A pavement that lights up under your feet, and somebody moonwalking across it.

The floor of the cube is the pavement: eight paving stones along each side. A stone lights up pale blue when it's
stepped on and fades slowly afterwards. The dancer is two white socks on the front edge. He moonwalks: on every
kick one foot slides back a stone, so he glides steadily to the left while looking as if he's walking to the
right, and at the corner he turns round. The red stripes on the back posts are his jacket, twitching with the
bass. When the voice lets out a yelp he spins: a white whirl right round the pavement, and the sequins of one glove
glitter up the front right post.

In the breakdown he's frozen in a pose with one stone lit. In the build he goes up on his toes: white climbs both
front posts from the floor, and stones flicker on all round the pavement, quicker and quicker. He holds it. The
drop is the whole street lighting up: his trail runs right round the floor with a second one round the top. Every
eight bars the routine changes: the two trails cross in opposite directions, and then he spins on every other
kick.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Maikal Jaksan", "artist": "UN*DEUX", "bpm": 126.0, "seconds": 350}
SWATCHES = {"stone": "#8ecbff", "sock": "#fbfdff", "jacket": "#ff1c30", "stage": "#c040ff"}
KNOBS = {"glow": Knob(1.0, 0.4, 2.5), "sequins": Knob(1.0, 0.0, 2.0)}
PADS = {"spin": Pad("fire", "sock"), "pose": Pad("hold", "stage")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 2
FIRST = 0.00  # seconds to the first beat
PLAN = ((0, "intro"), (32, "groove"), (112, "build"), (128, "drop"), (256, "break"), (304, "build"), (320, "drop"), (384, "break"), (400, "build"), (416, "drop"), (480, "break"), (496, "build"), (512, "drop"), (640, "outro"))  # in beats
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
    rings = []
    for m in (low, top):
        i = np.flatnonzero(m)
        rings.append((i, np.floor((((0.25 * np.pi - turn[i]) % TAU) / TAU) * 32).astype(int) % 32, face[i]))
    posts = np.flatnonzero(post & ~low & ~top)
    which = np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)
    return begin(Hero("voice", 300, 1800), rings=rings, posts=(posts, y[posts], which, face[posts]),
                 grain=np.random.default_rng(54).random(len(posts)).astype(np.float32),
                 lit=[np.zeros(32), np.zeros(32)], at=28.0, way=-1.0, spin=9.0, walk=0.0, on=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    pose = f.pad["pose"].held or act == "break"
    loud = act in ("groove", "drop") and not pose
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not pose else -1
    st["spin"] += beats
    st["on"] += beats
    if act == "drop" and st["new"]:
        st["on"] = 0.0
    spin = (st["hero"].note and st["spin"] > 3.5 and act != "drop") or f.pad["spin"].pressed or (kind == 2 and s.ear.beat and n % 2 == 0)
    if spin:
        st["spin"] = 0.0
    fade = float(np.exp(-beats / (1.5 * f.knob["glow"])))
    for lit in st["lit"]:
        lit *= fade
    # --- where his feet are: stones 24 to 31 are the front edge, counted from the left
    if kind >= 0:
        st["walk"] += beats * (4.0 + 6.0 * thump)
        st["lit"][0][int(st["walk"]) % 32] = 1.0
        st["lit"][1][int(-st["walk"] if kind >= 1 else st["walk"] + 16) % 32] = 1.0
    elif loud and s.ear.beat:
        st["at"] += st["way"]
        if st["at"] <= 24.5 or st["at"] >= 30.5:
            st["way"] = -st["way"]
        st["lit"][0][int(st["at"]) % 32] = 1.0
    elif pose:
        st["lit"][0][int(st["at"]) % 32] = max(st["lit"][0][int(st["at"]) % 32], 0.6)
    elif act == "build" and st["tick"]:
        st["lit"][0][(int(st["roll"]) * 7) % 32] = 1.0
    t = st["spin"]
    if t < 1.0:
        st["lit"][0][int(st["at"] + t * 32) % 32] = 1.0
    gain = alive * (0.15 if hush else 1.0)

    # --- the pavement (and in the drop the one overhead)
    for k, (i, stone, face) in enumerate(st["rings"]):
        glow = st["lit"][k][stone]
        tone = c["stone"] if k == 0 else c["stage"]
        out = (np.maximum(glow, 0.2 * (k == 0) + 0.15 * st["bass"]) * face * gain)[:, None] * tone
        if k == 0 and kind < 0:
            foot = (stone == int(st["at"]) % 32) | (stone == int(st["at"] - st["way"] * (1 + (n % 2))) % 32)
            out[foot] = c["sock"] * (alive if hush else gain)
        rgb[i] = out
    # --- the posts: his jacket at the back, toes and glove at the front
    i, tall, which, face = st["posts"]
    back = which >= 2
    stripe = back * (np.abs(tall - 0.2 * np.sin(which * 2.0 + into * 0.5)) < 0.5 + 0.3 * st["bass"]) * ((tall * 7) % 1.0 < 0.55) * (0.5 + 0.4 * thump)
    out = (stripe * face * gain)[:, None] * c["jacket"]
    if act == "build":
        toes = ~back * (tall < -1.0 + 1.9 * st["rise"]) * ((tall * 6 - st["roll"] * 0.25) % 1.0 < 0.6)
        out += (toes * face * (alive if hush else gain))[:, None] * c["sock"]
    glint = max(0.0, 1 - st["spin"] / 2.0) if kind < 0 else 0.5 + 0.5 * thump
    glove = ((which == 1) | (kind >= 0)) * ((st["grain"] * 43 + np.floor(into * 4) * 0.37) % 1.0 < 0.2 * f.knob["sequins"]) * glint
    out += (c["sock"] - out) * (glove * face * gain)[:, None]
    rgb[i] = out
    t = st["on"]
    if t < 1.0:
        rgb += (c["sock"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("spin", c["sock"], 0.3 + 0.7 * thump)
    f.light("pose", c["stage"], 1.0 if pose else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
