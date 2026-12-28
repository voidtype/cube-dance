"""Ladies and gentlemen: the circus is about to begin.

The floor of the cube is the ring, a circle of gold bulbs that step round on every kick. The two front posts are
the curtains of the artistes' entrance, heavy red velvet hanging in folds from the top to the ground and swaying
a little with the bass. The ringmaster is the white spotlight on the top bar at the front. Whenever the voice makes
its announcement the spotlight swings to one side, and the curtain on that side is swept up to let somebody
through, then falls shut again.

In the breakdown the bulbs dim and the curtains hang still. The build is the drum roll: the bulbs chase round the
ring faster and faster and climb the two back posts, the curtains tremble, and the spotlight narrows to a point in
the middle. The drop is both curtains flying up at once, and the parade comes in. Every eight bars it's a new act:
white horses galloping round the ring, then acrobats flying across the top from post to post, then the whole ring
turning. All through it the bulbs run up every post.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ladies & Gentlemen (TOBEHONEST Extended Remix)", "artist": "Trallez, TOBEHONEST", "bpm": 125.0, "seconds": 361}
SWATCHES = {"velvet": "#ff1838", "bulb": "#ffc226", "spot": "#f8f8ff", "act": "#30b8ff"}
KNOBS = {"bulbs": Knob(1.0, 0.0, 1.6), "sway": Knob(1.0, 0.0, 2.5)}
PADS = {"announce": Pad("fire", "spot"), "curtain": Pad("hold", "velvet")}
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
GLOW = 0.3
SWELL = 0
FIRST = 0.02  # seconds to the first beat
PLAN = ((0, "intro"), (64, "groove"), (128, "break"), (176, "build"), (192, "drop"), (320, "break"), (416, "build"), (432, "drop"), (624, "outro"))  # in beats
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
    floor, bar, roof = np.flatnonzero(low), np.flatnonzero(top & (z > 0.72)), np.flatnonzero(top & (z <= 0.72))
    return begin(Hero("voice", 260, 1400), posts=(posts, y[posts], which, face[posts]),
                 floor=(floor, ((0.25 * np.pi - turn[floor]) % TAU) / TAU, face[floor]), bar=(bar, x[bar]),
                 roof=(roof, turn[roof] / TAU, face[roof]), up=[0.0, 0.0], said=9.0, side=0, ring=0.0, on=9.0, aim=0.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    shut = f.pad["curtain"].held or act == "break"
    loud = act in ("groove", "drop") and not shut
    hush = act == "build" and togo < 1.1
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" and not shut else -1
    st["said"] += beats
    st["on"] += beats
    if act == "drop" and st["new"]:
        st["on"] = 0.0
    if (st["hero"].note and st["said"] > 3.5 and act != "drop") or f.pad["announce"].pressed:
        st["said"], st["side"] = 0.0, 1 - st["side"]
    for k in range(2):
        want = 1.0 if kind >= 0 else 1.0 if (k == st["side"] and st["said"] < 2.2) else 0.0
        st["up"][k] += (want - st["up"][k]) * (1 - np.exp(-beats / 0.25))
    st["ring"] += beats * ((0.02 + 0.1 * thump) if loud else 0.0 if shut or hush else 0.05 + 0.5 * st["rise"] ** 2) * (2.0 if act == "drop" else 1.0)
    aim = 0.0 if act == "build" or kind >= 0 else (0.6 if st["side"] else -0.6) * (st["said"] < 2.5)
    st["aim"] += (aim - st["aim"]) * (1 - np.exp(-beats / 0.3))
    gain = alive * (0.15 if hush else 1.0)

    # --- the ring of bulbs, and the horses
    i, round_, face = st["floor"]
    bulbs = ((round_ * 24 - st["ring"] * 24 * 0.5) % 1.0 < 0.4) * (0.4 + 0.5 * thump * loud + 0.4 * st["rise"]) * f.knob["bulbs"] * (0.4 if shut else 1.0)
    out = (bulbs * face * gain)[:, None] * c["bulb"]
    if kind == 0:
        for h in range(3):
            behind = (st["ring"] * 0.6 + h / 3 - round_) % 1.0
            horse = np.clip(1 - behind / 0.1, 0, 1) * (0.7 + 0.3 * abs(np.sin(np.pi * (n + st["kick"]))))
            out += (c["spot"] - out) * (horse * face * gain)[:, None]
    rgb[i] = out
    # --- the curtains, and the bulbs climbing the back posts
    i, tall, which, face = st["posts"]
    front = which < 2
    lifted = np.where(which == 1, st["up"][1], st["up"][0])
    hem = -1.0 + 1.45 * lifted
    tremble = 0.02 * np.sin(np.pi * st["roll"] * 2) * st["rise"]
    fold = (tall * 6 + 0.25 * f.knob["sway"] * st["bass"] * np.sin(tall * 3 + into) + tremble * 30) % 1.0
    velvet = front * (tall > hem) * (0.45 + 0.55 * (fold < 0.6))
    out = (velvet * face * (alive if hush else gain))[:, None] * c["velvet"]
    climb = ~front * ((tall * 5 - st["ring"] * 6) % 1.0 < 0.4) * ((tall < -1.0 + 2.0 * st["rise"]) | (kind >= 0))
    if kind >= 0:
        climb = ((tall * 5 - st["ring"] * 6) % 1.0 < 0.4) * (tall < hem) + climb
    out += (np.clip(climb, 0, 1) * face * gain)[:, None] * c["bulb"]
    rgb[i] = out
    # --- the ringmaster's spotlight
    i, across = st["bar"]
    wide = 0.3 - 0.22 * st["rise"] + (0.5 * thump if kind >= 0 else 0.0)
    spot = np.clip((wide - np.abs(across - st["aim"])) * 10, 0, 1)
    rgb[i] = (spot * (alive if hush else gain))[:, None] * c["spot"]
    # --- the acrobats, flying across the top
    i, turn, face = st["roof"]
    if kind == 1:
        k = (n + min(1.0, st["kick"])) / 2
        flyer = np.clip(1 - np.abs((turn - k * 0.25 + 0.5) % 1.0 - 0.5) / 0.06, 0, 1) + np.clip(1 - np.abs((turn + k * 0.25 + 0.5) % 1.0 - 0.5) / 0.06, 0, 1)
        rgb[i] = (np.clip(flyer, 0, 1) * face * gain)[:, None] * c["act"]
    else:
        swag = ((turn * 16) % 1.0 < 0.5) * (0.3 + 0.5 * thump) * loud
        rgb[i] = (swag * face * gain)[:, None] * (c["act"] if kind >= 0 else c["velvet"])
    t = st["on"]
    if t < 1.0:
        rgb += (c["spot"] - rgb) * np.float32((1 - t) ** 2 * 0.4 * alive)
    f.light("announce", c["spot"], 0.3 + 0.7 * thump)
    f.light("curtain", c["velvet"], 1.0 if shut else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
