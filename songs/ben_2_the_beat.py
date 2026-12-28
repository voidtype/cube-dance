"""An air hockey table in an arcade, with a puck that only ever hits the wall on the beat.

The floor of the cube is the table, glowing blue with the air coming up through it when the bass is loud. You
never see the puck itself. You see where it is from the white mark it throws on each of the four walls as it
slides, brighter on the wall it's nearest, and on every kick it hits one: a white splash that runs both ways along
that rail. The two mallets chase it, a red one on the front wall and a purple one at the back. Each stab of the
lead is a goal, and the top bar over that end lights up.

The game keeps changing. Every eight bars something is added: the goal lights chase along the top, then there's a
second puck, then both, with the neon tubes in the posts half way up. In the breakdown the puck drifts and
nobody's playing. In the build it's a rally, the puck going faster and faster while the neon climbs the posts.
The drop is two pucks and the arcade lights full on: the four posts are neon tubes, red at the front and purple
at the back, that fill right to the top on every kick. Later drops take turns: the neon chases round the posts one
at a time, and then it's multiball, four pucks at once.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "2 the Beat (Extended Mix)", "artist": "Siggy Freud", "bpm": 127.0, "seconds": 263}
SWATCHES = {"puck": "#f4f8ff", "table": "#2050ff", "red": "#ff2840", "neon": "#b030ff"}
KNOBS = {"puck": Knob(1.0, 0.5, 2.0), "air": Knob(1.0, 0.0, 1.8)}
PADS = {"goal": Pad("fire", "red"), "neon": Pad("hold", "neon")}
HITS = (0.3, -0.5, 0.6, -0.2, -0.6, 0.4, 0.1, -0.4, 0.5, 0.0, -0.3, 0.7)  # where along the wall each hit lands


def place(k):
    """Where the puck's k-th hit is: it goes round the walls in turn, front, right, back, left."""
    spot = HITS[k % 12]
    return ((spot, 1.0), (1.0, -spot), (-spot, -1.0), (-1.0, spot))[k % 4]
GLOW = 0.5
DIP = 0.45
LIFT = 0.82
PUNCH = 0.4
SWELL = 1
FIRST = 0.01  # seconds to the first beat
PLAN = ((0, "groove"), (128, "break"), (176, "build"), (192, "drop"), (288, "break"), (336, "build"), (352, "drop"), (544, "outro"))  # in beats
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
    walls = []
    for flat, keep, side in ((x, z > 0.72, 1.0), (z, x > 0.72, 1.0), (x, z < -0.72, -1.0), (z, x < -0.72, -1.0)):
        i = np.flatnonzero(low & keep & ~post)
        walls.append((i, flat[i], side, 1.0 if i.size and z[i].mean() > -0.5 else 0.6))
    posts, ends = np.flatnonzero(post), np.flatnonzero(top & (np.abs(z) > 0.72) & ~post)
    return begin(Hero("stab", 350, 2200), walls=walls, posts=(posts, y[posts], z[posts] > 0, face[posts], (0, 1, 3, 2)[0] + np.where(z[posts] > 0, x[posts] > 0, 3 - (x[posts] > 0)).astype(int)),
                 ends=(ends, z[ends] > 0, np.abs(x[ends])), mallet=[0.0, 0.0], goal=9.0, scored=0, drift=0.0, lit=9.0)


def show(f, rgb):
    st, c = f.state, f.colour
    s, act, into, togo, nth, beats = listen(f)
    thump, alive, n = st["thump"], st["alive"], st["n"]
    loud = act in ("groove", "drop")
    hush = act == "build" and togo < 1.1
    neon = act == "drop" or f.pad["neon"].held
    stage = int(into // 32) % 4 if act == "groove" else 0  # what's been added to the game
    kind = (nth - 1 + int(into // 32)) % 3 if act == "drop" else 0
    st["goal"] += beats
    st["lit"] += beats
    if st["hero"].note and st["goal"] > 1.9 and loud or f.pad["goal"].pressed:
        st["goal"], st["scored"] = 0.0, st["scored"] + 1
    if act == "drop" and st["new"]:
        st["lit"] = 0.0
    if loud:
        st["drift"] = n + min(1.0, st["kick"])
    elif not hush:
        st["drift"] += beats * (0.5 + 1.5 * st["rise"] if act == "build" else 0.25)  # a rally, in the build
    gain = alive * (0.15 if hush else 1.0)
    pucks = []
    for k in range(4 if kind == 2 else 2 if neon or stage >= 2 else 1):
        t = st["drift"] + (3.25 if kind == 2 else 6.5) * k  # the others are out of step with the first
        a, b = place(int(t)), place(int(t) + 1)
        u = t % 1.0
        pucks.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, int(t) % 4, HITS[int(t) % 12] * (1, -1, -1, 1)[int(t) % 4], u))

    for w, (i, where_, side, face) in enumerate(st["walls"]):
        air = (0.3 + 0.6 * st["bass"]) * f.knob["air"]
        rgb[i] = (((where_ * 4) % 1.0 < 0.7) * face * (air * gain))[:, None] * c["table"]
        ends_on = w % 2 == 0  # the front and back walls, where the mallets are
        if ends_on:
            m = w // 2
            st["mallet"][m] += (float(np.clip(pucks[0][0], -0.75, 0.75)) - st["mallet"][m]) * (1 - np.exp(-beats / 0.3))
            guard = np.clip((0.2 - np.abs(where_ - st["mallet"][m])) * 12, 0, 1)
            rgb[i] += ((c["neon"] if m else c["red"]) - rgb[i]) * (guard * face * gain)[:, None]
        for px, pz, wall, spot, u in pucks:
            here, far = (px, pz) if w % 2 == 0 else (pz, px)
            near_ = 1 - abs(far - side) / 2  # 1 when the puck is on this wall
            mark = blob(where_, here, 0.2 * f.knob["puck"]) * near_ ** 2
            if wall == w and (loud or act == "build"):  # it has just hit this one
                mark = np.maximum(mark, blob(np.abs(where_ - spot), 1.1 * u, 0.16) * (1 - u))
            rgb[i] += (c["puck"] - rgb[i]) * (np.clip(mark, 0, 1) * face * gain)[:, None]
    # --- a goal: the bar over that end
    t = st["goal"]
    if stage in (1, 3) or act == "build":  # the goal lights chasing along the top
        i, front, mid = st["ends"]
        step = (n if act != "build" else int(st["roll"])) % 4
        rgb[i] = ((np.floor(mid * 5.5) % 4 == step) * (0.6 * gain))[:, None] * np.where(front[:, None], c["red"], c["neon"])
    if t < 1.5:
        i, front, mid = st["ends"]
        ours = front == (st["scored"] % 2 == 0)
        run = ours * ((mid * 4 - t * 3) % 1.0 < 0.5) * (1 - t / 1.5)
        rgb[i] = (run * gain * s.hero_light)[:, None] * np.where(front[:, None], c["red"], c["neon"])
    # --- the arcade lights
    if True:  # before the drop they only flicker at the bottom
        i, tall, front, face, which = st["posts"]
        full = 1.0 if neon else 0.5 if stage == 3 else 0.32 if loud else 0.16
        fill = full * (0.25 + 0.75 * thump if loud else 0.8 + 0.2 * np.sin(into * 1.5))
        if act == "build":  # climbing, with nothing to knock it back
            fill = 0.1 + 0.9 * st["rise"]
        elif kind == 1:  # round the posts, one at a time
            fill = np.where(which == n % 4, 1.0, 0.2)
        tube = np.clip((-1.0 + 2.0 * fill - tall) * 5, 0, 1) * ((tall * 5 - st["roll"] * 0.25) % 1.0 < 0.8)
        rgb[i] = (tube * face * gain)[:, None] * np.where(front[:, None], c["red"], c["neon"])
    t = st["lit"]
    if t < 1.0:
        rgb += (c["puck"] - rgb) * np.float32((1 - t) ** 2 * 0.5 * alive)
    f.light("goal", c["red"], 0.3 + 0.7 * thump)
    f.light("neon", c["neon"], 1.0 if neon else 0.3)


def render(f, rgb):
    show(f, rgb)
    phrase(f, rgb)
