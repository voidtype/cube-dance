"""An interrogation. One hard-edged lamp in a black room, and the shadow of whoever's talking.

A person stands in the beam. The frame only shows where the light lands and where their head and
shoulders cut it out, with a red rim. Each syllable makes the lamp flare and the shadow lunge.
Intro: a bare bulb swings from the ceiling, with nobody in the chair. Then come the questions, the
lamp jabbing from corner to corner and closing in. First drop: the lamp is slammed sideways, so one
half of a wall is white, the other black with a red outline, and it's whipped to a new wall on the
bass. Then the manhunt: red dots run along the frame and one small spotlight hunts them. Later, two
stories, a warm blade and a cold one, slice the room and show red only where they agree. Breakdown:
light through window blinds, sliding. Second drop: the lamp breaks. Its splinters scatter as white
dots and the shadow itself glows, half red and half outline; then an identity parade.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Score, Walkers, ball, inside, slab, turned

API = 1
SONG = {"title": "Vision", "artist": "Waeys & PAV4N & PAV4N", "bpm": 140, "seconds": 205}
SWATCHES = {"lamp": "#fff0cc", "rim": "#ff1404", "cold": "#6fa8ff"}
KNOBS = {"iris": Knob(1.0, 0.6, 1.5), "shadow": Knob(1.0, 0.5, 1.6)}
QUARTER = np.pi / 2


def setup(cube):
    return {"voice": Hero("voice", 260, 1100), "bass": Hero("bass"), "score": Score(),
            "xyz": np.array(cube.xyz, np.float32), "way": cube.xyz / np.linalg.norm(cube.xyz, axis=1)[:, None],
            "glow": np.zeros((cube.n, 3), np.float32), "swing": 0.0, "slide": 0.0, "yaw": 0.0, "to": 0.0,
            "pitch": 0.0, "lean": 0.0, "side": 1, "jolt": 0.0, "turn": 0, "iris": 0.6, "beats": 0,
            "runners": Walkers(cube, 3), "shards": Walkers(cube, 7), "spot": np.zeros(3, np.float32),
            "blade": 0.0}


def aim(yaw, pitch):
    c = np.cos(pitch)
    return np.array([np.sin(yaw) * c, np.sin(pitch), np.cos(yaw) * c], np.float32)


def project(xyz, yaw, pitch, back=1.05, lamp=None):
    """The room as the lamp sees it: across, up, and which lights are in front of it."""
    d = aim(yaw, pitch)
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)], np.float32)
    p = xyz - (-back * d if lamp is None else np.asarray(lamp, np.float32))
    w = p @ d
    front = w > 0.15
    w = np.maximum(w, 0.15)
    return (p @ right) / w, (p @ np.cross(d, right)) / w, front


def person(u, v, size=1.0, lean=0.0):
    """Distance to a head and shoulders, negative inside. The head reaches the far top rail."""
    u = (u - lean * (0.5 + v)) / size
    head = np.hypot(u, (v - 0.52) * 0.8) - 0.17
    body = np.maximum(np.abs(u) - np.clip(0.42 - 0.5 * np.maximum(v + 0.05, 0), 0.08, 0.42), v - 0.4)
    return np.minimum(head, body)


def hard(d, edge=0.012):
    return np.clip(0.5 - d / (2 * edge), 0, 1)


def line(d, width):
    return np.clip(1.6 - 1.6 * np.abs(d) / width, 0, 1)


def render(f, rgb):
    st, k = f.state, f.knob
    voice, bass = st["voice"], st["bass"]
    s = st["score"].follow(f, voice)
    ear, dt, xyz = s.ear, f.dt, st["xyz"]
    bass.hear(f.audio, ear, dt, s.span)
    step = dt / s.span
    lamp, rim, cold = (f.colour[n] for n in ("lamp", "rim", "cold"))
    if f.discontinuity:
        st["glow"][:] = 0
    if voice.note:  # each syllable: the talker throws their weight the other way
        st["side"], st["jolt"] = -st["side"], 1.0
    st["jolt"] *= np.exp(-step / 0.45)
    st["lean"] += (0.2 * st["side"] * voice.shine - st["lean"]) * (1 - np.exp(-step / 0.12))
    st["swing"] += step / 4
    st["slide"] += step / 16
    alive = min(1.0, 0.25 + 3 * f.energy)
    talk = voice.shine
    say = alive * (0.42 + 0.58 * max(st["jolt"], 0.75 * voice.level * talk))
    size = k["shadow"] * (0.8 + 0.25 * talk + 0.35 * st["jolt"])
    raging = s.storm > 0.65 and s.drops > 0
    out = np.zeros_like(rgb)

    if raging:
        broken = s.drops % 2 == 0
        scene = s.scene % 3
        if s.drops == 1 and scene:
            scene = 3 - scene  # the first time round, the manhunt comes before the two stories
        if s.drop:
            st["turn"], st["beats"], st["iris"], st["to"] = 0, 0, 0.9, round(st["yaw"] / QUARTER) * QUARTER
        if ear.beat:
            st["beats"] += 1
            if st["beats"] % 2 == 1 and s.since > 1:  # half time: a new wall every other beat
                st["turn"] += 1
                st["to"] += QUARTER * (1, 1, 2, -1)[st["turn"] % 4]
        st["yaw"] += (st["to"] - st["yaw"]) * (1 - np.exp(-step / 0.09))
        st["pitch"] += (0.32 * (-1) ** st["turn"] * (scene == 1) - st["pitch"]) * (1 - np.exp(-step / 0.15))
        punch = max(ear.thump, bass.level)
        st["iris"] += (0.5 + 0.38 * punch - st["iris"]) * (1 - np.exp(-step / 0.1))
        iris = st["iris"] * k["iris"] * min(1.0, 0.6 + s.since / 1.2)
        power = alive * (0.45 + 0.55 * max(punch, st["jolt"]))
        half = (-1) ** (st["turn"] // 2)  # so the lit post changes with the wall
        u, v, front = project(xyz, st["yaw"], st["pitch"])
        d = person(u, v, size, st["lean"])
        seam = hard(-half * (u - 0.3 * half * v - 0.5 * st["lean"]))  # which half of the face is lit
        if not broken and scene == 0:  # lit from one side only: half a wall, half a face
            out += (front * hard(np.hypot(u, v) - iris - 0.25) * seam * hard(-d) * power)[:, None] * lamp
            out += (front * (1 - seam) * line(d, 0.08 + 0.08 * st["jolt"]))[:, None] * rim
        elif not broken and scene == 1:  # two stories: they only agree where the blades cross
            st["blade"] += step / 16 + 0.05 * step * punch
            yaw, thick = 2 * np.pi * st["blade"], 0.13 + 0.1 * punch
            good = inside(slab(turned(xyz, yaw, 0.0, 0.85), thick))
            bad = inside(slab(turned(xyz, -yaw + 0.8, 0.0, -0.85), thick))
            first = st["beats"] % 2
            out += (good * (1 - bad) * alive * (power if first else 0.3))[:, None] * lamp
            out += (bad * (1 - good) * alive * (0.3 if first else power))[:, None] * cold
            out += (good * bad)[:, None] * rim
        elif not broken:  # the manhunt: they bolt on the bass and the spotlight comes after them
            run = st["runners"]
            run.move(step * (0.2 + 0.9 * punch) * np.array([1.0, 0.8, 0.65]))
            prey = run.at[st["turn"] // 2 % 3]
            st["spot"] += (prey - st["spot"]) * (1 - np.exp(-step / 0.3))
            dots = run.light(0.17).max(axis=1)
            pool = inside(ball(xyz - st["spot"].astype(np.float32), (0.5 + 0.22 * punch) * k["iris"]))
            out += (pool * (1 - dots) * power)[:, None] * lamp
            out += dots[:, None] * rim
        elif scene == 1:  # the identity parade: three stand there, one is picked out
            who = st["beats"] % 3 - 1
            for i in (-1, 0, 1):
                d = person(u - 0.78 * i, v, 0.85 * size, st["lean"] * (i == who))
                out += (front * (hard(d) * power if i == who else 0.6 * line(d, 0.09)))[:, None] * rim
            out += (front * hard(np.abs(u - 0.78 * who) - 0.05) * (v > 0.3) * ear.thump)[:, None] * lamp
        else:  # the shadow burns, half solid and half outline, while bits of the lamp scatter
            d = person(u, v, size * (1.5 + 0.4 * punch), st["lean"])
            out += (front * np.maximum(hard(d) * seam * power, 0.8 * line(d, 0.07)))[:, None] * rim
            shards = st["shards"]
            shards.move(step * (0.12 + 1.1 * ear.thump) * np.linspace(0.6, 1.3, 7))
            out += shards.light(0.1 + 0.08 * ear.crack).max(axis=1)[:, None] * lamp
            if scene == 2:  # and somebody behind you
                u, v, front = project(xyz, st["yaw"] + np.pi, -st["pitch"])
                d = person(u, v, size * 1.2, -st["lean"])
                out += (front * line(d, 0.07) * ear.crack)[:, None] * cold
        if s.since < 3:  # the iris bursts open over the whole room, a thin hard ring
            turn = np.arccos(np.clip(st["way"] @ aim(st["yaw"], 0), -1, 1))
            ring = line(turn - 1.05 * s.since, 0.14) * (1 - s.since / 3) ** 0.5
            out += ring[:, None] * (rim if broken else lamp)
    elif s.drops:  # window blinds, sliding over whoever still talks
        u, v, front = project(xyz, st["yaw"], 0.0, back=1.6)
        st["yaw"] += step * 0.045
        st["to"] = np.round(st["yaw"] / QUARTER) * QUARTER
        slat = np.abs((v + 0.35 * u) * 3.6 + 2 * st["slide"]) % 1.0
        d = person(u, v * 1.1, size * 0.9, st["lean"])
        blind = front * hard(np.abs(slat - 0.5) - 0.17, 0.04) * hard(np.hypot(u, v) - 0.85)
        out += (blind * hard(-d) * say)[:, None] * lamp
        out += (front * line(d, 0.09) * talk * (0.35 + 0.65 * st["jolt"]))[:, None] * rim
    elif s.opened < 32:  # the bare bulb on its flex, and an empty chair
        turn = 2 * np.pi * st["swing"]
        wide, slow = np.sin(turn / 2), turn / 11
        tip = np.array([np.sin(slow) * wide, 0, np.cos(slow) * wide]) * 0.75
        yaw = np.arctan2(tip[0] + 0.25 * np.cos(slow), tip[2] - 0.25 * np.sin(slow))
        lean = np.hypot(tip[0], tip[2])
        u, v, front = project(xyz, yaw, -QUARTER + 0.35 + 0.75 * lean, lamp=(0.4 * tip[0], 1.1, 0.4 * tip[2]))
        pool = np.hypot(u, v) - 0.56 * k["iris"]
        out += (front * hard(pool) * say)[:, None] * lamp
        out += (front * line(pool, 0.07) * st["jolt"])[:, None] * rim
        st["yaw"] = st["to"] = 0.0
        st["beats"] = 0
    else:  # the questions: jabbed at a corner, each one closer
        if ear.beat:
            st["beats"] += 1
            if st["beats"] % 4 == 1:
                st["turn"] += 1
                st["to"] = QUARTER * ((0, 2, 1, 3)[st["turn"] % 4] + 0.5)
        st["yaw"] += (st["to"] - st["yaw"]) * (1 - np.exp(-step / 0.12))
        close = 0.72 - 0.09 * (s.scene % 3) + 0.08 * ear.thump
        u, v, front = project(xyz, st["yaw"], 0.36 * (-1) ** st["turn"], back=0.7)
        d = person(u, v + 0.25, size * 0.6, st["lean"])
        out += (front * hard(np.hypot(u, v) - close * k["iris"]) * hard(-d) * say)[:, None] * lamp
        out += (front * line(d, 0.11) * hard(np.hypot(u, v) - 1.1) * talk)[:, None] * rim

    # A hot filament takes a moment to go dark
    st["glow"] *= np.exp(-step / 0.16)
    np.maximum(st["glow"], out, out=st["glow"])
    rgb += np.minimum(st["glow"], 1) * max(s.light, 0.0)
