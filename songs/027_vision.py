"""An interrogation. One hard-edged lamp in a black room, and the shadow of whoever's talking.

A person stands in the beam. The frame only shows where the light lands and where their head and
shoulders cut it out, with a red rim. Each syllable makes the lamp flare and the shadow lunge.
Intro: a bare bulb swings from the ceiling, with nobody in the chair. Then come the questions: one
post goes white, and across the room the answer climbs another post in red, as high as the voice.
First drop: the lamp is slammed sideways, so one half of a wall is white, the other black with a red
outline, the corner straight across the room burns red, and it's whipped to a new wall on the bass. Then the manhunt, a spotlight after three red
dots; two stories, a warm blade and a cold one that show red only where they agree; and the third
degree, where each syllable throws the light to the other half of the face. Breakdown: light through
window blinds, sliding, and a door ajar on one post. Second drop: the lamp shatters. A whole white wall with the shadow burning
red in it breaks into wedges of glass that fly off round the room. Then an identity parade, somebody
behind you, and the confession: warm and cold lamps on neighbouring walls, red on the post they share.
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
            "blade": 0.0, "raging": False, "heard": 0, "hit": 0.0, "who": 0, "quiet": 0.0, "answer": 0.0,
            "face": 1, "held": 9.0}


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
        st["raging"], st["heard"], st["hit"] = False, 0, 0.0
    if voice.note:  # each syllable: the talker throws their weight the other way
        st["side"], st["jolt"] = -st["side"], 1.0
    st["held"] += step
    if voice.note and st["held"] > 0.9:  # fast talking mustn't make the third degree flicker
        st["face"], st["held"] = -st["face"], 0.0
    st["jolt"] *= np.exp(-step / 0.45)
    st["lean"] += (0.2 * st["side"] * voice.shine - st["lean"]) * (1 - np.exp(-step / 0.12))
    st["swing"] += step / 4
    st["slide"] += step / 16
    alive = min(1.0, 0.25 + 3 * f.energy)
    talk = voice.shine
    say = alive * (0.42 + 0.58 * max(st["jolt"], 0.75 * voice.level * talk))
    size = k["shadow"] * (0.8 + 0.25 * talk + 0.35 * st["jolt"])
    # The deck knows a chorus from a verse. Without it, go by the weight of the beat.
    part = f.track.phrase.kind if f.track and f.track.phrase else None
    st["heard"] += bool(ear.beat)
    if part:
        st["raging"] = s.drop or part == "chorus" and (s.drops > 0 or s.storm > 0.65)
    else:
        st["raging"] = s.drop or s.drops > 0 and s.storm > (0.35 if st["raging"] else 0.65)
    raging = st["raging"]
    waiting = part == "intro" if part else st["heard"] < 64
    st["hit"] += step
    out = np.zeros_like(rgb)

    if raging:
        broken = s.drops > 0 and s.drops % 2 == 0
        scene = s.scene % 4
        if s.drop:
            st["turn"], st["beats"], st["iris"], st["to"] = 0, 0, 0.9, round(st["yaw"] / QUARTER) * QUARTER
            st["yaw"], st["hit"] = st["to"], 0.0
        if ear.beat:
            st["beats"] += 1
            # Half time: a new wall every other beat. Broken glass needs a whole bar to fly.
            if st["beats"] % (4 if broken and scene == 0 else 2) == 1 and s.since > 1:
                st["hit"] = 0.0
                st["turn"] += 1
                st["to"] += QUARTER * (1, 1, 2, -1)[st["turn"] % 4]
        st["yaw"] += (st["to"] - st["yaw"]) * (1 - np.exp(-step / 0.09))
        st["pitch"] += (0.32 * (-1) ** st["turn"] * (scene in (1, 2)) - st["pitch"]) * (1 - np.exp(-step / 0.15))
        punch = max(ear.thump, bass.level)
        st["iris"] += (0.5 + 0.38 * punch - st["iris"]) * (1 - np.exp(-step / 0.1))
        iris = st["iris"] * k["iris"]
        power = alive * (0.45 + 0.55 * max(punch, st["jolt"]))
        half = (-1) ** (st["turn"] // 2)  # so the lit post changes with the wall
        u, v, front = project(xyz, st["yaw"], st["pitch"])
        d = person(u, v, size, st["lean"])
        reach = 0.3 * (k["iris"] - 1)  # an open iris spills past the middle of the face
        seam = hard(-half * (u - 0.3 * half * v - 0.5 * st["lean"]) - reach)  # which half of the face is lit
        if not broken and scene in (0, 3):  # lit from one side only: half a wall, half a face
            if scene == 3:  # the third degree: every syllable throws the light to the other half
                seam = hard(-st["face"] * (u - 0.25 * v) - reach)
            out += (front * hard(np.hypot(u, v) - iris - 0.35) * seam * hard(-d) * power)[:, None] * lamp
            out += (front * (1 - seam) * line(d, 0.08 + 0.08 * st["jolt"]))[:, None] * rim
            if scene == 0:  # and red on the far wall, the corner straight across the room from the white one
                u2, v2, far = project(xyz, st["yaw"] + np.pi, 0.0)
                red = far * hard(np.hypot(u2, v2) - iris - 0.35) * hard(-half * (u2 - 0.3 * half * v2) - reach)
                out += (red * hard(-person(u2, v2, size, -st["lean"])) * power)[:, None] * rim
            if s.drops and s.since < 2.5:  # the slam: most of that side of the room too, sliding away into the half wall
                out_to = xyz @ np.array([-half * np.cos(st["yaw"]), 0, half * np.sin(st["yaw"])], np.float32)
                side = hard(0.9 - out_to) * hard(-0.75 + 1.8 * max(s.since - 1, 0) / 1.5 - xyz @ aim(st["yaw"], 0))
                out += (side * hard(-d) * alive)[:, None] * lamp
        elif not broken and scene == 2:  # two stories: they only agree where the blades cross
            st["blade"] += step / 16 + 0.05 * step * punch
            yaw, thick = 2 * np.pi * st["blade"], (0.13 + 0.1 * punch) * k["iris"]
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
            dots = run.light(0.24).max(axis=1)
            pool = inside(ball(xyz - st["spot"].astype(np.float32), (0.62 + 0.3 * punch) * k["iris"]))
            out += (pool * (1 - dots) * power)[:, None] * lamp
            out += dots[:, None] * rim
        elif scene == 0:  # the lamp shatters: a white wall, then wedges of it fly off round the room
            way, ahead = st["way"], aim(st["to"], 0)
            off = np.arccos(np.clip(way @ ahead, -1, 1))
            across = way @ np.array([np.cos(st["to"]), 0, -np.sin(st["to"])], np.float32)
            wedge = (np.arctan2(way[:, 1], across) / (2 * np.pi) * 7 + 0.37 * st["turn"]) % 7
            flown = 1 - np.exp(-max(st["hit"] - 0.6, 0) / 1.3)  # it hangs for a moment before it goes
            speed = np.array([0.75, 0.3, 1.0, 0.5, 0.9, 0.2, 0.62])[(wedge.astype(int) + st["turn"]) % 7]
            front_edge = 1.06 * k["iris"] + 2.3 * speed * flown
            glass = hard(off - front_edge) * hard(front_edge - (1.06 - 0.5 * flown) * k["iris"] - off)
            glass *= np.abs(wedge % 1 - 0.5) < (0.47 - 0.12 * flown) * min(k["iris"], 1)
            burn = front * hard(d)
            out += (glass * (1 - burn) * alive * (1 - 0.35 * flown))[:, None] * lamp
            out += np.maximum(burn * power, front * 0.8 * line(d, 0.08))[:, None] * rim
            # Behind you the far wall glows red, a gate that sinks into the floor as the glass comes round
            u2, v2, far = project(xyz, st["to"] + np.pi, 0.0)
            gate = far * hard(xyz[:, 1] + 1.35 - 2.75 * np.clip(1.6 - 0.45 * st["hit"], 0, 1))
            gate *= hard(np.maximum(np.abs(u2), np.abs(v2)) - 0.62 * k["iris"])
            out += (gate * hard(-np.maximum(np.abs(u2) - 0.3, v2 - 0.3)) * (1 - glass) * alive)[:, None] * rim
        elif scene == 1:  # the identity parade: whoever speaks steps out against a white panel
            st["quiet"] += step
            if voice.note and st["quiet"] > 0.9 or st["quiet"] > 4:
                st["who"], st["quiet"] = (st["who"] + 1) % 3, 0.0
            who = st["who"] - 1
            for i in (-1, 0, 1):
                d = person(u - 0.78 * i, v, 0.85 * size, st["lean"] * (i == who))
                body = hard(d) if i == who else 0.0
                out += (front * (body * power if i == who else 0.8 * line(d, 0.1)))[:, None] * rim
                if i == who:
                    panel = hard(np.abs(u - 0.78 * i) - 0.36 * k["iris"]) * hard(np.abs(v) - 0.8 * k["iris"])
                    out += (front * panel * (1 - body) * power)[:, None] * lamp
        elif scene == 2:  # the shadow burns while splinters scatter, and there's somebody behind you
            d = person(u, v, size * (1.5 + 0.4 * punch), st["lean"])
            out += (front * np.maximum(hard(d) * seam * power, 0.8 * line(d, 0.07)))[:, None] * rim
            shards = st["shards"]
            shards.move(step * (0.12 + 1.1 * ear.thump) * np.linspace(0.6, 1.3, 7))
            out += shards.light((0.17 + 0.12 * ear.crack) * k["iris"]).max(axis=1)[:, None] * lamp
            u, v, front = project(xyz, st["yaw"] + np.pi, -st["pitch"])
            d = person(u, v, size * 1.2, -st["lean"])
            out += (front * np.maximum(hard(d) * ear.crack, 0.5 * line(d, 0.07)))[:, None] * cold
        else:  # the confession: two lamps on neighbouring walls, and red where their light agrees
            u2, v2, front2 = project(xyz, st["yaw"] + QUARTER, 0.0)
            warm = front * hard(np.maximum(np.abs(u), np.abs(v)) - 0.4 - 0.3 * iris)
            blue = front2 * hard(np.maximum(np.abs(u2), np.abs(v2)) - 0.4 - 0.3 * iris)
            both = warm * blue
            first = st["beats"] // 2 % 2  # one asks and the other answers; the talker stands in both
            gone = hard(d) if first else hard(person(u2, v2, size, st["lean"]))
            out += (warm * (1 - both) * (1 - gone * first) * alive * (power if first else 0.25))[:, None] * lamp
            out += (blue * (1 - both) * (1 - gone * (1 - first)) * alive * (0.25 if first else power))[:, None] * cold
            out += (both * alive * (0.6 + 0.4 * max(st["jolt"], punch)))[:, None] * rim
        if s.since < 3:  # the iris bursts open over the whole room, a thin hard ring
            turn = np.arccos(np.clip(st["way"] @ aim(st["yaw"], 0), -1, 1))
            ring = line(turn - 1.05 * s.since, 0.14) * (1 - s.since / 3) ** 0.5
            out += ring[:, None] * (rim if broken else lamp)
    elif s.drops and part != "outro":  # window blinds, sliding over whoever still talks
        u, v, front = project(xyz, st["yaw"], 0.0, back=1.6)
        st["yaw"] += step * 0.045
        st["to"] = np.round(st["yaw"] / QUARTER) * QUARTER
        slat = np.abs((v + 0.35 * u) * 2.4 + 2 * st["slide"]) % 1.0  # few and broad, to read from a distance
        d = person(u, v * 1.1, size * 0.9, st["lean"])
        blind = front * hard(np.abs(slat - 0.5) - 0.2 * k["iris"], 0.03) * hard(np.hypot(u, v) - 0.85 * k["iris"])
        out += (blind * hard(-d) * say)[:, None] * lamp
        # A door ajar: one post alight, somebody's shadow going up it, and another post every eight beats
        door = int(2 * st["slide"])
        u2, _, far = project(xyz, QUARTER * ((0, 1, 3, 2)[door % 4] + 0.5), 0.0, back=0.7)
        passing = np.abs(xyz[:, 1] + 1.7 - 3.4 * (2 * st["slide"] - door)) - 0.22 * k["shadow"]
        ajar = far * hard(np.abs(u2) - 0.17 * k["iris"]) * hard(-passing)
        out *= (1 - ajar)[:, None]
        out += (ajar * alive * 0.8)[:, None] * lamp
        out += (front * (1 - ajar) * line(d, 0.09) * talk * (0.35 + 0.65 * st["jolt"]))[:, None] * rim
    elif waiting or part == "outro":  # the bare bulb on its flex, and an empty chair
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
    else:  # the questions: one post asks in white, another answers in red, as high as the voice
        closer = s.scene % 2
        if ear.beat:
            st["beats"] += 1
            if st["beats"] % (2 if closer else 4) == 1:
                st["turn"] += 1
                st["to"] = QUARTER * ((0, 2, 1, 3)[st["turn"] % 4] + 0.5)
        st["yaw"] = st["to"]
        st["answer"] += (talk * (0.25 + 0.6 * voice.level + 0.35 * st["jolt"]) - st["answer"]) * (1 - np.exp(-step / 0.1))
        u, v, front = project(xyz, st["yaw"], 0.0, back=0.7)
        bite = np.abs(xyz[:, 1] - 0.5 * st["side"] * talk) - 0.16 * k["shadow"]  # a head goes past
        out += (front * hard(np.abs(u) - 0.17 * k["iris"]) * hard(-bite) * say)[:, None] * lamp
        # As they close in, the answer comes from the next post along
        u, v, front = project(xyz, st["yaw"] + (QUARTER if closer else np.pi), 0.0, back=0.7)
        out += (front * hard(np.abs(u) - 0.17) * hard(xyz[:, 1] + 1.35 - 2.7 * st["answer"]) * alive)[:, None] * rim

    # A hot filament takes a moment to go dark
    st["glow"] *= np.exp(-step / 0.16)
    np.maximum(st["glow"], out, out=st["glow"])
    rgb += np.minimum(st["glow"], 1) * max(s.light, 0.0)
