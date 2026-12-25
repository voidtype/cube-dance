"""A search party in fog, asking everybody the same question: are you the one?

Torch beams hunt over the frame, but a beam is only its hard yellow rim with nothing inside, two bright
brackets round an empty stretch of truss. Someone is walking the cube in the dark. They can't be seen
until a rim closes round them, and then they're violet, the only solid thing here.
Intro: one searcher with a torch in each hand, then two, then three, jerking to a new spot on each hook note, with a find now and then.
Breakdown: the party gives up. One torch lies turning in the fog and the figure stands and breathes alone.
First drop: found. Torchlight floods half the frame around the figure, then closes on them like an iris, one hard
step a beat, and they bolt with the torches after them. From then on the figure can't hide: in the verses every
sung note leaves a lilac footprint on the steel, and the torches hunt along the trail.
Second drop: everyone is the one. Five violet figures burst out at once, gold where they overlap, and march in canon.
Third drop: the figure takes the torch. A violet lighthouse swings round and the searchers show gold only when it catches them. Then
they answer with a gold beam turning the other way, and where the two cross the steel goes lilac.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "01 Are You The One_ (Club Mix)", "artist": "", "bpm": 132.97, "seconds": 281}
SWATCHES = {"torch": "#ffd070", "fog": "#4a7a68", "figure": "#8a10ff", "eyes": "#d9a0ff"}
KNOBS = {"beam": Knob(1.0, 0.5, 1.6), "fog": Knob(1.0, 0, 2)}
PADS = {"found": Pad("hold", "figure"), "lost": Pad("fire", "torch")}

PARTY = 5
STEPS = (0.46, 0.32, 0.20, 0.11)  # share of the lights inside the iris, beat by beat after a drop
PRINTS = 9
# Where the torches are held, by scene: inside low, inside high, and scattered
STANDS = 0.55 * np.array([
    [[0, -1, 0], [1, -1, 1], [-1, -1, -1], [-1, -1, 1], [1, -1, -1]],
    [[0, 1.4, 0], [1, 1, -1], [-1, 1, 1], [1, 1, 1], [-1, 1, -1]],
    [[1, -1, 0], [-1, 1, 0], [0, -1, 1], [0, 1, -1], [0, 0, 0]]], np.float32)


def setup(cube):
    low = np.argsort(cube.xyz[:, 1])  # the lights from the ground up, to find a footprint quickly
    return {"low": low, "high": np.asarray(cube.xyz[low, 1]), "hero": Hero("voice", 450, 1500), "score": Score(), "xyz": np.asarray(cube.xyz, np.float32),
            "people": Walkers(cube, PARTY), "hunt": Walkers(cube, PARTY), "rng": cube.rng,
            "aim": np.zeros((PARTY, 3), np.float32), "stand": STANDS[0].copy(), "turn": 0, "flash": np.zeros(PARTY),
            "grain": (cube.rng.random(cube.n) * 6.283).astype(np.float32), "clock": 0.0, "iris": 9.0,
            "count": np.array([1.0, 0, 0, 0, 0]), "swing": 0.0, "again": 0,
            "prints": np.full((PRINTS, 3), 9.0, np.float32), "age": np.full(PRINTS, 99.0), "print": 0, "lone": 0.0, "trail": np.zeros(cube.n, np.float32)}


def beam(xyz, stand, aim, spread):
    """Metres from every light to the side of a torch beam, negative inside it."""
    way = aim - stand
    way = way / (np.linalg.norm(way) + 1e-6)
    v = xyz - stand
    ahead = v @ way.astype(np.float32)
    off = np.sqrt(np.maximum(np.einsum("ij,ij->i", v, v) - ahead * ahead, 0))
    return np.where(ahead > 0, off - spread * ahead, 9.0)


def person(xyz, at, stride, tall=0.75):
    """Someone upright, and the two feet that open and close as they walk."""
    v = np.abs(xyz - at.astype(np.float32))
    flat = np.hypot(v[:, 0], v[:, 2])
    body = np.hypot(flat, np.maximum(v[:, 1] - tall, 0)) < 0.42
    feet = (np.abs(flat - 0.5 - 0.32 * stride) < 0.09) & (v[:, 1] < 0.3)
    return body, feet


def closest(d, share):
    """The nearest lights to a shape, always the same share of the cube, with a hard edge."""
    k = int(share * len(d))
    return d < np.partition(d, k)[k]


def gap(xyz, at):
    v = xyz - np.asarray(at, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", v, v))


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    st["clock"] += beats
    st["iris"] += beats
    st["flash"] *= np.exp(-beats / 0.5)
    phase = float(f.audio.beat or 0) % 1
    people, hunt = st["people"], st["hunt"]
    if f.discontinuity:
        st["flash"][:] = 0
        st["iris"] = 9.0
        st["trail"][:] = 0
        st["age"][:] = 99
        st["again"] = 0
    if s.drop or f.pad["lost"].pressed:
        st["iris"], st["again"] = 0.0, 0
        st["trail"][:] = 0
        st["age"][:] = 99

    lone = 1.0 if s.calm > 6 else 0.0
    st["lone"] += (lone - st["lone"]) * (1 - np.exp(-beats / 2))
    lone = st["lone"]
    chase = s.storm > 0.55 and s.drops > 0
    act = (s.drops - 1) % 3 if chase else -1  # flee, everyone, revenge

    # Every sixteen beats of a chorus it happens again, smaller
    if chase and s.since < 900 and int(s.since // 16) > st["again"]:
        st["again"] = int(s.since // 16)
        if st["iris"] >= len(STEPS):  # never cut short one that's already closing
            st["iris"] = 1.0
    shut = int(st["iris"]) if st["iris"] < len(STEPS) else -1

    # Everybody walks: a lunge on the beat, then still. The canon makes each a little later.
    step = (phase - 0.14 * np.arange(PARTY) * (act == 1)) % 1
    lunge = 3 * np.exp(-3 * step) / 0.95
    pace = (0.5 if act == 0 else 0.25 if act == 1 else 0.125) * (1 - 0.92 * lone)
    people.move(beats * pace * lunge)
    hunt.move(beats * 0.07 * (1 - 0.5 * lone) * np.ones(PARTY))

    # Each hook note sends the next torch somewhere else
    many = 1 if s.opened < 32 else 2 if s.opened < 64 else 3
    if chase:
        many = PARTY
    st["age"] += beats
    if h.note and s.light > 0.5:
        if s.drops and not chase:  # a footprint for each note, on the steel where the figure is
            k = st["print"] = (st["print"] + 1) % PRINTS
            st["prints"][k], st["age"][k] = people.at[(s.drops > 1) * (k % 2)], 0.0
        i = st["turn"] = (st["turn"] + 1) % many
        st["flash"][i] = 1.0
        if act < 0 and lone < 0.5:
            hunt.start[i] = st["rng"].integers(0, 8)
            hunt.along[i] = st["rng"].random()
    on = np.arange(PARTY) < many
    st["count"] += (on * (1 - lone * (np.arange(PARTY) > 0)) - st["count"]) * (1 - np.exp(-beats / 0.4))

    # Where they point. While searching, one of them gets lucky for the end of each two bars.
    goal = hunt.at.copy()
    who = np.zeros(PARTY, int)
    lucky = int(st["clock"] // 8) % many
    if act == 0 or f.pad["found"].held:
        goal[:] = people.at[0]
        if s.scene % 2:  # they split up: two of them are sure it's the one on the far side
            who[3:] = 1
            goal[3:] = -people.at[0]
    elif act == 1:
        who = np.arange(PARTY)
        goal = people.at.copy()
    elif st["clock"] % 8 > 5 and lone < 0.5:
        goal[lucky] = people.at[0]
    quick = 1 - np.exp(-beats / np.array([0.16, 0.24, 0.32, 0.42, 0.55]) / (1 + 5 * lone))
    st["aim"] += (goal - st["aim"]) * quick[:, None]
    st["stand"] += (STANDS[s.scene % 3] - st["stand"]) * (1 - np.exp(-beats / 0.5))

    bright = np.zeros(len(xyz), np.float32)
    violet = np.zeros(len(xyz), np.float32)
    eyes = np.zeros(len(xyz), np.float32)
    fog = np.zeros(len(xyz), np.float32)
    kick = ear.thump * s.drive

    if act == 2:
        # The figure has the torch: a wide violet beam that swings a quarter turn on every other beat
        st["swing"] += beats * 0.25 * np.pi * 3 * np.exp(-3 * phase) / 0.95
        a = st["swing"]
        tip = np.array([np.cos(a), 0.75 * np.sin(a * 0.31), np.sin(a)], np.float32)
        spread = float(0.42 * f.knob["beam"])
        d = np.minimum(beam(xyz, -0.3 * tip, tip, spread), beam(xyz, 0.3 * tip, -tip, spread))  # like a lighthouse
        other = np.zeros(len(xyz), bool)
        lit = d < 0 if shut < 0 else closest(d, STEPS[shut])
        violet += lit * (0.7 + 0.3 * kick)
        if shut >= 0:
            eyes += lit * max(0.5 - 0.2 * shut, 0)
        elif s.scene % 2:  # the searchers' answer, turning the other way
            back = np.array([np.cos(a + 0.8), -tip[1], -np.sin(a + 0.8)], np.float32)
            other = np.minimum(beam(xyz, -0.3 * back, back, spread), beam(xyz, 0.3 * back, -back, spread)) < 0
            both = other & lit
            bright += (other & ~lit) * (0.45 + 0.2 * kick + 0.35 * h.level)
            eyes += both * 1.0
        for i in range(PARTY):  # searchers, unlit until it's their turn to be found
            body, feet = person(xyz, people.at[i], 1 - step[i], 0.4)
            seen = (body | feet)
            violet[seen] = 0
            eyes[seen] = 0
            bright[seen] = 1.0 * (lit | other)[seen]
    else:
        spread = float((0.44 if act < 0 else 0.5 if act == 0 else 0.4) * f.knob["beam"] + 0.03 * kick)
        bodies = {}
        for i in np.flatnonzero(st["count"] > 0.03) if shut < 0 else ():
            d = beam(xyz, st["stand"][i], st["aim"][i], spread)
            if i == 0 and act < 0:  # the first searcher holds a torch in each hand, back to back
                d = np.minimum(d, beam(xyz, -st["stand"][i], -st["aim"][i], spread))
            lit = d < 0
            power = float(st["count"][i])
            rim = np.abs(d) < (0.085 if act < 0 else 0.11)
            level = float(0.5 + 0.3 * kick + 0.6 * st["flash"][i])
            bright = np.maximum(bright, rim * power * level * (1 - 0.45 * lone))
            fog = np.maximum(fog, lit * power)
            j = who[i]
            if j not in bodies:
                bodies[j] = person(xyz, -people.at[0] if act == 0 and j else people.at[j], 1 - step[j])
            body, feet = bodies[j]
            violet = np.maximum(violet, (body & lit) * power)
            eyes = np.maximum(eyes, (feet & lit) * power)
        if shut >= 0:
            power = 1.0 - 0.13 * shut
            bright[:], fog[:] = 0, 0
            if act == 1:  # five at once, and gold where two of them are the same place
                d = np.stack([gap(xyz, at) for at in people.at])
                near = d.min(axis=0)
                lit = closest(near, STEPS[shut])
                reach = float(near[lit].max(initial=0))
                shared = (d < reach).sum(axis=0) > 1
                violet = (lit & ~shared) * power
                eyes = violet * max(0.6 - 0.2 * shut, 0)
                bright = (lit & shared) * power
            else:  # torchlight, with a dark gap round the one it closes on
                body, feet = person(xyz, people.at[0], 1 - step[0])
                d = gap(xyz, people.at[0])
                violet, eyes = body * 1.0, feet * 1.0
                bright = (closest(d, STEPS[shut]) & (d > 0.62) & ~body & ~feet) * power
        found = violet > 0.05
        bright[found] = 0  # nothing yellow on the one they were looking for
        # Running leaves violet on the steel behind them
        st["trail"] = np.maximum(st["trail"] * np.exp(-beats / (0.8 if act == 1 else 1.6)), violet * (act >= 0))
        violet = np.maximum(violet, st["trail"] * 0.6 * (bright < 0.4))
        if lone > 0.02:  # alone, taller with the voice
            body, _ = person(xyz, people.at[0], 0, 0.7 + 0.9 * h.level)
            violet = np.maximum(violet, body * lone * (0.3 + 0.7 * h.level))
        if s.drops and not chase and shut < 0:
            for at, age in zip(st["prints"], st["age"]):
                if age < 14:
                    dot = st["low"][np.searchsorted(st["high"], at[1] - 0.3):np.searchsorted(st["high"], at[1] + 0.3)]
                    dot = dot[gap(xyz[dot], at) < (0.30 if age < 0.5 else 0.2)]
                    eyes[dot] = np.maximum(eyes[dot], 1.0 if age < 1 else 0.75 - 0.045 * age)
                    bright[dot] = 0
        murk = np.sin(st["grain"] + st["clock"] * 0.7) > 0.6
        fog = fog * murk * ~found * (0.35 + 0.25 * lone) * f.knob["fog"]

    rgb += bright[:, None] * c["torch"] + fog[:, None] * c["fog"]
    rgb *= s.light
    glow = (0.7 + 0.3 * max(h.level, kick)) * s.hero_light
    rgb += (violet[:, None] * c["figure"] + 0.9 * eyes[:, None] * c["eyes"]) * glow
    np.clip(rgb, 0, 1, out=rgb)
