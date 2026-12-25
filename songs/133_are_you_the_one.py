"""A search party in fog, asking everybody the same question: are you the one?

Torch beams hunt over the frame, but a beam is only its hard yellow rim with nothing inside, two bright
brackets round an empty stretch of truss. Someone is walking the cube in the dark. They can't be seen
until a rim closes round them, and then they're violet, the only solid thing here.
Intro: one searcher with a torch in each hand, then two, then three, jerking to a new spot on each hook note, with a find now and then.
Breakdown: the party gives up. One torch lies turning in the fog and the figure stands and breathes alone.
First drop: every beam slams shut round the figure, who bolts, a stride a beat, with the torches after them.
Second drop: everyone is the one. Each torch has caught a different violet figure and they march in canon.
Third drop: the figure takes the torch. A violet lighthouse swings round, and the searchers are caught in it.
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
# Where the torches are held, by scene: inside low, inside high, and scattered
STANDS = 0.55 * np.array([
    [[0, -1, 0], [1, -1, 1], [-1, -1, -1], [-1, -1, 1], [1, -1, -1]],
    [[0, 1.4, 0], [1, 1, -1], [-1, 1, 1], [1, 1, 1], [-1, 1, -1]],
    [[1, -1, 0], [-1, 1, 0], [0, -1, 1], [0, 1, -1], [0, 0, 0]]], np.float32)


def setup(cube):
    return {"hero": Hero("voice", 450, 1500), "score": Score(), "xyz": np.asarray(cube.xyz, np.float32),
            "people": Walkers(cube, PARTY), "hunt": Walkers(cube, PARTY), "rng": cube.rng,
            "aim": np.zeros((PARTY, 3), np.float32), "stand": STANDS[0].copy(), "turn": 0, "flash": np.zeros(PARTY),
            "grain": (cube.rng.random(cube.n) * 6.283).astype(np.float32), "clock": 0.0, "iris": 9.0,
            "count": np.array([1.0, 0, 0, 0, 0]), "swing": 0.0, "lone": 0.0, "trail": np.zeros(cube.n, np.float32)}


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
    if s.drop or f.pad["lost"].pressed:
        st["iris"] = 0.0

    lone = 1.0 if s.calm > 6 else 0.0
    st["lone"] += (lone - st["lone"]) * (1 - np.exp(-beats / 2))
    lone = st["lone"]
    chase = s.storm > 0.55 and s.drops > 0
    act = (s.drops - 1) % 3 if chase else -1  # flee, everyone, revenge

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
    if h.note and s.light > 0.5:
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
    slam = float(np.exp(-st["iris"] / 0.45))
    kick = ear.thump * s.drive

    if act == 2:
        # The figure has the torch: a wide violet beam that swings a quarter turn on every other beat
        st["swing"] += beats * 0.25 * np.pi * 3 * np.exp(-3 * phase) / 0.95
        a = st["swing"]
        tip = np.array([np.cos(a), 0.75 * np.sin(a * 0.31), np.sin(a)], np.float32)
        spread = float(0.42 * f.knob["beam"] + 0.7 * slam)
        d = np.minimum(beam(xyz, -0.3 * tip, tip, spread), beam(xyz, 0.3 * tip, -tip, spread))  # like a lighthouse
        lit = d < 0
        violet += lit * (0.7 + 0.3 * kick) + (np.abs(d) < 0.09) * 0.6
        for i in range(PARTY):  # searchers, unlit until it's their turn to be found
            body, feet = person(xyz, people.at[i], 1 - step[i], 0.4)
            seen = (body | feet)
            violet[seen] = 0
            bright += seen * (lit * 1.0 + ~lit * 0.10)
    else:
        spread = float((0.44 if act < 0 else 0.5 if act == 0 else 0.4) * f.knob["beam"] + 0.75 * slam + 0.03 * kick)
        bodies = {}
        for i in np.flatnonzero(st["count"] > 0.03):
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
        found = violet > 0.05
        bright[found] = 0  # nothing yellow on the one they were looking for
        # Running leaves violet on the steel behind them
        st["trail"] = np.maximum(st["trail"] * np.exp(-beats / 1.6), violet * (act >= 0))
        violet = np.maximum(violet, st["trail"] * 0.6)
        if lone > 0.02:  # alone, taller with the voice
            body, _ = person(xyz, people.at[0], 0, 0.7 + 0.9 * h.level)
            violet = np.maximum(violet, body * lone * (0.3 + 0.7 * h.level))
        murk = np.sin(st["grain"] + st["clock"] * 0.7) > 0.6
        fog = fog * murk * ~found * (0.35 + 0.25 * lone) * f.knob["fog"]

    rgb += bright[:, None] * c["torch"] + fog[:, None] * c["fog"]
    rgb *= s.light
    glow = (0.7 + 0.3 * max(h.level, kick)) * s.hero_light
    rgb += (violet[:, None] * c["figure"] + 0.9 * eyes[:, None] * c["eyes"]) * glow
    np.clip(rgb, 0, 1, out=rgb)
