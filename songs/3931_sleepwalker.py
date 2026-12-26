"""Walking in his sleep, in the middle of the night. A small figure in a long white nightshirt comes out of the back top
corner holding up one candle, along the roof and head first down the front post, a step to each hand clap, leaving warm
footprints. The candle burns up with the singing. Indigo hills lie behind him and a green river runs along the front. Each
time he reaches it the water rises, he stops with his toes over it and turns round. At the chorus he walks straight on in:
the river fills the cube to the brim, takes his weight, and rings of honey gold spread down through it from every foot. On
the far bank it's nearly morning, so the hills have turned rose, and he goes home by the other side."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The River of Dreams", "artist": "Billy Joel", "bpm": 89.74, "seconds": 247}
SWATCHES = {"shirt": "#fff4e6", "flame": "#ff9a1e", "honey": "#ffb52e", "river": "#0cb862", "deep": "#046a58",
            "indigo": "#3a24d8", "rose": "#e0406c"}
WAYS = ((2, 3, 7, 5), (6, 7, 3, 1))  # from a back top corner to the front, across the roof and down to the water
STEPS = 15  # from the first corner to the river, five to an edge


def setup(cube):
    at = Place(cube)
    ways, spots = [], []
    for way in WAYS:
        w = np.full(cube.n, 99.0, np.float32)
        for k in (0, 2, 1):  # the front rail last, so it owns both its corners
            i, along = cube.route(way[k], way[k + 1])
            w[i] = k + along
        ways.append(w)
        spots.append(cube.corner_xyz[list(way)])
    small = lambda v: np.asarray(v, np.float32)
    return {"hero": Hero("voice", 200, 1100), "score": Score(), "at": at, "ways": ways, "spots": spots,
            "xyz": small(cube.xyz), "up": small(at.up), "x": small(at.x), "z": small(at.z),
            "front": small(np.clip((at.z + 0.15) * 4, 0, 1)), "lane": small(at.lane),
            "step": 0, "way": 1, "pos": 0.0, "goal": 0.0, "wait": 0.0, "prints": [], "rings": [],
            "flow": 0.0, "level": 0.1, "flare": 0.0, "voice": 0.0, "wet": False, "bank": 0, "dawn": 0.0, "full": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    up, x, z = st["up"], st["x"], st["z"]
    alive = min(1.0, 5 * f.energy)
    if f.discontinuity:
        st["prints"], st["rings"], st["dawn"], st["full"] = [], [], 0.0, 0.0
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    wet = s.storm > 0.7 and s.drops > 0 and s.since < 400
    if wet != st["wet"] or s.drop:
        st["wet"], st["step"], st["prints"] = wet, 0, []
        st["bank"] = 1 if s.drops and not wet else 0
        st["pos"] = st["goal"] = 1.0 if wet else 0.0

    # --- a step to each clap, or to every other beat when nobody claps
    st["wait"] += beats
    if st["wait"] > 1.4 and ear.snap or st["wait"] > 1.9 and ear.beat:
        st["wait"], st["flare"] = 0.0, 1.0
        st["step"] += 1
        n = st["step"]
        if wet:  # to and fro along the front, on top of the water
            k = n % 16
            q, st["way"] = 1 + (k if k <= 8 else 16 - k) / 8, 1 if k <= 8 else -1
            st["rings"] = st["rings"][-3:] + [[0.0, q]]
        else:
            k = n % 32
            q, st["way"] = min(k, 15) / 5 if k < 17 else (32 - k) / 5, 1 if k < 17 else -1
        st["prints"] = st["prints"][-8:] + [[0.0, st["goal"]]]
        st["goal"] = min(q, 2.93)
    st["flare"] *= np.exp(-beats / 0.45)
    st["pos"] = ease(st["pos"], st["goal"], 0.10)
    st["voice"] = ease(st["voice"], h.level, 0.12)
    pos, w, spots = st["pos"], st["ways"][st["bank"]], st["spots"][st["bank"]]
    near = float(np.clip((pos - 1.7) / 1.0, 0, 1)) if not wet else 0.0  # how close he is to the river

    def where(q):
        k = min(2, int(q))
        return spots[k] + (spots[k + 1] - spots[k]) * (q - k)

    # --- hills behind, heaving with the bass
    world = alive * (0.12 + 0.88 * s.drive)
    st["dawn"] = ease(st["dawn"], float(s.drops > 0 and not wet), 6)
    hill = c["indigo"] + (c["rose"] - c["indigo"]) * st["dawn"]
    back = 1 - st["front"]
    ridge = 0.36 + 0.16 * np.sin(2.6 * x + 1.9 * z + 0.12 * st["flow"]) + 0.09 * np.sin(5.3 * x - 3.1 * z) + 0.10 * ear.rumble
    under = ridge - up
    if not wet:
        land = np.clip(under * 25, 0, 1) * (0.10 + 0.22 * ear.rumble) + 0.75 * np.clip((0.055 - np.abs(under)) * 40, 0, 1)
        rgb += (land * back * world)[:, None] * hill

    # --- the river: low along the front, rising to meet him, and up to the brim when he walks in
    st["flow"] += beats * (0.35 + 0.5 * ear.rumble + 0.35 * wet)
    st["full"] = ease(st["full"], float(wet), 0.5 if wet else 3.0)
    goal = 0.10 + 0.34 * near + 0.10 * ear.thump * s.drive
    st["level"] = ease(st["level"], goal, 0.35)
    level = st["level"] + (1.02 - st["level"]) * st["full"]
    wave = level + 0.035 * np.sin(5 * x + 3 * z - 2.2 * st["flow"]) - up
    water = np.clip(wave * 16, 0, 1) * np.maximum(st["front"], st["full"])
    current = np.sin(6.283 * (0.62 * (x + 0.6 * z) + 0.8 * up + 0.35 * st["lane"] - st["flow"] * (0.5 + 0.25 * st["lane"])))
    streak = np.clip(current * 5, 0, 1)
    glow = world if not wet else alive
    lift = 0.55 + 0.45 * ear.thump
    rgb += (water * streak * glow * lift * 0.80)[:, None] * c["river"]
    rgb += (water * (1 - streak) * glow * 0.20)[:, None] * c["deep"]
    if not wet:
        crest = np.clip((0.035 - np.abs(wave)) * 50, 0, 1) * st["front"]
        rgb += (crest * world * 0.7)[:, None] * c["shirt"]

    # --- gold spreading down through the water from under each foot
    for ring in st["rings"]:
        ring[0] += beats
        if not wet:
            continue
        far = np.sqrt(np.square(st["xyz"] - where(ring[1]).astype(np.float32)).sum(axis=1))
        gold = np.clip((0.24 - np.abs(far - 0.95 * ring[0])) * 12, 0, 1) * np.clip(1.25 - ring[0] / 3.2, 0, 1) * alive
        rgb *= (1 - 0.9 * gold)[:, None]
        rgb += (gold * 0.95)[:, None] * c["honey"]
    st["rings"] = [r for r in st["rings"] if r[0] < 4]

    # --- footprints, which all warm up again on the clap
    for mark in st["prints"]:
        mark[0] += beats
        shown = np.clip((0.062 - np.abs(w - mark[1])) * 60, 0, 1) * np.exp(-mark[0] / 9) * alive
        rgb += (shown * (0.42 + 0.55 * st["flare"]))[:, None] * c["honey"]
    rgb *= s.light * (1 - 0.55 * ear.lift**2)

    # --- the sleepwalker and his candle, which is the voice
    lit = alive * s.hero_light
    flame = min(2.98, max(0.02, pos + 0.17 * st["way"]))
    far = np.sqrt(np.square(st["xyz"] - where(flame).astype(np.float32)).sum(axis=1))
    halo = np.clip(1 - far / (0.55 + 1.15 * st["voice"]), 0, 1)
    rgb += (halo * (0.25 + 0.75 * st["voice"]) * lit)[:, None] * c["flame"]
    shirt = np.clip((0.125 - np.abs(w - pos)) * 50, 0, 1) * lit
    rgb *= (1 - shirt)[:, None]
    rgb += (shirt * (0.72 + 0.28 * st["flare"]))[:, None] * c["shirt"]
    tip = np.clip((0.045 - np.abs(w - flame)) * 60, 0, 1) * lit
    rgb *= (1 - tip)[:, None]
    rgb += (tip * (0.8 + 0.4 * st["voice"]))[:, None] * c["flame"]
