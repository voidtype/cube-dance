"""A dandelion clock on a thin green stem: a white seed head round the nearest top corner. As the beat builds a
second comes up beside it, then two behind, over grass that ripples on every kick, with poppies in bud.
While the beat runs it is a gale: each kick shoots light up the stems, each snare bursts one clock right across its side of the
cube, the bass opens a red heart in every head, and the parachutes race. Every breath of the voice takes an hour off it and a little parachute drifts away along the frame;
after twelve the clock grows back. At the drop the whole ball goes in one puff, the seeds sweep over the
cube, and where they come down poppies prick up, hard red heads with black hearts on green stems. A gust
leans them, a note makes one flare. At the second drop every corner of the cube opens as one big flower."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Wild Flowers", "artist": "ring noord/Sleepnet/Former", "bpm": 172, "seconds": 323}
SWATCHES = {"seed": "#f4f2e6", "stem": "#2fae2a", "poppy": "#ff1408", "flare": "#ff8a50", "dusk": "#5c0d22"}
HOME = np.array([1.0, 1.0, 1.0], np.float32)
FULL = 0.80  # how far the seed head reaches from its corner


def paint(rgb, tone, much, where):
    """Add an even colour to a list of lights, a channel at a time because that's quicker."""
    for k in range(3):
        rgb[where, k] += tone[k] * much


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        paint(rgb, tone, much[lit].astype(np.float32), lit if where is None else where[lit])


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = (cube.xyz / 1.3).astype(np.float32)
    far = np.linalg.norm(p - HOME, axis=1).astype(np.float32)
    ball = np.flatnonzero(far < FULL * 1.1)
    # Twelve hours: four shells on each of the three edges that meet in the seed head
    way = np.abs(HOME - p[ball]).argmax(1)
    hour = way + 3 * (3 - np.clip((far[ball] / FULL * 4).astype(int), 0, 3))
    # Its three sisters: the same head seen in a mirror, on the other top corners, the front one first
    sisters = []
    for flip in ((-1, 1, 1), (-1, 1, -1), (1, 1, -1)):
        q = p * np.array(flip, np.float32)
        away = np.linalg.norm(q - HOME, axis=1).astype(np.float32)
        them = np.flatnonzero(away < FULL * 1.1)
        shell = np.abs(HOME - q[them]).argmax(1) + 3 * (3 - np.clip((away[them] / FULL * 4).astype(int), 0, 3))
        side = at.post & (q[:, 0] > 0.8) & (q[:, 2] > 0.8)
        edge = q[:, 0] + q[:, 2]
        sisters.append((them, away[them], shell, at.grain[them], np.flatnonzero(side & (edge > edge[side].max() - 0.12))))
    low = np.flatnonzero(p[:, 1] < -0.84)
    # The stem: only the strips on the outer side of the post under it
    post = at.post & (p[:, 0] > 0.8) & (p[:, 2] > 0.8)
    out = p[:, 0] + p[:, 2]
    stem = np.flatnonzero(post & (out > out[post].max() - 0.12))
    # Where poppies come up: heads on the edges, never close together, nearest to the clock first
    heads = []
    for i in rng.permutation(np.flatnonzero(~at.corner)):
        if all(np.linalg.norm(p[i] - q) > 0.66 for q in heads):
            heads.append(p[i])
        if len(heads) == 14:
            break
    heads.sort(key=lambda q: float(np.linalg.norm(q - HOME)))
    beds = []
    for q in heads:
        d = np.linalg.norm(p - q, axis=1).astype(np.float32)
        near = np.flatnonzero(d < 0.60)
        upright = abs(q[0]) > 0.8 and abs(q[2]) > 0.8
        under = np.flatnonzero(at.post & (np.hypot(p[:, 0] - q[0], p[:, 2] - q[2]) < 0.10) & (p[:, 1] < q[1] - 0.1)) if upright else None
        beds.append((near, p[near] - q, under, q))
    corners = [(np.flatnonzero(g < 0.75), g[g < 0.75]) for g in
               (np.linalg.norm(p - c / 1.3, axis=1).astype(np.float32) for c in cube.corner_xyz[[7, 1, 2, 4, 3, 5, 6, 0]])]
    tops = [far] + [np.linalg.norm(p - np.array(v, np.float32), axis=1).astype(np.float32) for v in ((-1, 1, 1), (1, 1, -1), (-1, 1, -1))]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "p": p, "far": far,
            "ball": ball, "hour": hour, "speck": at.grain[ball], "stem": stem, "leaf": np.flatnonzero(np.linalg.norm(p - (1, -1, 1), axis=1) < 0.3),
            "beds": beds, "corners": corners, "rng": rng,
            "sisters": sisters, "risen": np.zeros(3), "low": low, "blade": at.grain[low], "kick": 9.0, "bursts": [], "from": 0, "bass": 0.0,
            "posts": np.flatnonzero(at.post), "tall": (p[at.post, 1] + 1) / 2,
            "tops": tops, "hearts": [(np.flatnonzero(d < 0.66), d[d < 0.66]) for d in tops],
            "sway": p[low, 0] * 5 + p[low, 2] * 3.4,
            "clock": np.zeros(12), "gone": 0, "grow": 1.0, "breath": 9.0, "seeds": [], "puff": 99.0,
            "up": np.zeros(len(beds)), "want": 0, "flare": np.zeros(len(beds)), "next": 0, "wind": 0.0, "bloom": np.zeros(8), "open": 0}


def let_go(st, corner, along, pace):
    """Send a parachute off along an edge. It turns at each corner it comes to."""
    st["seeds"] = st["seeds"][-9:] + [[corner, int(st["rng"].integers(3)), along, pace, 0.0]]


def render(f, rgb):
    st, c, dt, p = f.state, f.colour, f.dt, f.state["p"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["seeds"], st["puff"], st["want"], st["open"] = [], 99.0, 0, 0
        st["up"][:], st["bloom"][:], st["clock"][:] = 0, 0, 0
        st["gone"], st["grow"] = 0, 1.0
    alive, storm = min(1.0, 3 * f.energy), s.storm
    raging = storm > 0.55
    st["breath"] += beats
    st["wind"] += beats
    many = len(st["beds"])
    act = s.scene % 4
    second = s.drops >= 2

    # --- the drop: the whole clock goes at once ---------------------------------------------------
    if s.drop:
        st["puff"], st["want"], st["open"] = 0.0, 0, 0
        st["clock"][:], st["gone"], st["grow"] = 0, 12, 0.0
        for k in range(8):
            let_go(st, 7, 0.1 * k, 0.16 + 0.03 * k)
    st["puff"] += beats
    st["clock"] += (0 - st["clock"]) * (1 - np.exp(-beats / 0.35)) * (np.arange(12) < st["gone"])

    # --- the clock, whenever there's no storm ----------------------------------------------------
    if not raging and st["gone"] >= 12 and st["breath"] > 4:
        st["gone"], st["grow"] = 0, 0.0
    if st["gone"] < 12:
        st["grow"] = min(1.0, st["grow"] + beats / 6)
        whole = np.arange(12) >= st["gone"]
        shown = np.clip(st["grow"] * 5 - 1 - (11 - np.arange(12)) // 3, 0, 1)  # grows from the heart out
        st["clock"][whole] = shown[whole]
        if h.note and st["breath"] > 1.4 and st["grow"] >= 1 and not raging:
            k = st["gone"]
            st["gone"], st["breath"] = k + 1, 0.0
            let_go(st, 7, 0.12 + 0.1 * (3 - k // 3), 0.10)
    calm = 1 - storm
    if calm > 0.02:
        r = st["far"][st["ball"]]
        tuft = np.where(np.abs(r / FULL * 4 % 1.0 - 0.75) < 0.22, 1.0, 0.30 * (st["speck"] > 0.55))  # a fluffy rim to each shell
        light = st["clock"][st["hour"]] * tuft * (r < FULL)
        glow = min(1.0, 0.55 + 0.30 * h.level + 0.45 * ear.thump * s.drive) * alive * calm
        add(rgb, c["seed"], light * glow, st["ball"])
        ready = np.array([s.opened >= 8, s.opened >= 24, s.opened >= 24], float)
        st["risen"] += (ready - st["risen"]) * (1 - np.exp(-beats / 3))
        for risen, (them, away, shell, speck, stem) in zip(st["risen"], st["sisters"]):
            if risen > 0.02:
                tuft = np.where(np.abs(away / FULL * 4 % 1.0 - 0.75) < 0.22, 1.0, 0.30 * (speck > 0.55))
                add(rgb, c["seed"], st["clock"][shell] * tuft * (away < FULL * risen) * glow * 0.85, them)
                rgb[stem] += c["stem"] * (0.5 * alive * calm * np.clip((risen * 2 - 1 - p[stem, 1]) * 6, 0, 1))[:, None]
    stalk = max(calm, 0.6) * alive
    rgb[st["stem"]] += c["stem"] * (0.60 * stalk)
    rgb[st["leaf"]] += c["stem"] * (0.35 * stalk)

    # --- the grass: blades along the floor beams, a ripple of wind through them, up on every kick -------
    blades = np.clip(2.2 * np.sin(st["sway"] * 5.5 + 5 * st["blade"]), 0, 1)
    ripple = 0.5 + 0.5 * np.sin(st["sway"] - np.pi / 2 * st["wind"])
    grown = min(1.0, 0.25 + s.opened / 24)
    add(rgb, c["stem"], blades * (0.20 + ripple * (0.25 + 0.75 * ear.thump * s.drive)) * grown * alive, st["low"])

    # --- poppies ---------------------------------------------------------------------------------
    if raging and ear.beat:
        if s.since < 2:
            st["want"] = 4
        elif s.since < 40:
            st["want"] = min(many, st["want"] + 1)
        if second:
            st["open"] = min(8, st["open"] + 1) if s.since < 32 or act % 2 == 0 else 2 + ear.beats // 4 % 7
    if not raging:
        st["open"] = 0
        # In bud before the drop: one more every four bars while the beat plays
        st["want"] = 0 if s.calm > 4 else min(8, max(0, s.opened - 16) // 8)
    big = second and act % 2 == 0
    keep = many if not big else 6
    goal = (np.arange(many) < min(st["want"], keep)).astype(float)
    st["up"] += (goal - st["up"]) * (1 - np.exp(-beats / np.where(goal > st["up"], 0.18, 2.0)))
    st["flare"] *= np.exp(-beats / 0.7)
    if h.note and raging and st["want"]:
        st["next"] = (st["next"] + 5) % max(1, st["want"])
        st["flare"][st["next"]] = 1.0
    gust = act == 1 or act == 3
    for k, (near, off, under, q) in enumerate(st["beds"]):
        up = st["up"][k]
        if up < 0.02:
            continue
        lean = 0.16 * np.sin(np.pi / 4 * st["wind"] - 1.6 * (q[0] + q[2])) if gust else 0.0
        d = np.sqrt(np.square(off[:, 0] - lean) + np.square(off[:, 1]) + np.square(off[:, 2] - lean))
        size = up * (0.32 if raging else 0.20) * (1 + 0.25 * ear.thump + 0.35 * st["flare"][k])
        head = np.clip((size - d) * 22, 0, 1) * np.clip((d - 0.05) * 40, 0, 1)
        power = 0.80
        if act == 3:  # clouds over the field: only a strip of it is in the sun
            power = 0.35 + 0.65 * (np.sin(np.pi / 8 * st["wind"] - 2.2 * q[0]) > 0)
        elif act == 2:
            power = 0.55 + 0.45 * ear.thump
        add(rgb, c["poppy"], head * 1.15 * power * max(storm, 0.6) * (1 - 0.5 * st["flare"][k]), near)
        add(rgb, c["flare"], head * st["flare"][k] * s.hero_light, near)
        if under is not None:
            rgb[under] += c["stem"] * (0.38 * up * max(storm, 0.6) * (p[under, 1] < -1 + (q[1] + 0.85) * up))[:, None]
    # Second time: eight great flowers, one in every corner
    goal = (np.arange(8) < st["open"]) * float(big or second and s.since < 3)
    st["bloom"] += (goal - st["bloom"]) * (1 - np.exp(-beats / np.where(goal > st["bloom"], 0.22, 1.5)))
    for k, (near, g) in enumerate(st["corners"]):
        b = st["bloom"][k]
        if b > 0.02:
            size = b * (0.52 + 0.08 * ear.thump + 0.10 * h.level)
            add(rgb, c["poppy"], np.clip((size - g) * 16, 0, 1) * np.clip((g - 0.13) * 30, 0, 1) * 0.9 * storm, near)
            ring = np.clip((0.045 - np.abs(g - size + 0.03)) * 40, 0, 1)  # the petals' edge
            add(rgb, c["flare"], ring * b * storm * (0.3 + 0.7 * h.shine), near)

    # --- the gale: everything here is as strong as the beat, before the chorus as well as in it -----
    go = s.drive * alive
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.12)))
    if st["kick"] < 1.2 and go > 0.1:  # sap: a bolt up all four stems on the kick
        gap = 2.2 * st["kick"] - st["tall"]
        bolt = np.clip(gap * 14, 0, 1) * np.clip(1 - gap / 0.45, 0, 1)
        add(rgb, c["stem"] * 0.8 + 0.25, bolt * go, st["posts"])
    if go > 0.1:  # a red heart in every head, as wide as the bass is loud
        for near, far in st["hearts"]:
            add(rgb, c["poppy"], np.clip((0.12 + 0.50 * st["bass"] - far) * 14, 0, 1) * (0.35 + 0.65 * st["bass"]) * go, near)
    if ear.snap and go > 0.3:
        st["from"] = (st["from"] + 1) % 4
        st["bursts"] = st["bursts"][-2:] + [[st["from"], 0.0]]
        let_go(st, (7, 3, 6, 2)[st["from"]], 0.3, 0.2)
    for one in st["bursts"]:
        one[1] += beats
        behind = 0.35 + 1.5 * one[1] - st["tops"][one[0]]
        shell = np.clip(behind * 12, 0, 1) * np.clip(1 - behind / 0.55, 0, 1)
        add(rgb, c["seed"], shell * (0.35 + 0.65 * (st["at"].grain > 0.45)) * np.clip(1.6 - one[1], 0, 1) * go)
    st["bursts"] = [one for one in st["bursts"] if one[1] < 1.6]

    # --- the puff: a shell of seeds going right across the cube -------------------------------------
    if st["puff"] < 4:
        behind = 0.45 + 1.05 * st["puff"] - st["far"]
        shell = np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.75, 0, 1)
        add(rgb, c["seed"], shell * (0.25 + 0.75 * (st["at"].grain > 0.4)) * np.clip(4 - st["puff"], 0, 1))
    elif second and act == 3 and raging:  # and later small puffs, one a bar, out of the middle of the floor
        behind = (st["wind"] % 4) * 0.75 - np.hypot(p[:, 0], p[:, 2]) - 0.5 * (1 + p[:, 1])
        add(rgb, c["seed"], np.clip(behind * 14, 0, 1) * np.clip(1 - behind / 0.3, 0, 1) * (st["at"].grain > 0.5) * 0.7 * storm)
    if s.calm > 4 and s.drops:  # the field at dusk
        add(rgb, c["dusk"], (p[:, 1] < -0.92) * (0.30 * calm * alive))

    rgb *= s.light

    # --- parachutes ----------------------------------------------------------------------------------
    for one in st["seeds"]:
        one[4] += beats
        one[2] += beats * one[3] * (1 + 2.5 * s.drive) * (1 + 0.5 * np.sin(np.pi / 2 * one[4])) * (1.6 if gust and raging else 1)
        if one[2] >= 1:
            one[0] ^= (4, 2, 1)[one[1]]
            one[1], one[2] = (one[1] + int(st["rng"].integers(1, 3))) % 3, one[2] - 1
        spot, along = f.cube.route(one[0], one[0] ^ (4, 2, 1)[one[1]])
        gap = along - one[2]
        fluff = np.clip((0.055 - np.abs(gap)) * 60, 0, 1)
        thread = np.clip(1 + gap / 0.20, 0, 1) * (gap < -0.055) * 0.22
        fade = np.clip((14 - one[4]) / 3, 0, 1) * max(alive, 0.2) * s.hero_light * (1.0 if not raging else 0.7)
        add(rgb, c["seed"], (fluff + thread) * fade, spot)
    st["seeds"] = [one for one in st["seeds"] if one[4] < 14]
