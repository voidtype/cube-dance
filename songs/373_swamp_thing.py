"""A swamp with a flat, scummy waterline part way up the posts. Something dark glides round under
it: the line heaves up post by post as the hump goes by, and two pale eyes open on the floor
beneath it whenever the bass growls. At the drop it stands up. Water falls off it in hard sheets,
dripping olive weed hangs from the roof and the eyes glare out along the top rail. Then it wades,
goes back under and hunts, or throws vines round the frame. The second time there are two of them,
grown over with foxfire. All the while the drums play the swamp boils: each kick heaves a surge of mud from
the middle of the floor up the posts, each snare lashes a wet vine right round the roof, weed swinging off it,
and the bass opens the ribs of the thing on every post.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Swamp Thing (Extended Mix)", "artist": "Trex", "bpm": 175.0, "seconds": 286}
SWATCHES = {"weed": "#47650a", "bog": "#0b7a4c", "scum": "#b7d422", "peat": "#4a2c08", "eye": "#fff2a8",
            "foam": "#dcecc0", "foxfire": "#22f0a0"}
ROUND = (0, 1, 5, 4)  # floor corners in order, going round
FEET = (5, 0, 4, 1)   # the order it puts its feet down


def setup(cube):
    g = Place(cube)
    x, z = g.x, g.z
    front = np.abs(z) >= np.abs(x)
    u = np.where(front, np.where(z > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                 np.where(x > 0, 1 + (1 - z) / 2, 3 + (z + 1) / 2)) % 4
    # Each upright line of lights is one strand of weed
    key = np.round(cube.xyz[:, 0] * 25).astype(int) * 1000 + np.round(cube.xyz[:, 2] * 25).astype(int)
    _, strand = np.unique(key, return_inverse=True)
    strand = strand.ravel()
    size = cube.rng.random(strand.max() + 1).astype(np.float32)[strand]
    upright = g.post | g.corner
    floor = (g.y < -0.86) & ~g.post
    roof = (g.y > 0.86) & ~g.post
    feet = np.stack([np.abs(cube.xyz[:, 0] - cube.corner_xyz[c][0]) + np.abs(cube.xyz[:, 2] - cube.corner_xyz[c][2])
                     for c in FEET], 1).astype(np.float32)
    clump = (0.5 + 0.5 * np.sin(9 * g.up + 23 * size) * np.sin(31 * size + 17 * u)).astype(np.float32)
    part = (u % 1).astype(np.float32)
    mid = 2 * np.abs(part - 0.5)  # 0 in the middle of a side, 1 at a post
    # The way a surge goes: out along the floor, up the posts, in along the roof
    climb = np.where(g.up < 0.1, mid, np.where(g.up > 0.9, 4 - mid, 1 + 2 * g.up)).astype(np.float32)
    ribs = np.flatnonzero(upright & (np.sin(g.up * 75 + 4 * mid) > -0.35))
    whip = np.flatnonzero(g.up > 0.48)  # as far down as a lashed strand can swing
    return {"hero": Hero("bass"), "climb": climb, "whip": whip, "whip_u": u[whip].astype(np.float32),
            "droop": (g.up[whip] > 0.90 - 0.42 * size[whip]).astype(np.float32), "crowd": np.where(g.z > 0, 1.0, 0.6).astype(np.float32),
            "ribs": ribs, "rib_y": np.abs(g.up[ribs] - 0.5).astype(np.float32), "surges": [], "lashes": [], "lash": 0, "growl": 0.0, "score": Score(), "at": g, "u": u.astype(np.float32), "size": size, "part": (u % 1).astype(np.float32), "y": g.up.astype(np.float32),
            "upright": upright.astype(np.float32), "floor": floor.astype(np.float32), "roof": roof.astype(np.float32),
            "feet": feet, "clump": clump, "swim": 0.4, "pace": 0.0, "look": 0.5, "face": 0.5, "level": 0.30, "stand": 0.0, "drip": 0.0,
            "open": 0.0, "step": [9.0] * 4, "vines": [], "heave": 0.0, "last": 0}


def ring_gap(u, at):
    d = np.abs(u - float(at % 4))
    return np.minimum(d, 4 - d)


def render(f, rgb):
    st, c = f.state, f.colour
    h, u, y = st["hero"], st["u"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, float(f.dt / s.span)
    level_, thump, drive = float(h.level), float(ear.thump), float(s.drive)
    if f.discontinuity:
        st["vines"].clear()
        st["surges"], st["lashes"] = [], []
        st.update(stand=0.0, step=[9.0] * 4, level=0.30)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, over):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / over)))
        return st[name]

    def add(tone, amount):
        lit = np.flatnonzero(amount > 0.004)
        amount = amount[lit].astype(np.float32)
        for k in range(3):
            rgb[lit, k] += tone[k] * amount

    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus" and s.drops and f.energy > 0.3)
    storm = s.storm > 0.6 or s.since < 24 or chorus
    if chorus:
        drive = max(drive, 0.8)
    twin = s.drops >= 2
    scene = (((2, 0, 3, 1) if twin else (0, 1, 2, 3))[s.scene % 4]) if storm else -1
    if s.since < 8:
        scene = 0  # whatever comes later, it always gets up first
    under = scene in (-1, 2)
    if s.drop:
        st["stand"] = 1.0
    ease("stand", 0.0 if under else 1.0, 0.7)
    stand = st["stand"]
    weed = c["bog"] if twin else c["weed"]
    ease("heave", level_, 0.15)
    ease("open", (0.35 + 0.65 * level_) if h.on else 0.0, 0.10 if h.on else 0.5)

    # --- the water -----------------------------------------------------------------
    st["swim"] = (st["swim"] + beats * (0.5 if scene == 2 else 0.125 + 0.10 * drive)) % 4
    calm_level = 0.24 + 0.08 * (drive < 0.5) + 0.22 * float(ear.lift) * (drive < 0.5)
    level = ease("level", 0.58 if scene == 2 else 0.05 if stand > 0.5 else calm_level, 1.5)
    if scene == -1:  # while it waits it paces up and down in front of the crowd
        st["pace"] += beats * (0.22 + 0.10 * drive)
        there = 0.5 + 0.66 * np.sin(st["pace"])
        st["swim"] = float((st["swim"] + ((there - st["swim"] + 2) % 4 - 2) * (1 - np.exp(-beats / 1.5))) % 4)
    gap = ring_gap(u, st["swim"])
    if twin:
        gap = np.minimum(gap, ring_gap(u, st["swim"] + 2))
    hump = np.clip(1.15 - gap / 0.62, 0, 1)
    hump = hump * hump * (3 - 2 * hump)
    wake = np.sin(gap * 14 - 5) * np.clip(1.5 - gap, 0, 1) * (gap > 0.6)
    tall = (0.30 + 0.22 * st["heave"] + 0.10 * (scene == 2) + 0.16 * (scene == -1)) * (1 - stand)
    top = level + hump * tall + 0.025 * wake * (1 - stand) + 0.02 * thump * drive
    deep = top - y
    wet = (deep > 0) * st["upright"]
    line = (np.abs(deep - 0.018) < 0.022) * st["upright"]
    murk = wet * (deep < (0.55 if scene == 2 else 0.34)) * (st["clump"] > 0.52 - 0.25 * hump) * ((0.50 if scene == 2 else 0.20 + 0.22 * st["crowd"] * (scene == -1)) + 0.5 * hump * (0.4 + 0.6 * st["heave"]))
    add(weed, murk * alive)
    add(c["scum"], line * alive * (0.55 + 0.45 * hump + 0.3 * thump * drive))
    # Scum drifting on the floor square
    bed = st["floor"] * (np.sin(u * 7.85 - st["swim"] * 1.6) + 0.5 * np.sin(u * 18 + 2) > 0.75)
    add(c["peat"], bed * alive * (0.55 + 0.5 * thump * drive))

    # --- standing: the weed that hangs off it -----------------------------------------
    st["drip"] += beats * (0.25 + 0.25 * drive)
    st["face"] += (((s.ear.beats // 8) * (1 if not twin else 3) + 0.5 - st["face"] + 2) % 4 - 2) * (1 - np.exp(-beats / 0.8))
    st["face"] = float(st["face"] % 4)
    face = st["face"]
    if stand > 0.02:
        down = 1 - y
        near = ring_gap(u, face)
        full = 1.0 if scene == 0 else 0.45
        length = (0.22 + 0.62 * st["size"]) * full * stand * (0.80 + 0.30 * st["heave"])
        length = length * np.clip(1.6 - 0.45 * near, 0.35, 1)
        hang = (down < length) * st["upright"]
        knots = 0.35 + 0.65 * (np.sin(down * 42 - st["drip"] * 6.28 + st["size"] * 40) > 0.1)
        add(weed, hang * knots * stand * (0.55 + 0.45 * st["heave"]))
        tip = (np.abs(down - length) < 0.022) * st["upright"]
        add((c["foxfire"] if twin else c["scum"]), tip * stand * (0.7 + 0.3 * thump))
        # Drops let go of the tips and fall
        fall = (st["drip"] * 1.5 + st["size"] * 7)
        fall = fall - np.floor(fall)
        bead = (np.abs(down - length - fall * fall * 1.1) < 0.016) * st["upright"] * (st["size"] * 5 % 1 > 0.35)
        add(c["foam"], bead * stand * 0.8)
        # Its shoulders, along the side it faces
        brow = st["roof"] * (near < 0.72) * (0.35 + 0.65 * (np.sin(u * 40 + st["size"] * 9) > 0.0))
        add(weed, brow * stand * (0.35 + 0.35 * st["heave"]))

    # The water comes off it in three hard sheets and hits the floor
    if s.since < 7:
        for k in range(3):
            fell = np.clip((s.since - 0.75 * k) / 1.7, 0, 1.3)
            fell = float(fell)
            head = 1.02 - fell * fell * 1.05
            sheet = (y > head) * (y < head + 0.30 - 0.06 * k) * (fell > 0) * (fell < 1.25)
            ragged = y < head + 0.05 + 0.26 * st["size"]
            add(c["foam"], sheet * ragged * (0.95 - 0.2 * k))
        spread = (s.since - 1.6) * 0.45
        if 0 < spread < 1.4:
            crown = st["floor"] * (np.abs(np.abs(st["part"] - 0.5) - spread * 0.5) < 0.07)
            add(c["foam"], crown * float(np.clip(1.4 - spread, 0, 1)))

    # --- wading: one great foot every other beat ---------------------------------------
    st["step"] = [v + beats for v in st["step"]]
    if ear.beat and scene == 1 and ear.beats % 2 == 0:
        st["step"][(ear.beats // 2) % 4] = 0.0
    for k, age in enumerate(st["step"]):
        if age < 4:
            away = st["feet"][:, k]
            leap = 0.75 * float(np.sin(np.pi * min(age / 1.7, 1.0))) if age < 1.7 else 0.0
            plume = (away < 0.75) * st["upright"] * (y < leap * (0.45 + 0.55 * st["size"]))
            add(c["foam"], plume * 0.75)
            ripple = st["floor"] * (np.abs(away - 0.5 - age * 0.9) < 0.13) * np.clip(1 - age / 4, 0, 1)
            add(c["scum"], ripple)

    # --- vines: they creep an edge every two beats, grip and wither --------------------
    if scene == 3 and ear.beat and ear.beats % 4 == 0 and len(st["vines"]) < 5:
        a = int(ROUND[int(f.cube.rng.integers(4))])
        legs = []
        for turn in ((2, 4, 1), (2, 1, 4), (4, 2, 1))[int(f.cube.rng.integers(3))]:
            legs.append((a, a ^ turn))
            a ^= turn
        st["vines"].append([0.0, legs])
    for vine in st["vines"]:
        vine[0] += beats * (1.0 if scene == 3 else 3.0)
        for k, (a, b) in enumerate(vine[1]):
            idx, along = f.cube.route(a, b)
            behind = vine[0] / 2 - k - along
            live = (behind > 0) & (along + k > (vine[0] - 9) / 2)
            leaf = 0.30 + 0.70 * (np.sin((along + k) * 44) > 0.2)
            rgb[idx] += weed * (live * leaf * (0.75 + 0.4 * st["heave"]))[:, None]
            rgb[idx] += (c["foxfire"] if twin else c["scum"]) * (np.abs(behind - 0.03) < 0.04)[:, None]
    st["vines"] = [v for v in st["vines"] if v[0] < 15]

    # --- the swamp boils: as strong as the drums, whatever the scene ----------------------
    go = drive * alive * (1.0 if s.drops else min(1.0, s.opened / 24)) if drive > 0.3 else 0.0
    st["growl"] += (float(ear.rumble) - st["growl"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["growl"] else 0.12)))
    if go:  # its ribs, as far open as the bass is loud
        reach = 0.04 + 0.34 * st["growl"]
        much = (st["rib_y"] < reach) * (0.30 + 0.50 * st["growl"]) * go * (1.0 if scene != 0 else 0.7)
        rgb[st["ribs"]] += (c["weed"] if twin else c["bog"]) * (much * st["crowd"][st["ribs"]])[:, None].astype(np.float32)
        if ear.kick:
            st["surges"] = st["surges"][-1:] + [0.0]
        if ear.snap:
            st["lash"] += 1
            st["lashes"] = st["lashes"][-1:] + [[0.0, st["lash"] % 2]]
    for k, age in enumerate(st["surges"]):
        st["surges"][k] = age + beats
        behind = 3.6 * age ** 0.8 - st["climb"]
        body = np.clip(behind * 9, 0, 1) * np.clip(1 - behind / 1.0, 0, 1) * st["crowd"]
        fade = go * min(1.0, 1.9 - age)
        add(weed, body * (0.55 + 0.45 * st["size"]) * 1.1 * fade)
        add(c["scum"], body * (behind < 0.22) * 0.9 * fade)
    st["surges"] = [age for age in st["surges"] if age < 1.8]
    for one in st["lashes"]:
        one[0] += beats
        round_ = (1 - st["whip_u"]) % 4 if one[1] else st["whip_u"]  # from one front post to the other, then on round the back
        behind = 3.4 * one[0] ** 0.7 - round_
        wet = np.clip(behind * 12, 0, 1) * np.clip(1 - behind / 1.4, 0, 1) * st["droop"]
        fade = go * min(1.0, 1.7 - one[0])
        lit = np.flatnonzero(wet > 0.01)
        tone = np.where((behind[lit] < 0.15)[:, None], c["foam"], 0.8 * (c["foxfire"] if twin else c["scum"]))
        rgb[st["whip"][lit]] += tone.astype(np.float32) * (wet[lit, None] * fade)
    st["lashes"] = [one for one in st["lashes"] if one[0] < 1.6]

    # A breakdown has only marsh lights: two that wander along the roof over the crowd
    if not storm and (s.calm > 6 or drive < 0.5):
        for k in (0, 1):
            spot = np.clip(1.5 - ring_gap(u, 0.5 + 0.42 * np.sin(f.t * (0.31 + 0.13 * k) + 2.4 * k)) / 0.10, 0, 1)
            add(c["foxfire"], spot * st["roof"] * alive * s.light * (0.60 + 0.35 * float(np.sin(f.t * 1.7 + 3 * k))))
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the eyes ------------------------------------------------------------------------
    if st["open"] > 0.03:
        where, at = (st["floor"], st["swim"]) if under else (st["roof"], face)
        wide = 0.03 + 0.07 * st["open"] + 0.02 * float(h.pitch)
        for turn in ((0, 2) if twin else (0,)):
            off = np.abs(ring_gap(u, at + turn) - 0.22)
            rgb[:] *= (1 - 0.9 * where * (off < wide + 0.10))[:, None]
            add(c["eye"], where * (off < wide) * (0.35 + 0.9 * st["open"]) * s.hero_light)
