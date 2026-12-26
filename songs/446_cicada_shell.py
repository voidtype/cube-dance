"""A cicada climbing out of itself. A brown husk is clamped to the front post: ribbed belly down the
post, head in the crossed corner, claws hooked over the two top rails. Every bass note strains it.
Phrase by phrase its back splits, something pale and wet pulls free with the voice, and crumpled
wings creep out along the rails and down the far posts, filling with veined jade. Then it fans
them, calls in hard rings, and goes for a walk on six legs while the husk stays behind.

The drop is take-off: one streak round the frame and it's gone, and the empty shell is left shaking.
Four bars on, there's a shell on every post, all rattling, with jade things whipping past.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "There I Go", "artist": "Former/Sleepnet", "bpm": 172, "seconds": 246}
SWATCHES = {"husk": "#a83c06", "rim": "#ffa040", "pale": "#ecffd6", "jade": "#00d070", "deep": "#006a5a"}
TOP, FOOT = 7, 5
FLIGHTS = ((7, 6, 4, 5, 1, 3, 2), (1, 5, 7, 6, 2, 0, 4), (6, 7, 3, 1, 0, 4, 6), (0, 1, 3, 7, 5, 4, 6))


def setup(cube):
    g = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    top = np.asarray(cube.corner_xyz)
    shells = []
    for corner in (7, 3, 6, 2):  # one insect a post: belly down from the head, claws along the rails
        belly = np.full(cube.n, 9.0, np.float32)
        idx, far = cube.route(corner, corner ^ 2)
        belly[idx] = far * 2.6
        claw = np.full(cube.n, 9.0, np.float32)
        for d in (1, 4):
            idx, far = cube.route(corner, corner ^ d)
            claw[idx] = np.minimum(claw[idx], far * 2.6)
        shells.append((belly, claw))
    wings = []
    for a, b, c, d in ((7, 3, 1, 5), (7, 6, 4, 5)):  # along the rail, down the far post, back at the floor
        u = np.full(cube.n, 9.0, np.float32)
        for i, (p, q) in enumerate(((a, b), (b, c), (c, d))):
            idx, far = cube.route(p, q)
            u[idx] = np.minimum(u[idx], i + far)
        mine = np.flatnonzero(u < 2.3)
        wings.append((mine, u[mine], (g.run[mine] % 3) / 2.0))
    flights = []
    for path in FLIGHTS:
        u = np.full(cube.n, 99.0, np.float32)
        for i, (p, q) in enumerate(zip(path, path[1:])):
            idx, far = cube.route(p, q)
            u[idx] = np.where(u[idx] > 90, i + far, u[idx])
        flights.append(u)
    return {"hero": Hero("bass", 45, 240), "voice": Hero("voice", 300, 1200), "score": Score(), "at": g, "xyz": xyz,
            "corner": top, "odd": (g.run % 3) / 2.0, "shells": shells, "wings": wings, "flights": flights,
            "head": np.linalg.norm(xyz - top[TOP], axis=1), "clock": 0.0, "strain": 0.0, "fill": 0.0, "pull": 0.0,
            "side": 0, "fan": np.zeros(2), "rings": [], "ring": 9.0, "from": 7, "to": 3, "step": 0.0, "stride": 0.0,
            "fly": 99.0, "way": 0, "back": 99.0, "was": 0.0, "feet": 0, "air": 0.0}


def husk(rgb, st, c, n, power, strain, split, shake):
    """One brown shell: ribs that bunch up when it strains, a dark split, bright torn edges."""
    belly, claw = st["shells"][n]
    odd = st["odd"]
    b = belly + shake
    ribs = ((b * (6.2 + 1.5 * strain)) % 1.0) < 0.50 + 0.15 * strain
    body = (b > 0.18) * (b < 1.55 + 0.12 * odd) * ribs
    open_ = body * (odd > 0.4) * (odd < 0.6) * (split > 0) * (b < 0.2 + 1.35 * split)
    hooks = (claw < 0.62 + 0.1 * odd + shake) * (((claw + shake) * 5.5) % 1.0 < 0.55)
    glow = power * (0.40 + 0.75 * strain)
    rgb += c["husk"] * (np.maximum(body * (open_ == 0), 0.9 * hooks) * glow)[:, None]
    rgb += c["rim"] * (body * (odd > 0.9) * power * (0.12 + 0.75 * strain))[:, None]
    return open_


def outline(rgb, st, c, light):
    """The edge of the insect: one thin green line round both faces, drawn and redrawn slowly, never quite gone."""
    clock = st["clock"]
    for n, (mine, u, odd) in enumerate(st["wings"]):
        wave = 0.5 + 0.5 * np.sin(u * 2.2 - clock * np.pi / 8 + 2.4 * n)
        rgb[mine] += c["jade"] * ((odd > 0.9) * (0.24 + 0.34 * wave) * light)[:, None]


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, v = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    v.hear(f.audio, ear, dt, s.span)
    db = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, fly=99.0, fill=0.0, back=99.0, was=0.0)
        st["rings"].clear()
    alive = max(0.55, min(1.0, 3 * f.energy))  # a shell is still a shell when it's quiet
    st["clock"] += db
    clock, odd = st["clock"], st["odd"]
    st["strain"] = 1.0 if h.note else st["strain"] * np.exp(-db / 0.6)
    st["air"] += (ear.air - st["air"]) * (1 - np.exp(-db / 0.2))
    strain = max(st["strain"], 0.35 * h.level)
    gone = s.drops > 0 and s.since < 500
    wild = gone and s.storm > 0.45

    # The weight coming back after a quiet moment shakes the wings open
    st["back"] += db
    if s.drive > 0.7 and st["was"] > 4 and not gone:
        st["back"], st["clock"] = 0.0, max(clock, 160.0)
    st["was"] = s.calm

    # --- it has flown -------------------------------------------------------------------------
    st["fly"] += db
    if s.drop:
        st["fly"], st["way"] = 0.0, 0
        st["rings"].clear()
    if gone:
        many = wild and s.since >= 16
        if wild and ear.beat and st["fly"] > 3.5 and s.since > 3:
            st["fly"], st["way"] = 0.0, (st["way"] + 1) % 4
        shake = 0.075 * strain * np.sin(st["fly"] * 31 + clock * 25) * (0.4 + 0.6 * s.storm)
        for n in range(4 if many else 1):
            jolt = strain if not many or n == (ear.beats % 4) else 0.6 * strain
            husk(rgb, st, c, n, alive * (0.75 + 0.5 * s.storm), jolt, 1.0, shake * (1 if n % 2 else -1))
        # torn edges and claws catch the light as it rattles
        if wild:
            rattle = (st["head"] < 0.36) * (0.25 + 1.0 * strain)
            rgb += c["rim"] * rattle[:, None]
            dust = np.abs(st["head"] - 0.7 - 1.1 * (s.since % 4)) < 0.20
            rgb += c["husk"] * (dust * 1.3 * (1 - (s.since % 4) / 4))[:, None]
        if s.storm < 0.75 and s.since > 8:  # and once the noise dies down its shape hangs there
            outline(rgb, st, c, 1.1 * (1 - s.storm))
        if st["fly"] < 9:
            t = st["fly"]
            u = st["flights"][st["way"]]
            if s.since >= 7:  # more of them now, passing each other
                u = np.minimum(u, st["flights"][(st["way"] + 2) % 4])
            lag = (4.2 if s.since < 4 else 2.4) * t - u  # edges behind its nose
            first = s.since < 6
            tail = (lag > 0) * np.exp(-np.maximum(lag, 0) / (2.2 if first else 1.6)) * (u < 90)
            rgb += c["jade"] * (tail * 1.5 * s.storm)[:, None]
            rgb += c["pale"] * ((np.abs(lag - 0.12) < 0.14) * 1.4 * s.storm)[:, None]
            if first:  # what the wings threw off as they opened
                blast = (np.abs(st["head"] - 1.7 * t) < 0.28) * np.exp(-t / 1.3)
                rgb += c["pale"] * blast[:, None]
        return

    # --- the shell, and what's coming out -------------------------------------------------------
    phase = int(clock) // 32
    dim = s.light
    split = float(np.clip((clock - 32) / 24, 0, 1))
    walking = phase >= 6 and phase % 3 == 2
    calling = phase >= 6 and phase % 3 == 1
    st["pull"] += (np.clip((clock - 48) / 64, 0, 1) - st["pull"]) * (1 - np.exp(-db / 2))
    goal = 0.0 if phase < 2 else np.clip((clock - 72) / 80, 0.10, 1.0)
    if s.calm > 2:
        goal *= 0.45 + 0.12 * np.sin(clock * np.pi / 8)  # in a lull they hang limp and breathe
    if walking:
        goal = 0.0
    st["fill"] += (goal - st["fill"]) * (1 - np.exp(-db / (0.8 if st["back"] < 8 else 2.5)))
    cast = 0.75 if walking or calling else 1.0
    crack = husk(rgb, st, c, 0, alive * dim * cast * (0.80 + 0.30 * s.drive), strain, split,
                 0.02 * strain * np.sin(clock * 21))
    outline(rgb, st, c, dim)
    voice = max(v.level * v.shine, 0.25)
    rgb += c["pale"] * (crack * (0.25 + 0.8 * voice) * alive * s.hero_light * cast)[:, None]

    # The pale thing heaves up into the corner with every note, and sags back
    if st["pull"] > 0.02 and not walking:
        heave = 0.18 + 0.38 * st["pull"] * (0.55 + 0.45 * strain)
        wet = (st["head"] < heave + 0.07 * odd) * (0.35 + 0.75 * max(voice, 0.7 * strain))
        rgb *= (1 - 0.9 * (st["head"] < heave + 0.07 * odd))[:, None]
        rgb += c["pale"] * (wet * alive * s.hero_light)[:, None]

    # Wings: a creeping crumpled front, then cells of jade between dark veins
    if h.note:
        st["side"] ^= 1
        st["fan"][st["side"]] = 1.0
    st["fan"] *= np.exp(-db / 0.55)
    if st["fill"] > 0.02:
        flat, every = st["fill"] ** 2, odd
        for n, (mine, u, odd) in enumerate(st["wings"]):
            reach = 2.05 * st["fill"] + (1 - flat) * 0.12 * np.sin(u * 19 + 4 * odd + n)
            wing = (u > 0.14) & (u < reach)
            cell = np.sin(u * 27 + 2.6 * odd + (1 - flat) * 2 * np.sin(u * 11)) > -0.35
            buzz = 0.75 + 0.25 * np.sin(u * 95 - clock * 11) * st["air"]
            beat = st["fan"][n]
            light = (0.10 + 0.70 * beat * s.drive + 0.18 * (1 - s.drive)) * alive * s.hero_light * (0.45 if calling else 1)
            rgb[mine] += (c["deep"] * 0.7 * (1 - beat) + c["jade"] * (0.35 + beat)) * (wing * cell * buzz * light)[:, None]
            rgb[mine] += c["pale"] * ((np.abs(u - reach + 0.05) < 0.05) * (0.25 + 0.8 * beat) * alive * s.hero_light)[:, None]

        odd = every

    # The call: hard rings out of the corner, one for each note
    st["ring"] += db
    if calling and h.note and st["ring"] > 0.9:
        st["ring"] = 0.0
        st["rings"] = st["rings"][-4:] + [0.3]
    if st["rings"]:
        st["rings"] = [r + 1.15 * db for r in st["rings"] if r < 4.4]
        for r in st["rings"]:
            rgb += c["jade"] * ((np.abs(st["head"] - r) < 0.11) * (1.15 - 0.2 * r) * dim)[:, None]

    # The walk: a pale body with three legs each side, stepping on the notes
    if walking:
        if h.note:
            st["stride"] = 0.16
            st["feet"] ^= 1
        go = st["stride"] * (1 - np.exp(-db / 0.18))
        st["stride"] -= go
        st["step"] += go + 0.03 * db
        if st["step"] >= 1:
            here, came = st["to"], st["from"]
            st["step"] -= 1
            st["from"], st["to"] = here, int(f.cube.rng.choice([here ^ d for d in (1, 2, 4) if here ^ d != came]))
        a, b = st["corner"][st["from"]], st["corner"][st["to"]]
        off = np.linalg.norm(st["xyz"] - (a + (b - a) * st["step"]), axis=1)
        rgb += c["pale"] * ((off < 0.24) * (0.8 + 0.4 * strain) * dim)[:, None]
        legs = (off > 0.30) * (off < 0.80) * ((off * 6 + 0.5 * st["feet"] + 0.5 * (odd > 0.4)) % 1.0 < 0.42)
        rgb += c["jade"] * (legs * (0.35 + 0.8 * strain) * dim)[:, None]
