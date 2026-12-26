"""A grumpy goat lives in the frame. Its slotted amber eyes sit on a top rail, its ridged acid-green horns grow
out from the brow, round the corners and taper to a tip, and every squelch of the 303 runs up them white hot.

Four ideas. THE HORNS are the acid line. THE TROT is the kick: hooves land on diagonal pairs of bottom corners.
THE BUTT: each bar in a chorus the goat bolts through the cube along the depth rails and rams one edge of
the far side. THE BEND: that edge kinks inwards, the line jumping from its outer strips to its inner ones, and it
stays bent for the rest of the song, red hot at first and then dull iron, so the frame is a record of the fight.

Intro: only eyes, then hooves, then horns growing. Breakdown: the goat chews on the vocal along the bottom rail
while the old dents smoulder in turn. First drop: one goat, rams the front, and all four edges there buckle from
the blow. Second: a rival with swept-back horns faces it and they clash halfway. Third: both, turning every bar.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Elitest G.O.A.T. - The Prodigy Acid Thunder Mix", "artist": "Sleaford Mods/The Prodigy/Aldous Harding",
        "bpm": 166.0, "seconds": 270}
SWATCHES = {"acid": "#7dff00", "hot": "#f2ffb0", "eye": "#ff9a00", "iron": "#ff2a08", "tongue": "#ff1f6b"}

FACES = ((2, 1), (0, 1), (2, -1), (0, -1))  # axis and side the goat looks out of; +2 is the far one


def setup(cube):
    at, p = Place(cube), cube.xyz.astype(np.float32)
    half = np.abs(p).max(axis=0)
    q = p / half
    edges, along, depth = [], np.zeros(cube.n, np.float32), np.zeros(cube.n, np.float32)
    for e in range(12):
        i = np.flatnonzero(at.edge == e)
        a = int(np.abs(q[i]).mean(axis=0).argmin())
        others = [k for k in range(3) if k != a]
        out = np.abs(p[i][:, others]).sum(axis=1)
        lo, hi = np.percentile(out, (3, 97))
        along[i], depth[i] = q[i, a], np.clip((hi - out) / (hi - lo + 1e-6), 0, 1)  # 0 outside, 1 inside
        signs = {k: float(np.sign(q[i, k].mean())) for k in others}
        edges.append((i, a, signs))
    faces = []
    for axis, side in FACES:
        across, into = q[:, 2 - axis], q[:, axis] * side  # into: 1 on the goat's face, -1 far away
        front, top = into > 0.80, q[:, 1] > 0.80
        post = np.abs(across) > 0.80
        brow = front & top
        curl, sweep = np.full(cube.n, 9.0, np.float32), np.full(cube.n, 9.0, np.float32)
        far = np.abs(across)
        curl[front & post] = 0.70 + (0.9 - q[front & post, 1])
        sweep[top & post] = 0.70 + (0.9 - into[top & post])
        for horn in (curl, sweep):
            horn[brow] = np.minimum(horn[brow], far[brow] - 0.42)
            horn[horn < 0] = 9.0
        faces.append({"curl": curl, "sweep": sweep, "brow": brow, "x": across, "into": into,
                      "jaw": front & (q[:, 1] < -0.80), "rail": post & (np.abs(q[:, 1]) > 0.80),
                      "edges": [e for e, (_, _, s) in enumerate(edges) if s.get(axis) == side]})
    hoof = [np.clip(1.5 - np.linalg.norm(p - c, axis=1) / 0.24, 0, 1).astype(np.float32)
            for c in cube.corner_xyz if c[1] < 0]
    c = [c for c in cube.corner_xyz if c[1] < 0]
    pair = [np.maximum.reduce([h for h, v in zip(hoof, c) if (v[0] * v[2] > 0) == d]) for d in (True, False)]
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": at, "edges": edges, "along": along, "depth": depth,
            "faces": faces, "pair": pair, "rng": cube.rng, "bend": np.zeros(12), "heat": np.zeros(12),
            "where": np.zeros(12), "face": 0, "beat": 0, "charge": 9.0, "slam": 0.0, "trot": 0.0, "runs": [],
            "horn": 0.0, "blink": 0.0, "chew": 0.0, "clock": 0.0, "mouth": 0.0, "butts": 0}


def ram(st, edge, force):
    if st["bend"][edge] < 0.1:
        st["where"][edge] = st["rng"].uniform(-0.35, 0.35)
    st["bend"][edge] = min(1.0, st["bend"][edge] + force)
    st["heat"][edge] = 1.0


def goat(f, st, rgb, face, shape, length, light, hot, blow=0.0):
    """Ridged tapering horns on one side, with the notes running to the tips."""
    c, h, F = f.colour, st["hero"], st["faces"][face]
    p = F[shape]
    i = np.flatnonzero(p < length)
    v = p[i]
    ridge = ((v * 3.4 - 0.25 * h.level) % 1.0) < 0.68 + 0.14 * blow  # hard rings with dark between
    thick = st["depth"][i] < np.clip(1.5 - 0.5 * v + 0.7 * blow, 0.3, 1.1)  # fat at the root, one strip at the tip
    body = ridge * thick
    white = np.zeros(len(i), np.float32)
    for age, pitch in st["runs"]:
        white = np.maximum(white, np.clip(1.5 - np.abs(v - (0.1 + 0.9 * pitch + 1.6 * age)) / 0.13, 0, 1) * max(0, 1 - age / 1.4))
    rgb[i] += np.outer(body * light, c["acid"]) + np.outer(white * thick * hot, c["hot"])


def eyes(f, st, rgb, face, light, glare):
    F, c = st["faces"][face], f.colour
    i = np.flatnonzero(F["brow"] & (np.abs(F["x"]) < 0.36))
    x = np.abs(F["x"][i])
    lit = (x > 0.07) & (st["depth"][i] < 1.02 - 0.95 * st["blink"])
    slot = (np.abs(x - 0.215) < 0.05) & (glare < 0.5)          # the sideways pupil
    rgb[i] += np.outer(lit * ~slot * light, c["eye"])


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        st["runs"].clear()
        st["bend"][:] = 0
        st["heat"][:] = 0
        st.update(charge=9.0, slam=0.0, beat=0, butts=0, horn=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += step
    rivals = s.drops >= 2
    fight = s.storm > 0.6 and s.drive > 0.4

    # --- what the goat does -------------------------------------------------
    if h.note:
        st["runs"] = st["runs"][-3:] + [[0.0, h.pitch]]
    st["runs"] = [[a + step, p] for a, p in st["runs"] if a + step < 1.4]
    st["trot"] *= np.exp(-step / 0.35)
    st["slam"] *= np.exp(-step / 0.9)
    st["heat"] *= np.exp(-step / 5.0)
    st["charge"] += step
    face, far = st["face"], (st["face"] + 2) % 4
    if s.drop:
        st["beat"], st["charge"], st["slam"] = 0, 9.0, 1.0
        for e in st["faces"][face]["edges"]:
            ram(st, e, 0.8)
        if rivals:
            for e in st["faces"][far]["edges"]:
                ram(st, e, 0.8)
    elif ear.beat:
        st["beat"] += 1
        st["trot"] = 1.0
        phase = st["beat"] % 4
        if fight and phase == 3:
            st["charge"] = 0.0
        elif fight and phase == 0 and st["charge"] < 2:
            st["butts"] += 1
            st["slam"], st["charge"] = 1.0, 9.0
            if rivals:   # they meet in the middle, so the rails between them buckle
                rails = [e for e, (_, a, _) in enumerate(st["edges"]) if a == FACES[face][0]]
                for e in st["rng"].choice(rails, 2, replace=False):
                    ram(st, e, 0.5)
            else:
                e = min(st["faces"][far]["edges"], key=lambda e: st["bend"][e] + 0.1 * st["rng"].random())
                ram(st, e, 0.7)
                st["face"] = far
            turn = 1 if s.drops >= 3 else 4
            if st["butts"] % turn == 0:
                st["face"] = (st["face"] + 1) % 4
            face, far = st["face"], (st["face"] + 2) % 4

    st["blink"] = float(np.clip(1.5 - abs(st["clock"] % 13 - 6) * 4, 0, 1))
    calm = 1 - min(1.0, s.drive * 1.6)
    grown = 2.5 if s.drops else 0.25 + 1.6 * min(1.0, s.opened / 40)
    st["horn"] += (grown * (1 - 0.45 * calm) - st["horn"]) * (1 - np.exp(-step / 2))

    # --- bent iron -----------------------------------------------------------
    for e, (i, _, _) in enumerate(st["edges"]):
        b, hot = st["bend"][e], st["heat"][e]
        if b < 0.05:
            continue
        off = np.abs(st["along"][i] - st["where"][e])
        ring = 1 + 0.6 * hot * np.sin(st["clock"] * np.pi)      # struck iron wobbles before it sets
        kink = b * ring * np.clip(1.25 - off / 0.42, 0, 1)
        line = np.clip(1.25 - np.abs(st["depth"][i] - kink) / (0.27 + (0.12 if rivals else 0.34) * hot**4), 0, 1)  # a blow lights the whole beam
        reach = off < 0.30 + 0.9 * hot                       # the whole edge rings, then only the dent is left
        breath = 0.5 + 0.5 * np.cos(st["clock"] * 0.4 - e * 2.6)
        dull = 0.34 + calm * 0.55 * breath**3
        rgb[i] += np.outer(line * reach * (dull + 0.95 * hot) * alive, c["iron"])
        rgb[i] += np.outer(line * (off < 0.16) * hot**3, c["eye"])

    # --- hooves, and the bolt through the cube --------------------------------
    rgb += np.outer(st["pair"][st["beat"] % 2] * (st["trot"] > 0.22) * st["trot"] * 0.7 * alive, c["eye"])
    F = st["faces"][face]
    if st["charge"] < 1.15:
        go = min(1.0, st["charge"]) ** 1.6
        i = np.flatnonzero(F["rail"])
        into = F["into"][i]
        nose = 1 - 2 * go if not rivals else 1 - go
        lit = ((into > nose) & (into < nose + 0.6)).astype(np.float32)
        if rivals:
            lit = np.maximum(lit, (into < -nose) & (into > -nose - 0.6))
        rgb[i] += np.outer(lit, c["acid"])
    if calm > 0.3:  # chewing on the words
        voice = min(1.0, 2.2 * float(f.audio.mid)) * alive
        st["mouth"] += (voice - st["mouth"]) * (1 - np.exp(-dt / 0.06))
        i = np.flatnonzero(F["jaw"])
        x = F["x"][i] - 0.22 * np.sin(st["clock"] * np.pi / 4)
        gap = 0.10 + 0.5 * st["mouth"]
        rgb[i] += np.outer((np.abs(np.abs(x) - gap) < 0.09) * calm * 0.8 * alive, c["tongue"])
    rgb *= s.light

    # --- the goat itself ------------------------------------------------------
    bolt = st["charge"] < 1.15
    light = alive * (0.34 + 0.55 * h.level + 0.5 * st["slam"]) * (0.25 if bolt else 1.0) * (1 - 0.4 * calm)
    blow = float(np.exp(-s.since / 1.5)) if s.since < 8 else 0.0   # fat to the tip as a drop lands
    me, him = np.zeros_like(rgb), s.hero_light
    goat(f, st, me, face, "curl", st["horn"], light, alive, blow)
    eyes(f, st, me, face, alive * (0.8 + 0.2 * st["slam"]), st["slam"])
    if rivals and calm < 0.6:
        goat(f, st, me, far, "sweep", st["horn"], light, alive, blow)
        eyes(f, st, me, far, alive * 0.6, st["slam"])
    rgb *= 1 - np.clip(5 * me.max(axis=1, keepdims=True), 0, 1) * him   # horn in front of iron, so green stays green
    rgb += me * him
    np.clip(rgb, 0, 1, out=rgb)
