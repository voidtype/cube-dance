"""A block of white marble the size of the cube, faint and veined, with the chisel out. Each piano run knocks
one slanted chip off a corner or an edge: the cut face flashes and the pale chip slides away along the frame,
until there's hardly any block left. When the song gets heavy the last of it is struck off at once and there's a
figure underneath: a many-sided gem tilting on its plinth, whole facets of slate, rose and gold laid across the
frame with hard sides, turning in swung steps, long, short, long, short. The next time it's cut in two at
the waist and the halves turn against each other. In between, only the lines between its facets show.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, turned

API = 1
SONG = {"title": "04. Haywyre - Sculpted", "artist": "", "bpm": 166, "seconds": 242}
SWATCHES = {"marble": "#fff6ea", "vein": "#8fa6c4", "slate": "#2f63b0", "rose": "#ff4a78", "gold": "#ffb01f"}
SIDES = 14


def setup(cube):
    rng = cube.rng
    p = (cube.xyz / 1.3).astype(np.float32)
    # Where the chisel goes: the eight corners and the twelve edges, each at its own slant
    aim = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                    if abs(x) + abs(y) + abs(z) >= 2], np.float32)
    normal = aim + rng.uniform(-0.28, 0.28, aim.shape)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    deep = np.where(np.abs(aim).sum(1) == 3, 1.30, 1.22) + rng.uniform(-0.05, 0.08, len(aim))
    slide = np.zeros_like(aim)                         # each chip leaves along one edge of the frame
    for k, a in enumerate(aim):
        flat = np.flatnonzero(a == 0)
        j = int(flat[0]) if len(flat) else int(rng.integers(3))
        slide[k, j] = -a[j] if a[j] else rng.choice((-1, 1))
    # The figure's facets: evenly spread round a ball, then knocked about a little
    k = np.arange(SIDES) + 0.5
    up, turn = 1 - 2 * k / SIDES, k * np.pi * (1 + 5**0.5)
    flat = np.sqrt(1 - up**2)
    facet = np.stack((flat * np.cos(turn), up, flat * np.sin(turn)), 1) + rng.uniform(-0.18, 0.18, (SIDES, 3))
    facet /= np.linalg.norm(facet, axis=1, keepdims=True)
    wave = np.sin(3.1 * p[:, 0] + 2.2 * p[:, 1] - 1.7 * p[:, 2] + 0.9 * np.sin(4 * p[:, 1] + 3 * p[:, 0]))
    ray = p / np.linalg.norm(p, axis=1, keepdims=True)
    return {"hero": Hero("stab", 260, 1800), "score": Score(fade=False), "p": p, "ray": ray,
            "past": np.asfortranarray(p @ normal.T.astype(np.float32) - deep.astype(np.float32)), "gone": np.zeros(cube.n, bool), "normal": normal.astype(np.float32),
            "deep": deep, "slide": slide, "facet": facet.astype(np.float32), "tone": np.arange(SIDES) % 3,
            "vein": np.abs(wave) < 0.09, "foot": np.flatnonzero(cube.corners & (p[:, 1] < 0)),
            "upper": np.flatnonzero(p[:, 1] >= 0), "lower": np.flatnonzero(p[:, 1] < 0), "order": rng.permutation(len(aim)), "rows": np.arange(cube.n),
            "cut": np.zeros(len(aim), bool), "next": 0, "chips": [], "wait": 0.0, "whole": 0.0, "ring": 0.0,
            "loud": 0.0, "slow": 0.0, "peak": 0.5, "heavy": False, "easy": 0.0, "since": 99.0, "times": 0,
            "clock": 0.0, "step": 0, "yaw": 0.0, "goal": 0.0, "glow": np.zeros(SIDES), "gem": 0.0}


def weight(f, st, ear):
    """Is the song heavy now? Heard from its loudness, as there may be no deck to ask. True when it lands."""
    wave, dt = f.audio.wave, f.dt
    loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) >= 32 else 0.6 * f.audio.level
    st["loud"] += (loud - st["loud"]) * (1 - np.exp(-dt / 0.3))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 1.2))
    st["peak"] = max(0.5, st["slow"], st["peak"] * np.exp(-dt / 400))
    if st["heavy"]:
        st["easy"] = st["easy"] + dt if st["slow"] < 0.74 * st["peak"] else 0.0
        if st["easy"] > 1.5:
            st["heavy"] = False
    elif st["loud"] > max(0.46, 0.84 * st["peak"]) and st["slow"] > 0.6 * st["peak"] and (ear.beat or ear.kick):
        st["heavy"], st["easy"] = True, 0.0
        return True
    return False


def facets(st, yaw, tilt, sawn):
    """Which facet each light looks at, and how far it is from the line between two."""
    ray, facet = st["ray"], st["facet"]
    if sawn:                                         # the half below the waist goes the other way
        look = np.empty((len(ray), SIDES), np.float32)
        for rows, turn, lean in ((st["upper"], yaw, tilt), (st["lower"], 1.0 - yaw, -tilt)):
            look[rows] = turned(ray[rows], turn, lean, 0.35 * lean) @ facet.T
    else:
        look = turned(ray, yaw, tilt, 0.35 * tilt) @ facet.T
    which = look.argmax(axis=1)
    best = look[st["rows"], which]
    look[st["rows"], which] = -9
    return which, best - look.max(axis=1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["chips"].clear()
        st.update(heavy=False, since=99.0, loud=0.0, slow=0.0)
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    lands = weight(f, st, s.ear)
    st["since"] += b
    st["clock"] += b
    st["wait"] += b
    if lands:
        # A quick return after a short gap is the same statue, not a new one
        if st["since"] > 24:
            st["times"] += 1
        st["since"] = 0.0
        st["clock"] = 0.0
        st["glow"][:] = np.where(st["tone"] == st["times"] % 3, 0.0, 1.0)      # one colour stays dark
        for k in np.flatnonzero(~st["cut"])[:5]:        # the rest of the block goes at once
            st["chips"].append([int(k), 0.0])
        st["cut"][:] = True
        st["gone"] = (st["past"] > 0).any(axis=1)
    heavy = st["heavy"]
    st["gem"] += (heavy - st["gem"]) * (1 - np.exp(-b / (0.05 if heavy else 1.0)))
    if h.note:
        st["ring"] = 1.0
    st["ring"] *= np.exp(-b / 0.5)

    # --- the block, and the chisel ---
    if not heavy:
        if st["cut"].all() and st["wait"] > 5:           # a fresh block is wheeled in
            st["cut"][:] = False
            st["gone"] = np.zeros(len(rgb), bool)
            st["whole"], st["wait"], st["next"] = 0.0, 0.0, 0
        st["whole"] += (1 - st["whole"]) * (1 - np.exp(-b / 2.0))
        if h.note and st["wait"] > 0.9 and not st["cut"].all():
            k = int(st["order"][st["next"] % len(st["order"])])
            st["next"] += 1
            st["wait"] = 0.0
            st["cut"][k] = True
            st["gone"] = st["gone"] | (st["past"][:, k] > 0)
            st["chips"] = st["chips"][-3:] + [[k, 0.0]]
        rock = ~st["gone"] * np.float32(st["whole"] * alive * (1 - st["gem"]))
        seen = 0.4 if st["times"] else 1.0               # once the figure's known the stone is only a ghost
        rgb += np.outer(rock * (0.10 * seen + st["vein"] * np.float32((0.35 + 0.4 * h.level) * seen**2)),
                        c["marble"] * 0.5 + c["vein"] * 0.5)
        if st["next"] and not st["cut"].all():           # the newest face rings with every note
            k = int(st["order"][(st["next"] - 1) % len(st["order"])])
            face = np.clip(1.5 - np.abs(st["past"][:, k] + 0.03) * 18, 0, 1)
            rgb += c["gold"] * (face * np.float32(1.1 * st["ring"] * alive))[:, None]

    # --- chips on their way out ---
    for chip in st["chips"]:
        k, chip[1] = chip[0], chip[1] + b
        age = chip[1]
        if age > 3:
            continue
        far = 1.9 * (1 - np.exp(-max(0.0, age - 0.12) / 0.9))
        j = int(np.flatnonzero(st["slide"][k])[0])       # the edge it slides along
        push = float(st["slide"][k, j]) * far
        shape = (st["past"][:, k] > push * float(st["normal"][k, j])) & (np.abs(st["p"][:, j] - np.float32(push)) < 1.12)
        glow = min(1.0, (3 - age) / 1.6) * (0.75 + 0.45 * np.exp(-age / 0.3))
        rgb += c["marble"] * (shape * np.float32(glow * alive * (0.8 if heavy else 1.0)))[:, None]
    st["chips"] = [x for x in st["chips"] if x[1] <= 3]

    # --- the figure ---
    beat, part = divmod(st["clock"], 1)
    step = int(beat) * 2 + (part >= 0.64)                # swung: the second half of the beat comes late
    moved, st["step"] = step != st["step"], step
    second = st["times"] % 2 == 0 and st["times"] > 0
    scene = (int(st["clock"] // 16) + st["times"] // 2) % 3
    if moved:
        st["goal"] += way * (0.42 if step % 2 == 0 else 0.20) * (1.0 if heavy else 0.35)
        if heavy:
            if scene == 1:                               # one bright facet and its neighbour, passed round
                st["glow"][[step % SIDES, (step + 5) % SIDES]] = 1.0
            else:
                n = np.arange(SIDES)
                st["glow"][(n * 5 + step * 3) % SIDES < (3 if step % 2 == 0 else 2)] = 1.0
    st["yaw"] += (st["goal"] - st["yaw"]) * (1 - np.exp(-b / 0.10))
    if h.note and heavy:
        st["glow"][int(h.pitch * 12) % SIDES] = 1.25
    st["glow"] *= np.exp(-b / (0.8 if scene == 1 else 0.65 if second else 0.42))
    if not heavy and st["times"] == 0:
        return                                           # nobody knows yet what's inside the stone
    tilt = 0.38 * np.sin(st["clock"] * np.pi / 8)
    which, line = facets(st, st["yaw"], tilt, heavy and (second or scene == 2))
    if heavy:
        tones = np.stack((c["slate"], c["rose"], c["gold"]) if not second else (c["gold"], c["slate"], c["rose"]))
        table = tones[st["tone"]] * (st["glow"] * ((1.6 if second else 1.35) + 0.3 * s.ear.thump) * alive)[:, None].astype(np.float32)
        rgb += table[which] * (line > 0.05)[:, None]      # a dark joint between facets
        rgb[st["foot"]] += c["slate"] * np.float32(0.22 * alive)
        hit = np.exp(-st["since"] / 0.6)
        if hit > 0.03:                                   # the joints flare as it's uncovered
            rgb += c["marble"] * ((line < 0.05) * np.float32(1.2 * hit * alive))[:, None]
    else:
        lines = np.clip(1.4 - line * 34, 0, 1)
        rgb += c["rose"] * (lines * np.float32((0.25 + 0.55 * h.level) * alive * (1 - st["gem"])))[:, None]
