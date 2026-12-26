"""A fandango danced by the frame. Opposite corners are pairs of wooden castanets: three ivory jaws on the three
arms of a corner, that snap shut into it, spring open and
fade into the dark. The melody rattles them in runs, pair after pair, and
each clap throws a scarlet arc along the edges to its partner. Between them swings a skirt, a scarlet hem
that waves round the frame, higher the harder it spins, with white dots on it. As in the real dance, the drop stops
everything dead mid-step: a still scarlet pose, then darkness, then both heels stamp the floor square twice as hard
and all four pairs shut. After that the heels alternate, the skirt flares, and two dancers circle each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Fandango - Original Mix", "artist": "Bensley", "bpm": 174.02, "seconds": 285}
SWATCHES = {"scarlet": "#ff0818", "wine": "#8a0030", "ivory": "#fff0d6", "wood": "#b8480c"}
KNOBS = {"skirt": Knob(1.0, 0.2, 1.5), "claps": Knob(1.0, 0.2, 1.5)}
PADS = {"rattle": Pad("fire", "ivory"), "stamp": Pad("fire", "scarlet")}
PAIRS = ((0, 7), (5, 2), (4, 3), (1, 6))       # opposite corners, in the order a run goes through them


def setup(cube):
    g = Place(cube)
    arcs = []
    for k in range(8):                         # the way from each corner to its partner, 0 to 1
        pos, at = np.full(cube.n, 9.0, np.float32), k
        turns = ((4, 2, 1), (1, 2, 4), (2, 1, 4), (4, 1, 2))[k % 4]
        for i, turn in enumerate(turns):
            idx, along = cube.route(at, at ^ turn)
            pos[idx] = np.minimum(pos[idx], (along + i) / 3)
            at ^= turn
        idx = np.argsort(pos, kind="stable")[:np.count_nonzero(pos < 9)]
        arcs.append((idx, pos[idx], (0.35 + 0.65 * (np.sin(TAU * 9 * pos[idx]) > -0.2)).astype(np.float32)))
    x, y, z = np.abs(cube.xyz).T
    axis = np.stack((x, y, z)).argmin(axis=0)  # which way each edge runs
    s = np.take_along_axis(cube.xyz, axis[:, None], axis=1)[:, 0]
    dots = (np.abs(s / 0.29 % 1.0 - 0.5) < 0.17) & ~g.corner
    shells = []                                # nearest first, so a jaw is one slice
    for k in range(8):
        far = (g.gaps[:, k] * 2.6).astype(np.float32)
        idx = np.argsort(far, kind="stable")[:np.count_nonzero(far < 1.05)]
        shells.append((idx, far[idx]))
    return {"hero": Hero("stab", 320, 1700), "score": Score(), "at": g, "arcs": arcs, "dots": dots,
            "shells": shells,
            "around": g.around.astype(np.float32), "y": (cube.xyz[:, 1] / 1.3).astype(np.float32),
            "floor": cube.xyz[:, 1] < -1.12, "right": (cube.xyz[:, 0] > 0).astype(int), "open": np.ones(4), "hit": np.zeros(4), "queue": [], "pair": 0, "side": 0,
            "flying": [], "spin": 0.0, "turn": 1.0, "swing": 0.3, "foot": 0, "heel": np.zeros(2), "both": 0.0,
            "stamped": True, "since": 9.0, "circle": 0.0, "way": 1.0}


def clap(st, pair, arc=True):
    st["open"][pair], st["hit"][pair] = 0.0, 1.0
    if arc:
        st["side"] ^= 1
        st["flying"] = st["flying"][-2:] + [[0.0, PAIRS[pair][st["side"]]]]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    y, around = st["y"], st["around"]
    if f.discontinuity:
        st["queue"].clear()
        st["flying"].clear()
        st["stamped"] = True
    alive = min(1.0, 3.5 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.25, 0, 1)) if s.drops else 0.0
    t = s.since
    if s.drop:                                 # caught mid-step
        st.update(stamped=False, open=np.array([0.35, 1.0, 0.6, 1.0]), hit=np.array([0.7, 0.0, 0.7, 0.0]),
                  flying=[], swing=0.8, both=0.0, heel=np.array([0.0, 0.8]))
        st["queue"].clear()
    held = not st["stamped"] and t < 1.25
    black = not st["stamped"] and 1.25 <= t < 2
    if not st["stamped"] and t >= 2 or f.pad["stamp"].pressed:
        st["stamped"], st["both"] = True, 1.0
        st["heel"][:] = 1.0
        for i in range(4):
            clap(st, i)
    now = 0.0 if held else beats               # the dance stands still, the music doesn't

    # --- claps ---------------------------------------------------------------------------
    st["since"] += now
    asked = h.note or f.pad["rattle"].pressed or ear.snap and s.drive > 0.5
    if asked and not held and not black and st["since"] > (0.95 if s.drive > 0.5 else 1.8) and alive > 0.15:
        st["since"] = 0.0
        count = 4 if storm > 0.5 or s.opened > 64 else 2 if s.opened > 24 else 1
        if s.drive < 0.5:
            count = 2 if s.drops else 1
        st["queue"] = [[0.25 * i, (st["pair"] + i) % 4] for i in range(count)]
        st["pair"] = (st["pair"] + (count if count < 4 else 1)) % 4
    for one in st["queue"]:
        one[0] -= now
    for _, pair in [q for q in st["queue"] if q[0] <= 0]:
        clap(st, pair, s.drive > 0.4 or s.opened > 16)
    st["queue"] = [q for q in st["queue"] if q[0] > 0]
    st["open"] += (1 - st["open"]) * (1 - np.exp(-now / 0.35))
    st["hit"] *= np.exp(-now / 0.28)

    # --- heels ------------------------------------------------------------------------------
    st["heel"] *= np.exp(-now / 0.32)
    st["both"] *= np.exp(-now / 1.1)
    if ear.kick and storm > 0.3 and not held and not black:
        st["foot"] ^= 1
        st["heel"][st["foot"]] = 1.0
    if ear.beat and ear.beats % 16 == 0:
        st["way"] *= -1
    st["turn"] += (st["way"] - st["turn"]) * (1 - np.exp(-now / 0.5))
    st["spin"] += now * st["turn"] * (0.10 + 0.22 * s.drive + 0.25 * storm)
    st["circle"] += now * st["turn"] * 0.25
    goal = 0.22 + 0.30 * s.drive + 0.30 * storm + 0.25 * h.level * (1 - storm) + 0.3 * ear.lift
    st["swing"] += (goal - st["swing"]) * (1 - np.exp(-now / 1.0))
    scene = (s.scene + (s.drops > 1)) % 4 if storm > 0.05 else -1
    if held:
        scene = 1
    elif t < 32 and s.drops and scene == 1 and t < 10:
        scene = 0                              # the stamp needs a clear floor

    if black:
        return
    # --- the skirt: a hem that waves round the frame ---------------------------------------------
    much = (1 - storm) * alive * (0.30 + 0.45 * s.drive if s.opened > 16 or s.drive < 0.5 else 0.0)
    much = max(much, storm * (1.0 if scene in (1, 3) else 0.6 if scene == 0 else 0.0))
    full = storm if scene in (1, 3) else 0.0
    if much > 0.02:
        a = TAU * (2 * around - st["spin"])
        lean = 0.75 * np.sin(a) + 0.25 * np.sin(2 * a + 1.0 + 3 * st["spin"])
        hem = -0.35 + 0.35 * storm + 1.35 * st["swing"] * lean
        deep = 0.16 + 0.42 * full             # just an edge of cloth, until it flares
        on = np.flatnonzero((hem - y > -0.1) & (hem - y < deep))
        drop = (hem - y)[on]                   # below the hem
        cloth = np.clip(drop / 0.02, 0, 1) * (0.85 - 0.45 * np.clip(drop / deep, 0, 1))
        trim = np.clip(1.6 - np.abs(drop) / 0.06, 0, 1)
        dots = st["dots"][on] & (drop > 0) & (full > 0.3)
        red = (cloth * ~dots * k["skirt"] + 0.7 * trim) * much
        rgb[on] += c["scarlet"] * red[:, None] + c["ivory"] * (dots * much * (0.35 + 0.5 * ear.crack))[:, None]

    # --- two dancers, back to back, circling ------------------------------------------------------
    if scene == 2:
        gap = np.abs((around - st["circle"] / 2 + 0.5) % 1.0 - 0.5)
        other = 0.5 - gap
        tall = 1.0 - 0.5 * ear.thump           # they bend with each kick
        rgb[(gap < 0.075) & (y < tall)] += c["scarlet"] * storm
        rgb[(other < 0.075) & (y > -tall)] += c["ivory"] * (0.75 * storm)

    # --- heels on the floor ---------------------------------------------------------------------------
    if st["heel"].max() > 0.02 or st["both"] > 0.02:
        hit = st["heel"].astype(np.float32)[st["right"]] if scene in (-1, 0, 3) or held else np.zeros_like(y)
        hit = np.maximum(hit, np.float32(st["both"]))
        rise = -1 + 0.10 + (0.55 + 1.0 * st["both"]) * hit
        up = (y < rise) * ~st["floor"] * hit
        rgb += c["scarlet"] * ((st["floor"] * hit * 1.1 + up * 0.9) * max(storm, 0.3))[:, None]
        rgb += c["ivory"] * ((st["floor"]) * np.clip(hit - 0.6, 0, 1) * 1.6 * storm)[:, None]

    # --- arcs thrown from partner to partner ------------------------------------------------------------
    for one in st["flying"]:
        one[0] += now / 1.1
    st["flying"] = [one for one in st["flying"] if one[0] < 1.33]
    for age, corner in st["flying"]:
        idx, pos, lace = st["arcs"][corner]
        lo, hi = np.searchsorted(pos, (age - 0.32, age + 0.05))
        idx, pos, lace = idx[lo:hi], pos[lo:hi], lace[lo:hi]
        behind = age - pos
        body = (behind > 0) * np.clip(1 - behind / 0.32, 0, 1)
        rgb[idx] += c["scarlet"] * (body * lace * alive * (0.75 + 0.35 * storm))[:, None] + c["ivory"] * (np.clip(1.4 - np.abs(behind) / 0.03, 0, 1) * alive * 0.7)[:, None]
    rgb *= s.light

    # --- the castanets, last and brightest ---------------------------------------------------------------
    show = alive * s.hero_light * k["claps"]
    for i, pair in enumerate(PAIRS):
        hit, wide = st["hit"][i], st["open"][i]
        near = max(hit, 1 - wide) if not held else max(hit, 0.0)
        if near < 0.06:
            continue                           # an open pair waits in the dark for its turn
        jaw = 0.24 + 0.58 * wide
        for corner in pair:
            idx, r = st["shells"][corner]
            lo, hi = np.searchsorted(r, (0.0 if hit > 0.03 else jaw - 0.14, jaw + 0.14))
            idx, r = idx[lo:hi], r[lo:hi]
            shell = np.clip(1.6 - np.abs(r - jaw) / 0.085, 0, 1)
            palm = np.clip((0.34 - r) / 0.03, 0, 1)
            under = rgb[idx] * (1 - 0.8 * np.maximum(shell, palm * hit) * show)[:, None]
            under += c["wood"] * (shell * show * min(1.0, 1.6 * near) * (1 - hit))[:, None]
            rgb[idx] = under + c["ivory"] * ((shell * hit + palm * hit * 1.1) * show * 1.25)[:, None]
    f.light("rattle", c["ivory"], 0.3 + 0.7 * float(st["hit"].max()))
    f.light("stamp", c["scarlet"], 0.3 + 0.7 * float(st["heel"].max()))
