"""The guess-the-face board. Every edge is a row of five little upright frames, brick red with cream
sides, and each question knocks a clattering batch of them flat until almost nobody is left. The lead is
the finger on the board: a warm yellow window that lights on one frame still standing. In the breakdown
and just before the drop, only one window is left. It turns out to be him: a side of the cube becomes a
huge yellow grin, mouth along the bottom rail and curling up the posts, eyes in the corners, and every flat
frame springs up with the same grin. The second time the grin hangs upside down from the top, with teeth.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mr. Bidigan (Total Science Remix)", "artist": "BCee", "bpm": 174, "seconds": 388}
SWATCHES = {"brick": "#d02a10", "cream": "#ffdca8", "yellow": "#ffb800", "blush": "#ff5a1c"}
ROW = 5
TILES = 12 * ROW


def setup(cube):
    at, rng = Place(cube), cube.rng
    p = cube.xyz
    tile = np.full(cube.n, TILES)          # the last place is "no frame here"
    u = np.zeros(cube.n, np.float32)       # 0 at the hinge, 1 at the far end of the frame
    where = np.zeros((TILES, 3), np.float32)
    for e in range(12):
        m = np.flatnonzero((at.edge == e) & ~cube.corners)
        axis = int(np.ptp(p[m], axis=0).argmax())
        v = (p[m, axis] + 0.94) / 1.88 * ROW
        k = np.clip(v.astype(int), 0, ROW - 1)
        tile[m], u[m] = e * ROW + k, (v - k)
        for j in range(ROW):
            where[e * ROW + j] = p[m[k == j]].mean(axis=0)
    u = np.where(tile < TILES, (u - 0.08) / 0.84, -9).astype(np.float32)
    real = (u >= 0) & (u <= 1)
    # the outside chords make the frame's two long sides
    outer = np.sort(np.abs(p), axis=1)[:, 1] > 1.25
    ends = np.minimum(u, 1 - u) < 0.17
    eyes = np.abs(u - 0.5) > 0.24          # a small face, read along the edge: eye, grin, eye
    small = real & (eyes & (np.abs(u - 0.5) < 0.40) | (np.abs(u - 0.5) < 0.13) & outer)
    faces = []
    x, y, z = (p / 1.35).T
    for side, off in ((z, x), (x, -z), (-z, -x), (-x, z)):
        faces.append((np.flatnonzero(side > 0.70), off, side))
    big = []
    for flip in (1, -1):
        for idx, off, side in faces:
            h, l = y[idx] * flip, np.abs(off[idx])
            low = h < -0.70
            path = np.where(low, l, np.where(l > 0.70, 1.0 + (h + 0.75), 9.0))
            eye = np.hypot(l - 0.86, h - 0.80)
            big.append((idx, path.astype(np.float32), eye.astype(np.float32), h.astype(np.float32),
                        (off[idx] * 1.0).astype(np.float32)))
    return {"hero": Hero("lead", 340, 760), "score": Score(), "at": at, "tile": tile, "u": u, "real": real,
            "ends": real & ends, "sides": real & outer & ~ends, "small": small, "where": where, "big": big,
            "up": np.ones(TILES, bool), "flat": np.zeros(TILES), "wait": np.zeros(TILES), "pick": 12,
            "glow": np.zeros(TILES + 1), "asked": 0, "mood": np.zeros(TILES), "open": 0.0, "side": 0,
            "blink": 0.0, "rest": 0, "odd": rng.random((8, TILES)), "chew": 0.0, "bounce": np.zeros(2)}


def ask(s, rng):
    """One question. Everyone it rules out goes down, one after another."""
    w, up = s["where"], s["up"]
    left = np.flatnonzero(up)
    s["asked"] += 1
    if len(left) <= 5:
        s["rest"] += 1
        if s["rest"] >= 2:                 # new game: they all come back up in a ripple
            up[:] = True
            s["wait"] = (w[:, 1] + 1.3) * 0.7
            s["rest"] = 0
        return
    q = s["asked"] % 5
    trait = (w[:, 0], w[:, 1], w[:, 2], s["odd"][s["asked"] % 8], w[:, 0] * w[:, 2])[q]
    order = trait if s["asked"] % 2 else -trait
    cut = np.median(order[left])
    out = up & (order > cut)
    out[s["pick"]] = False
    up &= ~out
    n = np.flatnonzero(out)
    line = np.argsort(w[n] @ np.array([1.0, 0.6, 0.35]))
    s["wait"][n[line]] = np.linspace(0, 1.6, len(n))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["up"][:] = True
        st["wait"][:] = st["glow"][:] = 0
        st["open"] = 0.0
    storm = s.storm if s.drops else 0.0
    party = storm > 0.6
    second = s.drops > 1 and s.drops % 2 == 0

    # --- the questions -----------------------------------------------------------------------
    if s.drop:
        st["open"], st["side"] = 0.0, int(np.abs(st["where"][st["pick"]] @ np.array(
            [[0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0]]).T - 1.2).argmin())
        far = np.linalg.norm(st["where"] - st["where"][st["pick"]], axis=1)
        st["up"][:] = True
        st["flat"][:] = 1.0
        st["flat"][st["pick"]] = 0.0
        st["wait"] = 0.6 + far * 0.9
    elif ear.beat and s.since > 7:
        if ear.beats % (8 if party else 4) == 0:
            ask(st, rng)
        if party and ear.beats % 4 == 0:
            st["side"] = (st["side"] + (1 if s.scene % 2 == 0 else 2)) % 4
            st["open"] = 0.25
    if s.calm > 6 and s.calm - beats <= 6 or s.togo < 8 and st["up"].sum() > 1:
        st["wait"] = np.where(st["up"], rng.random(TILES) * 4, st["wait"])
        st["up"][:] = False
        st["up"][st["pick"]] = True
    st["wait"] = np.maximum(st["wait"] - beats, 0)
    go = st["wait"] <= 0
    to = np.where(st["up"], 0.0, 1.0)
    st["flat"] = np.where(go, st["flat"] + np.clip(to - st["flat"], -beats / 0.35, beats / 0.35), st["flat"])
    moving = np.append(np.abs(to - st["flat"]) * go > 0.01, False)
    flat = np.append(st["flat"], 1.0)

    # --- the board ---------------------------------------------------------------------------
    tile, u = st["tile"], st["u"]
    reach = 1 - flat[tile] ** 2            # how much of the frame is still standing up from its hinge
    shown = st["real"] & (u <= reach)
    lip = shown & (reach - u < 0.16) & moving[tile]
    st["bounce"] *= np.exp(-beats / 0.5)
    if ear.beat:
        st["bounce"][ear.beats % 2] = 1.0
    knock = 0.65 + 0.35 * st["bounce"][tile % 2]
    calm = 1 - 0.55 * (s.drive < 0.4)
    board = (1 - storm) * alive * calm
    rgb += c["brick"] * ((st["ends"] & (shown | (u < 0.05))) * knock * (0.10 + 0.90 * shown) * board)[:, None]
    rgb += c["cream"] * (st["sides"] & shown)[:, None] * (0.34 * board)
    rgb += c["cream"] * (lip * (0.9 * alive * (0.4 + 0.6 * (1 - storm))))[:, None]

    # everyone who was flat has the same face now, laughing in two halves
    if storm > 0.02:
        jig = st["bounce"][(tile // ROW + tile) % 2]
        laugh = (0.16 + 0.55 * jig) * storm * alive
        crowd = shown & st["small"]
        rgb += c["blush"] * (crowd * laugh)[:, None]

    # --- the big grin ------------------------------------------------------------------------
    if storm > 0.05:
        st["open"] = min(1.0, st["open"] + beats * (0.7 if s.since < 3 else 1.6))
        st["chew"] += ((0.55 + 0.45 * max(ear.rumble, ear.thump)) - st["chew"]) * (1 - np.exp(-f.dt / 0.06))
        st["blink"] = 1.0 if ear.snap else st["blink"] * np.exp(-beats / 0.35)
        both = s.scene % 4 == 2 and s.since > 8
        for j in range(2 if both else 1):
            idx, path, eye, high, off = st["big"][(st["side"] + 2 * j) % 4 + 4 * second]
            wide = 1.72 * st["open"] * (st["chew"] if s.since > 2 else 1.0)
            mouth = np.clip((wide - path) * 14, 0, 1)
            if second:                     # teeth
                mouth = mouth * np.where((path * 6 + 0.5) % 1.0 < 0.78, 1.0, 0.06)
            lid = high > 0.80 + 0.5 * (1 - st["blink"]) - 0.35
            looks = (eye < 0.27 * min(1.0, st["open"] * 2)) * np.where(lid, 1 - 0.8 * st["blink"], 1.0)
            rgb[idx] *= (1 - np.clip(mouth + looks, 0, 1) * 0.9)[:, None]
            rgb[idx] += c["yellow"] * (mouth * storm * alive * 0.95)[:, None]
            rgb[idx] += c["cream"] * (looks * storm * alive)[:, None]
    rgb *= s.light

    # --- the finger on the board: the lead lights one window that's still standing -------------
    st["glow"] *= np.exp(-beats / 0.45)
    if h.note and not s.togo < 8:
        left = np.flatnonzero(st["up"])
        if len(left):
            want = -1.2 + 2.4 * h.pitch
            score = np.abs(st["where"][left, 1] - want) + 0.7 * rng.random(len(left)) + 3 * (left == st["pick"])
            st["pick"] = int(left[score.argmin()])
    alone = s.calm > 6 or s.togo < 8
    if h.on or alone:
        floor = 0.45 + 0.55 * h.level if alone else h.level
        st["glow"][st["pick"]] = max(st["glow"][st["pick"]], floor)
    st["glow"][TILES] = 0
    warm = st["glow"][tile] * st["real"] * alive * (1 - 0.35 * storm)
    face = np.where(st["small"] | st["ends"], 1.0, 0.30)
    light = max(s.hero_light, 0.55 if s.togo < 8 else 0.0)   # he's the one left when it all goes dark
    rgb *= (1 - 0.8 * np.clip(warm, 0, 1))[:, None]
    rgb += c["yellow"] * (warm * face * light * 1.2)[:, None]
    rgb += c["cream"] * (warm * st["small"] * light * 0.4)[:, None]
