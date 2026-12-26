"""A small dead star robs its big neighbour. A swollen apricot ball sits in one front corner, a hard white bead
in the corner diagonally across the front, and every kick tears a gulp of fire off the ball: it falls along
the frame, faster and faster, into a tightening blue-white whirl round the bead. The lead spins and widens
the whirl, the snare makes the wounded star flare. The bead fattens and the star shrinks until, at the drop,
the stolen skin goes off as a thick blue-white shell that blows clean through the star and leaves its embers
hanging. Then the pair swing round each other and steal harder. The second time both of them explode and the
two shells meet in the middle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02 - Nova (with Camo & Krooked)", "artist": "", "bpm": 172.0, "seconds": 276}
SWATCHES = {"apricot": "#ff8424", "fire": "#ff3a06", "bead": "#f2f7ff", "nova": "#5c9cff", "deep": "#1430ff"}
FRONT = np.array([(-1, 1, 1), (1, 1, 1), (1, -1, 1), (-1, -1, 1)], np.float32)  # the front corners in a ring


def ring(p):
    """A place on the front square, 0 to 4 going round it."""
    k, part = int(p // 1) % 4, p % 1.0
    return FRONT[k] + (FRONT[(k + 1) % 4] - FRONT[k]) * part


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("lead", 320, 1400), "score": Score(), "lane": at.lane.astype(np.float32),
            "p": np.stack((at.x, at.y, at.z), 1).astype(np.float32),
            "front": np.clip((at.z - 0.55) * 8, 0, 1).astype(np.float32),
            "gulps": [], "shells": [], "spin": 0.0, "boil": 0.0, "orbit": 0.0, "goal": 0.0, "fat": 0.2,
            "mass": 1.0, "flare": 0.0, "ember": 0.0, "wide": 0.0, "both": False,
            "seen_at": None, "field": None}


INKS = ("apricot", "fire", "bead", "nova", "deep")


def gap(p, there):
    d = p - there
    return np.sqrt(np.einsum("ij,ij->i", d, d)) * 0.5  # 1 is one edge of the cube


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["gulps"].clear(), st["shells"].clear()
        st.update(fat=0.2, mass=1.0, flare=0.0, ember=0.0, orbit=round(st["orbit"]) % 4)
        st["goal"] = st["orbit"]
    busy, big = s.drive > 0.5, s.storm > 0.45

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- what the music does to the pair
    if s.drop:
        st["shells"][:] = [[0.7, 1.0]]  # already as wide as the bead when it lands
        st["gulps"].clear()
        st["both"] = s.drops % 2 == 0
        st.update(fat=0.0, mass=-0.8, ember=1.0)
    elif ear.kick and busy or ear.beat and not busy and ear.beats % 4 == 0:
        st["gulps"] = st["gulps"][-3:] + [0.0]
        st["fat"] = min(1.0, st["fat"] + 0.02)
        st["mass"] *= 0.94
    if ear.snap and busy:
        st["flare"] = 1.0
        if big and s.since > 6:
            st["shells"] = st["shells"][-1:] + [[0.0, 0.0]]  # small eruptions off the bead
    if big and s.scene % 2 == 1 and ear.beat and ear.beats % 4 == 0:
        st["goal"] += way
    ease("orbit", st["goal"], 0.7)
    ease("mass", max(0.45, 1.0 - 0.45 * st["fat"]) if s.togo > 8 else 0.25, 3.0)
    ease("flare", 0.0, 0.45)
    ease("ember", 0.0, 3.5)
    ease("wide", 1.0 if big else 0.35 if busy else 0.0, 0.5)
    st["spin"] += way * beats * (0.2 + 0.5 * s.drive + 0.9 * h.level)
    st["boil"] += way * beats * (0.10 + 0.25 * s.drive)
    st["gulps"] = [a + beats / (3.2 if busy else 7.0) for a in st["gulps"] if a < 1.1]
    st["shells"] = [[a + beats, k] for a, k in st["shells"] if a < 4.5]

    p, lane = st["p"], st["lane"]
    if st["seen_at"] is None or abs(st["seen_at"] - st["orbit"]) > 0.002:  # only when the pair has moved
        bead, star = ring(st["orbit"]), ring(st["orbit"] + 2)
        near, far = gap(p, bead), gap(p, star)
        q = p - bead
        turn = np.arctan2(q[:, 1] - q[:, 2], q[:, 0] + 0.3 * q[:, 2]) / 6.2832 + 3.2 * np.sqrt(near)
        st["seen_at"], st["field"] = st["orbit"], (near, far, near / (near + far + 1e-4), turn.astype(np.float32))
    near, far, fall, turn = st["field"]  # fall is 0 at the bead, 1 at the star
    seen = st["front"] + (1 - st["front"]) * (st["wide"] * (lane < 0.5))  # it spreads to the back when the song does
    ink = np.zeros((len(INKS), len(p)), np.float32)
    apricot, fire, white, nova, deep = ink

    # --- the swollen star: a hard-sided ball whose skin boils in slow cells
    r = 0.24 + 0.32 * st["mass"] + (0.06 * ear.thump + 0.12 * st["flare"]) * (st["mass"] > 0)
    dim = alive * (1 - 0.25 * h.shine)
    if r > 0.02:
        ball = far < r
        cells = np.sin(far * 17 - float(12.57 * st["boil"])) + np.sin((p[:, 0] * 5 + p[:, 1] * 6 - p[:, 2] * 4) + float(6.283 * st["boil"]))
        apricot += (ball & (cells > -0.3)) * np.float32(dim * (0.55 + 0.3 * ear.rumble + 0.35 * st["flare"]))
        fire += (ball & (far > r - 0.08)) * np.float32(dim * 0.8)

    # --- the stream: a thin thread always, and a gulp for each kick that speeds up as it falls
    thread = ((fall * 9 + 0.35 * lane + float(st["spin"] * 1.6)) % 1.0 < 0.17) & (fall < 0.8) & (far > r)
    fire += thread * st["front"] * np.float32(alive * 0.45)
    for a in st["gulps"]:
        tail = fall - float(0.82 - 0.80 * a * a)
        length = 0.09 + 0.12 * a
        lump = (tail > 0) & (tail < length) & (far > r * 0.9)
        lump = lump * (1 - 0.75 / length * tail) * seen * np.float32(alive * (1.0 if busy else 0.6))
        apricot += lump * np.float32(1 - 0.35 * a)
        white += lump * np.float32(0.35 * a)

    # --- the skin going off
    for a, first in st["shells"]:
        reach = (0.62 if first else 0.42) * a
        thick = 0.34 if first else 0.10
        fade = float(np.clip((4.5 - a) / 2, 0, 1) if first else np.clip(1.25 - reach / 0.95, 0, 1))
        for d in ((near, far) if first and st["both"] else (near,)):
            depth = reach - d
            shell = (depth > 0) & (depth < thick)
            ink *= 1 - shell * np.float32(0.9 * fade)
            (apricot if d is far else nova)[:] += shell * (1 - 0.6 / thick * depth) * np.float32(fade * alive)
            white += (shell & (depth < 0.09)) * np.float32(fade * alive * 0.9)
            if first:  # torn rags behind the front, blue
                deep += ((depth >= thick) & (lane < 0.4)) * np.float32(fade * alive * 0.6)
    if st["ember"] > 0.05 and s.since > 1.5:
        fire += ((far < 1.1) & (lane < 0.3)) * np.float32(st["ember"] * alive * 0.6)
    rgb += ink.T @ np.stack([c[k] for k in INKS])
    rgb *= s.light

    # --- the hero: the whirl tightening round the bead, and the bead itself
    size = 0.22 + 0.14 * st["fat"] + 0.38 * h.level + 0.08 * s.drive
    power = alive * s.hero_light
    w = np.flatnonzero((near < size) & ((turn + float(st["spin"])) % 1.0 < 0.5))
    k = np.float32(power * (0.5 + 0.5 * h.level))
    rgb[w] = rgb[w] * (1 - k) + k * (c["nova"] + (c["bead"] - c["nova"]) * np.float32(0.6 * h.level))
    core = np.flatnonzero(near < 0.12 + 0.07 * st["fat"] + 0.03 * ear.thump)
    rgb[core] = rgb[core] * np.float32(1 - power) + c["bead"] * np.float32(power)
