"""A huge auditorium after somebody has left. Eight rows of little amber seat lamps run along the
horizontals, a few still on, and two rose dots that used to sit together wait at far ends of the
house, glowing when she sings. In the breaks the seats fold up one by one while the pair creep
towards each other and stop short. At the drop every seat bangs down at once, then whole rows
clap down in choppy off beats with the pair hopping lost among them. Later a follow-spot hunts
for them, the crowd leaves a ring of empty chairs round them, and on the last drop they
finally sit side by side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Loud Places - Special Request VIP", "artist": "Jamie xx/Romy", "bpm": 124.74, "seconds": 369}
SWATCHES = {"lamp": "#ff9a1f", "low": "#b84300", "rose": "#ff1f6e", "spot": "#e8ecff", "aisle": "#3a1a9a"}
SEATS = 9
# Which rows bang down on each half beat: never the same one twice running
CHOP = ((0, 5, 6), (3,), (3, 6, 1), (4, 7), (), (2, 7, 4), (4, 1), (1, 6, 3), (0, 3, 5), (5, 6), (), (2, 4, 7), (7, 0), (), (1, 5, 2), (0, 2, 4, 6))


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    along_x = np.abs(at.x) < np.abs(at.z)
    along = np.where(along_x, at.x, at.z)
    row = (along_x * 1 + (at.y > 0) * 2 + np.where(along_x, at.z > 0, at.x > 0) * 4).astype(int)
    place = (along + 1) / 2 * SEATS
    seat = np.clip(place.astype(int), 0, SEATS - 1)
    rail = np.abs(at.y) > 0.70
    # where each seat is in the room
    who = row * SEATS + seat
    spot = np.array([p[rail & (who == i)].mean(axis=0) if (rail & (who == i)).any() else p[0] for i in range(8 * SEATS)])
    rng = cube.rng
    c = np.asarray(cube.corner_xyz)
    return {"hero": Hero("voice", 280, 900), "score": Score(), "at": at, "p": p, "rail": rail.astype(np.float32),
            "who": who, "off": np.abs(place - seat - 0.5).astype(np.float32), "spot": spot, "row": np.arange(72) // SEATS,
            "rank": rng.permutation(72) / 72.0, "glow": np.zeros(72), "down": np.zeros(72), "half": 0, "was": 0.0,
            "path": c[[0, 4, 6, 7]], "pair": [c[0].copy(), c[7].copy()], "sit": [4, 67], "u": 0.0, "step": 0, "bang": 0.0}


def on_path(path, u):
    k = min(2, int(u * 3))
    return path[k] + (path[k + 1] - path[k]) * (u * 3 - k)


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, p = st["hero"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["glow"][:] = 0
        st["u"] = 0.0
    storm = s.storm if s.drops else 0.0
    party = storm > 0.45
    last = s.drops >= 3
    rank, row = st["rank"], st["row"]

    # Half beats, only while there's a beat to hear
    half = a.beat >= 0.5
    tick = (half != st["was"]) and s.drive > 0.4
    st["was"] = half
    if tick:
        st["half"] += 1
    if s.drop:
        st["half"], st["bang"] = 0, 1.0
        st["glow"][:] = 0.9
        st["down"][:] = 1.0
    st["bang"] *= np.exp(-beats / 0.8)

    # --- who's sitting: a few lamps to begin with, more as the beat goes on, all for the drop
    scene = int(s.scene) % 4 if party else -1
    if party:
        crowd = 1.0
    elif s.drive > 0.4:
        crowd = min(0.62, 0.14 + s.opened / 320)
    else:
        crowd = 0.62 * (1 - min(1.0, s.calm / 44))  # folding up, seat by seat
    here = rank < crowd
    st["down"] += (here - st["down"]) * (1 - np.exp(-beats / 0.15))
    if tick and party:
        for r in CHOP[st["half"] % 16]:
            on = row == (r + scene * 3) % 8
            st["glow"][on] = 1.0
    elif tick and half == 0:
        # one row at a time answers the kick
        st["glow"][(row == (st["half"] // 2 * 3) % 8) & here] = 0.9
    if ear.snap and party:
        st["glow"][(rank * 7 + st["half"] * 0.37) % 1 < 0.10] = 1.0  # someone stands up
    st["glow"] *= np.exp(-beats / (0.62 if party else 0.45))

    # --- the pair
    if party:
        if h.note or (ear.beat and h.since > 1.2):
            st["step"] += 1
            for k in range(2):
                q = st["sit"][k]
                st["sit"][k] = (q // SEATS * SEATS + (q % SEATS + (2 if k else 7)) % SEATS)
            if st["step"] % 4 == 0:
                st["sit"][0], st["sit"][1] = (st["sit"][0] + 27) % 72, (st["sit"][1] + 45) % 72
        a_, b_ = st["sit"]
        if last:
            # together at last, moving along the front row side by side
            a_ = (st["step"] // 4 * SEATS * 3 + 3) % 72
            b_ = a_ + 1
        goal = [st["spot"][a_], st["spot"][b_]]
        st["u"], quick = 0.0, 0.10
    else:
        want = 0.40 * min(1.0, s.calm / 60) if s.drive < 0.5 else 0.0
        st["u"] += (want - st["u"]) * (1 - np.exp(-beats / 3))
        goal, quick = [on_path(st["path"], st["u"]), on_path(st["path"], 1 - st["u"])], 0.8
    near = []
    for k in range(2):
        st["pair"][k] = st["pair"][k] + (goal[k] - st["pair"][k]) * (1 - np.exp(-beats / quick))
        d = p - st["pair"][k].astype(np.float32)
        near.append(np.sqrt(np.einsum("ij,ij->i", d, d)))

    # --- the seats: a lamp when folded, a lit cushion when somebody's banged it down
    down, glow = st["down"], st["glow"].copy()
    base = 0.55 * down * (0.7 + 0.3 * ear.rumble) * (1 - 0.45 * storm)
    if scene == 2 or (last and party):
        for k in range(2):  # they've left a gap round the pair
            gap = np.linalg.norm(st["spot"] - st["pair"][k], axis=1)
            keep = np.clip((gap - 0.75) * 6, 0, 1)
            glow *= keep
            base = base * keep
    who = st["who"]
    wide = (0.12 + 0.33 * np.minimum(1, glow * 1.4))[who] * f.size
    shape = np.clip((wide - st["off"]) * 16 + 0.5, 0, 1) * st["rail"]
    bright = (base + glow * 1.0 * np.where(party, 1.0, 0.7))[who] * shape * alive
    warm = np.minimum(1, glow * 1.3)[who][:, None]
    rgb += (c["low"] + (c["lamp"] - c["low"]) * warm) * bright[:, None]

    # --- aisle lights walk down the posts, two steps at a time, once the room's going
    if party and scene != 2:
        climb = (st["at"].y + 1) * 4 + np.where(st["at"].quarter % 2, 1, -1) * st["half"] * 0.5
        step = (np.abs(climb % 4 - 2) < (0.32 if scene else 0.18)) * st["at"].post
        rgb += c["aisle"] * (step * storm * (0.5 + 0.8 * ear.crack) * alive)[:, None]
    # --- the follow-spot, looking in the wrong place
    if party and scene == 3 or s.drops and not party and s.drive > 0.5:
        turn = f.t / s.span / 8 * 2 * np.pi
        at = np.array([1.3 * np.sin(turn), 1.3 * np.sin(turn * 0.5 + 1), 1.3 * np.cos(turn * 1.5)], np.float32)
        d = p - at
        ring = np.sqrt(np.einsum("ij,ij->i", d, d))
        rgb += c["spot"] * (np.clip((0.55 - ring) * 14, 0, 1) * 0.6 * alive)[:, None]

    rgb *= s.light * (1 - 0.35 * h.shine * (not party))
    if s.since < 0.35:  # the bang itself is hard and warm, every cushion in the house
        rgb += c["lamp"] * (np.clip((0.43 - st["off"]) * 16, 0, 1) * st["rail"] * 0.12)[:, None]

    # --- rose, always on top
    size = (0.17 + 0.17 * h.level + (0.10 if party else 0)) * f.size
    hot = 0.75 + 0.5 * h.level
    for k in range(2):
        dot = np.clip((size - near[k]) * 22 + 0.5, 0, 1)
        halo = np.clip(1 - np.abs(near[k] - size - 0.22 - 0.5 * min(1, h.since / 1.2)) / 0.05, 0, 1) * max(0.0, 1 - h.since / 1.2)
        rgb *= (1 - dot)[:, None]
        rgb += c["rose"] * ((dot * hot + 0.7 * halo) * min(1.0, alive * 1.5) * s.hero_light)[:, None]
