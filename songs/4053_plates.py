"""Settling the bet about whether a horse ever flies, one photograph at a time.

White threads hang across a chalk track. Each sung syllable snaps one: the broken ends race apart
and a bay horse is left frozen on the face behind, back along the top rail, legs down the posts,
hooves on the floor rail. Hoofbeats knock chalk off the track. In the chorus the plates play in
order and she runs the top rail right round the cube, feet drumming on the floor rail below and
legs flickering down each post she passes, under a sky that comes down peach. When the
band goes home the one plate with no feet down stays up, and the track falls out from under her.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Horses - Remastered", "artist": "Daryl Braithwaite", "bpm": 187.96, "seconds": 256}
SWATCHES = {"bay": "#d2480a", "mane": "#ffd9a0", "chalk": "#dfe9ff", "peach": "#ff7d55", "dusk": "#3a2a78"}
PLATES = 8
FLYING = 4  # the plate with every hoof off the ground
THREADS = np.array([-0.62, -0.31, 0.0, 0.31, 0.62], np.float32)
ORDER = (0, 1, 0, 3, 0, 2)  # the front gets every other photograph


def horse(u, v, plate, chord):
    """Coat and pale parts of one plate, in a face's own coordinates (-1 to 1, she faces +u)."""
    turn = 2 * np.pi * plate / PLATES
    air = plate == FLYING
    top, low = v > 0.72, v < -0.72
    # The back: long at full stretch, bunched up when the feet are under her
    middle, reach = 0.22 * np.sin(turn), 0.44 + 0.22 * np.cos(turn)
    coat = top & (np.abs(u - middle) < reach) & (np.abs(u) < 0.72)
    pale = np.zeros(len(u), bool)
    for side, late in ((1, 0.0), (-1, 2.6)):  # forelegs, then hind legs
        for outer in (0, 1):
            leg = chord & (u * side > 0.70) & ((u * side > 0.86) == bool(outer)) & (v < 0.72)
            lift = 0.5 - 0.5 * np.cos(turn + late + 1.3 * outer)
            hoof = 0.05 + 0.3 * outer if air else -1.05 + 1.7 * lift
            coat |= leg & (v > hoof) & (np.abs(v - 0.5 * (0.7 + hoof)) > 0.05)
            pale |= leg & (v > hoof) & (v < hoof + 0.10)
            if hoof < -0.7:  # planted: the foot shows on the floor rail
                foot = side * (0.60 - 0.36 * outer) - 0.12 * np.sin(turn)
                coat |= low & (np.abs(u - foot) < 0.13)
    pale |= chord & (u > 0.70) & (v > 0.68)  # head
    coat |= chord & (u < -0.70) & (v > 0.68) & (plate % 4 != 2)  # rump
    return (coat & ~pale).astype(np.float32), pale.astype(np.float32)


def setup(cube):
    g = Place(cube)
    sides = ((g.z, g.x), (g.x, -g.z), (-g.z, -g.x), (-g.x, g.z))  # front, right, back, left
    coat = np.zeros((4, PLATES, cube.n), np.float32)
    pale = np.zeros_like(coat)
    along = np.zeros((4, cube.n), np.float32)
    face = np.zeros((4, cube.n), np.float32)
    for k, (depth, u) in enumerate(sides):
        on = np.flatnonzero(depth > 0.70)
        along[k], face[k, on] = u, 1
        for p in range(PLATES):
            coat[k, p, on], pale[k, p, on] = horse(u[on], g.y[on], p, depth[on] > 0.88)
    rail = np.abs(g.y) > 0.72
    ring = np.zeros(cube.n, np.float32)  # 0 to 4 round the sides, the front is 0 to 1
    for k, (depth, u) in enumerate(sides):
        mine = depth >= np.maximum(np.abs(u), 0) - 1e-6
        ring[mine] = k + (u[mine] + 1) / 2
    thread = np.stack([(np.abs(along[:, :] - t) < 0.022) * face * rail for t in THREADS], 1).astype(np.float32)
    return {"hero": Hero("voice", 280, 1250), "score": Score(), "at": g, "coat": coat, "pale": pale,
            "along": along, "face": face, "rail": rail.astype(np.float32), "thread": thread,
            "low": (g.y < -0.72).astype(np.float32), "whole": np.ones((4, 5), np.float32),
            "plate": [1, 3, 6, 5], "glow": np.array([1.0, 0.4, 0.4, 0.4]), "shots": 0, "wait": 0.0,
            "snaps": [], "step": 0, "hoof": 0.0, "ring": ring, "at_ring": 0.5, "stride": 0.0, "scroll": 0.0, "crack": 0.0, "dust": 0.0, "sky": 0.0, "gone": 0.0, "run": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["snaps"].clear()
        st["whole"][:] = 1
        st["glow"][:] = (1.0, 0.4, 0.4, 0.4)
        st.update(sky=0.0, gone=0.0, run=0.0, shots=0)
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))

    running = s.storm > 0.5 and s.drive > 0.4
    st["run"] = run = ease(st["run"], float(running), 0.5 if running else 4.0)
    leaving = bool(s.drops) and s.calm > 14 and s.togo > 60 and not running
    st["gone"] = gone = ease(st["gone"], float(leaving), 7.0 if leaving else 1.0)
    st["sky"] = ease(st["sky"], max(run * min(1.0, 0.55 + 0.15 * s.drops), gone), 1.0 if running else 6.0)
    st["hoof"] = 1.0 if ear.kick else st["hoof"] * np.exp(-beats / 0.9)
    st["crack"] = 1.0 if ear.snap and s.drive > 0.3 else st["crack"] * np.exp(-beats / 0.8)
    st["dust"] = max(st["hoof"], st["dust"] * np.exp(-beats / 2.5))

    # --- the photographs ---------------------------------------------------------
    st["wait"] += beats
    if (h.note and st["wait"] > 1.4 or st["wait"] > 8 and ear.beat) and not leaving:
        side = ORDER[st["shots"] % len(ORDER)]
        whole = np.flatnonzero(st["whole"][side] > 0.5)
        if not len(whole):  # string up a new row
            st["whole"][side] = 1
            whole = np.arange(5)
        n = int(whole[0])
        st["whole"][side, n] = 0
        st["snaps"] = st["snaps"][-4:] + [[0.0, side, float(THREADS[n])]]
        if not running:
            st["plate"][side] = (st["plate"][side] + 3) % PLATES
            st["glow"][side] = 1.3
        st["shots"] += 1
        st["wait"] = 0.0
    if running and ear.beat:  # played in order, each side one plate behind the last
        st["step"] += -1 if f.reverse else 1
        st["plate"][0] = st["step"] % PLATES
    if leaving:
        st["plate"][0] = FLYING
    # Between choruses: the front, and the last one taken beside it. In the chorus they all go free.
    goal = np.array([0.95, 0.05, 0.05, 0.05]) * (1 - run)
    goal[0] = max(goal[0], gone)
    st["glow"] += (goal - st["glow"]) * (1 - np.exp(-beats / np.array([1.5, 5, 5, 5])))
    coat, pale = np.zeros(g.n, np.float32), np.zeros(g.n, np.float32)
    for k in range(4):
        p, b = st["plate"][k], float(st["glow"][k])
        if b > 0.06:
            np.maximum(coat, st["coat"][k, p] * b, out=coat)
            np.maximum(pale, st["pale"][k, p] * b, out=pale)
    if run > 0.03:  # three of her, evenly spaced, so one is always passing the crowd
        st["at_ring"] = (st["at_ring"] + way * beats * (0.26 + 0.05 * min(3, s.drops))) % 4
        st["stride"] += way * beats / 4
        d = (st["ring"] - st["at_ring"] + 0.667) % 1.3333 - 0.667
        turn = 2 * np.pi * st["stride"]
        reach = 0.27 + 0.05 * np.cos(turn)
        body = (g.y > 0.72) & (np.abs(d) < reach)
        for where, late in ((0.25, 0.0), (0.16, 1.2), (-0.16, 2.9), (-0.25, 4.0)):
            swing = turn + late
            hoof = -1.05 + 1.1 * max(0.0, np.sin(swing))
            near = np.abs(d - where - 0.05 * np.cos(swing)) < 0.05
            body |= near & (g.y > hoof) & (g.post | (g.y < -0.72))
        head = (g.y > 0.62) & (d >= reach) & (d < reach + 0.11)
        np.maximum(coat, body * run, out=coat)
        np.maximum(pale, head * run, out=pale)
    empty = 1 - np.minimum(1, 3 * (coat + pale))

    # --- track and sky -----------------------------------------------------------
    low = st["low"]
    fall = np.clip((0.25 + g.grain * 0.6 - gone) * 6, 0, 1)  # the ground goes in crumbs
    st["scroll"] = (st["scroll"] + way * beats * (0.05 + 0.75 * run)) % 1  # furrows, rushing back under her
    furrow = ((st["ring"] * 6 + st["scroll"]) % 1 < 0.42) * (0.18 + 0.82 * st["face"][0])
    pounding = 0.06 + 0.55 * st["hoof"] * s.drive
    rgb += c["chalk"] * (low * furrow * empty * fall * pounding * alive)[:, None]
    puff = (g.y < -0.70 + 0.75 * (1 - st["dust"]) + 0.15) * (g.y > -0.72) * (g.grain > 0.85)
    rgb += c["chalk"] * (puff * empty * 0.5 * st["dust"] * s.drive * (1 - gone))[:, None]
    sky = st["sky"]
    if sky > 0.01:
        line = 0.75 - (0.55 + 0.12 * min(3, s.drops) + 0.12 * st["hoof"]) * sky  # it comes down the posts
        up = np.clip((g.y - line) * 12, 0, 1) * (g.post | (g.y < 0.72) | (gone > 0.3))
        rgb += (c["peach"] * 0.9 + (c["dusk"] - c["peach"] * 0.9) * np.clip(0.55 - 0.5 * g.y, 0, 1)[:, None]) * (
            up * empty * (0.15 + 0.62 * sky + 0.20 * st["crack"] * run) * alive)[:, None]
    # The numbered boards behind her, shaken by the snare
    board = np.abs((g.y * 4) % 1.0 - 0.5) < 0.07
    rgb += c["dusk"] * (board * g.post * empty * (0.25 + 0.9 * st["crack"]) * (1 - run) * (1 - gone) * alive)[:, None]

    # --- threads -------------------------------------------------------------------
    taut = np.tensordot(st["whole"], st["thread"], axes=((0, 1), (0, 1)))
    rgb += c["chalk"] * (np.minimum(1, taut) * 0.8 * (1 - 0.8 * run) * (1 - gone) * alive)[:, None]
    rgb *= s.light

    # --- the horse -------------------------------------------------------------------
    voice = 0.62 + 0.38 * h.level
    rgb += c["bay"] * (coat * voice * alive * s.hero_light)[:, None]
    rgb += c["mane"] * (pale * (0.45 + 0.45 * h.level) * alive * s.hero_light)[:, None]
    for snap in st["snaps"]:
        snap[0] += beats
        if snap[0] > 2:
            continue
        away = np.abs(st["along"][snap[1]] - snap[2])
        end = np.abs(away - 1.1 * snap[0]) < 0.07 * f.size
        rgb += c["chalk"] * (end * st["rail"] * st["face"][snap[1]] * (1 - snap[0] / 2) * alive * s.hero_light)[:, None]
