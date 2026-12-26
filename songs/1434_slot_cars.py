"""A slot-car track, raced in front of the crowd. Two cars with tiny headlights, one orange and one ice blue, whip
round grooves in the edges, lighting the slot studs ahead and leaving hot rubber behind; a second track runs the
same race dimmer at the back. Every growl makes the orange one swerve into the other groove, the snare flashes the
red and white kerbs, and at each corner the tail swings out wide along the edge the track doesn't use. On the drop
the orange car takes a bend too fast, leaves the rail and spins right across the cube, its headlights sweeping the
frame inside the flat ring of its own skid, then slams down in the wrong groove and drives at the blue one head on.
The next crash takes both cars off.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Swerve It", "artist": "Bou/Camo & Krooked/Mefjus/Mila Falls/P Money/D Double E", "bpm": 175,
        "seconds": 167}
SWATCHES = {"orange": "#ff5a00", "ice": "#2f9dff", "lamp": "#fff0cf", "brake": "#ff0a18", "stud": "#5b6cff"}
LOOPS = ((1, 3, 7, 5), (1, 3, 7, 5, 4, 0), (3, 7, 5, 4, 6, 2))   # corners. All of them race along the front
TWINS = (1, 1, 4)                                 # the way each one is mirrored for the second track
AXES = (4, 2, 1)


def deepest(cube, use):
    """How far each light is from the nearest corner along the frame, for the stripes on the kerbs."""
    return np.abs(np.abs(cube.xyz[use]) - 1.3).sum(axis=1)


def setup(cube):
    at, p = Place(cube), cube.xyz
    side = np.sort(np.abs(p), axis=1)
    groove = (side[:, 1] > 1.15).astype(int)      # 0 the inside chords, 1 the outside ones
    tracks = []
    for loop, flip in zip(LOOPS, TWINS):
        n = len(loop)
        lap = np.full(cube.n, -99.0, np.float32)
        far = np.zeros(cube.n, np.float32)
        spill = []
        for twin in (0, 1):
            new = np.full(cube.n, -99.0, np.float32)
            ring = [v ^ (flip * twin) for v in loop]
            for j, a in enumerate(ring):
                b, z = ring[(j + 1) % n], ring[j - 1]
                idx, along = cube.route(a, b)
                keep = ~cube.corners[idx]
                new[idx[keep]] = j + along[keep]
                k = cube.corner[a]                # round the bend: in along one axis, out along the other
                on, off = AXES.index(a ^ b), AXES.index(a ^ z)
                deep = np.abs(p[k] - cube.corner_xyz[a]) / 2.6
                new[k] = j + (deep[:, on] - deep[:, off]) * 0.9
                if not twin:
                    idx, along = cube.route(a, a ^ 7 ^ (a ^ b) ^ (a ^ z))
                    half = along < 0.62
                    spill.append((idx[half], along[half]))
            free = (lap < -50) & (new > -50)
            lap[free], far[free] = new[free], 0.6 if twin else 1.0
        use = np.flatnonzero(lap > -50)
        lap = lap[use] % n
        stud = ((lap * 8) % 1.0 < 0.30) & ~cube.corners[use]
        kerb = cube.corners[use] * far[use] * 0.9
        red = np.floor(deepest(cube, use) * 14) % 2 == 0
        tracks.append((n, use, lap, groove[use], stud, spill, far[use], kerb, red, cube.top[use]))
    return {"hero": Hero("stab", 260, 1900), "score": Score(), "at": at, "tracks": tracks, "loop": 0,
            "pos": np.array([0.0, 3.0]), "way": np.array([1.0, 1.0]), "lane": np.array([1.0, 0.0]),
            "to": np.array([1, 0]), "kick": np.zeros(2), "skids": [], "fly": 99.0, "off": np.zeros((2, 3)),
            "aim": np.zeros((2, 3)), "land": 9.0, "spin": 0.0, "both": False, "act": -1, "turn": 0, "spot": np.zeros((2, 3))}


def place(cube, loop, pos):
    a = LOOPS[loop][int(pos) % len(LOOPS[loop])]
    b = LOOPS[loop][(int(pos) + 1) % len(LOOPS[loop])]
    return cube.corner_xyz[a] + (cube.corner_xyz[b] - cube.corner_xyz[a]) * (pos % 1.0)


def crash(st, cube, both):
    st["fly"], st["both"] = 0.0, both
    half = len(LOOPS[st["loop"]]) / 2             # it comes down on the far side of the track
    for i in range(2):
        st["off"][i] = place(cube, st["loop"], st["pos"][i])
        st["aim"][i] = place(cube, st["loop"], st["pos"][i] + half)


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["skids"], st["fly"], st["land"], st["act"] = [], 99.0, 9.0, -1
        st["way"][:] = 1.0
    storm = max(s.storm, 0.9 * s.drive) if s.drops else 0.0      # flat out whenever the drums are
    if s.togo < 8:                                # brakes on: the track goes dark before the bend
        storm *= s.togo / 8
    hold = np.clip(s.togo / 8, 0.25, 1)

    if s.drop:
        crash(st, cube, s.drops % 2 == 0)
        st["act"] = 0
    elif s.scene != st["act"] and st["fly"] > 90 and ear.beat:
        st["act"] = s.scene
        if storm > 0.6:                           # every eight bars somebody loses it again
            crash(st, cube, s.scene % 2 == 0)
        else:
            pos = st["pos"].copy()
            st["loop"] = (st["loop"] + 1) % len(LOOPS)
            st["pos"], st["skids"] = pos % len(LOOPS[st["loop"]]), []
    n, use, lap, groove, stud, spill, far, kerb, red_kerb, high = st["tracks"][st["loop"]]

    # --- driving ------------------------------------------------------------------------------
    if h.note:
        st["to"][0] ^= 1                          # swerve it
        st["kick"][0] = 1.0
    if ear.snap:
        st["to"][1] ^= 1
        st["kick"][1] = 1.0
    st["kick"] *= np.exp(-beats / 0.5)
    st["lane"] += (st["to"] - st["lane"]) * (1 - np.exp(-beats / 0.07))
    flying = st["fly"] < 4.0
    pace = (0.34 + 0.22 * s.drive + 0.34 * storm) * np.array([1.0, 0.93]) + st["kick"] * np.array([0.75, 0.45])
    pace *= (0.35 + 0.65 * alive)
    gone = np.array([flying, flying and st["both"]])
    was = st["pos"].copy()
    st["pos"] = st["pos"] + st["way"] * pace * beats * ~gone
    for i in range(2):
        a, b = np.floor(was[i]), np.floor(st["pos"][i])
        if a != b and not gone[i]:                # through a corner: the tail goes wide
            st["skids"].append([0.0, int(max(a, b)) % n, i])
    st["pos"] %= n

    # --- the track: studs, seen only in somebody's headlights -----------------------------------
    glow = np.full(len(use), 0.09 + 0.10 * ear.thump + 0.50 * storm ** 2 * ear.thump, np.float32)
    glow *= far > 0.9                             # the kick lights the front track only
    paint = np.zeros((5, len(use)), np.float32)   # orange, ice, lamp, brake, stud
    dim = 1 - 0.45 * h.shine
    for i, (_, tail) in enumerate((("orange", 0.45 + 0.4 * h.level + 0.55 * storm ** 3), ("ice", 0.55 + 0.55 * storm ** 3))):
        gap = ((lap - st["pos"][i]) * st["way"][i]) % n
        ahead = np.where(gap > n / 2, gap - n, gap)
        rubber = np.clip(1.25 - (n - gap) / 1.6, 0, 1) * (np.abs(groove - st["lane"][i]) < 0.5)
        paint[i] += rubber * ((0.08 + 0.20 * storm) * hold * alive)
        if gone[i]:
            continue
        mine = np.clip(1 - 1.6 * np.abs(groove - st["lane"][i]), 0, 1)
        beam = np.clip(1 - ahead / 0.95, 0, 1) * (ahead > 0.05)
        glow += beam * 0.55
        behind = -ahead
        streak = (behind >= 0) & (behind < tail)
        body = streak * np.clip(1 - behind / tail, 0, 1) ** (1.3 - 0.7 * storm) * mine
        nose = np.abs(ahead) < 0.055
        level = (0.75 + 0.45 * h.level) if i == 0 else 0.8 * dim
        paint[i] += body * (level * alive)
        paint[2] += nose * (0.35 + 0.65 * mine) * (alive * (1.0 if i == 0 else dim))
        red = (np.abs(behind - tail) < 0.03) & (mine > 0.5)
        paint[3] += red * (alive * 0.8)
    paint[4] += glow * stud * (alive * hold)
    flag = kerb * (high == st["to"][1]) * (ear.crack * (0.25 + 0.75 * storm) * alive)   # the snare: kerbstones,
    paint[3] += flag * red_kerb                                                       # the top bends, then the low
    paint[2] += flag * ~red_kerb
    inks = np.stack([c[k] for k in ("orange", "ice", "lamp", "brake", "stud")]).astype(np.float32)
    rgb[use] += (paint * far).T @ inks

    # --- tails swinging out ----------------------------------------------------------------------
    for skid in st["skids"]:
        skid[0] += beats
        idx, along = spill[skid[1]]
        far = 0.55 * np.sin(np.pi * min(1.0, skid[0] / 0.85)) ** 0.7
        lit = (along < far) * (0.35 + 0.65 * (along > far - 0.10))
        rgb[idx] += c[("orange", "ice")[skid[2]]] * (lit * alive * (1.0 if skid[2] == 0 else 0.7 * dim))[:, None]
    st["skids"] = [k for k in st["skids"] if k[0] < 0.85][-6:]

    # --- off the rail ------------------------------------------------------------------------------
    if flying:
        t = st["fly"] / 4.0
        st["spin"] += beats * 2 * np.pi * (0.62 - 0.25 * t)
        for i in range(1 + st["both"]):
            sign = 1 - 2 * i
            here = (st["off"][i] * (1 - t) + st["aim"][i] * t) * 0.92
            here = here + np.array([0, 0.5 * sign * np.sin(np.pi * t), 0])
            turn = st["spin"] * sign + i * 1.6
            q = turned(cube.xyz, yaw=turn, pitch=np.pi / 2 - 0.25 * np.sin(turn * 0.5), at=here)
            wide, deep = np.hypot(q[:, 0], q[:, 2]), q[:, 1]
            front = (deep > 0) & (wide < 0.45 * deep)
            back = (deep < 0) & (wide < -0.28 * deep)
            blade = np.abs(q[:, 0]) < 0.17       # the skid it tears: a flat ring tumbling with it
            near = wide * wide + deep * deep < 0.1
            name = ("orange", "ice")[i]
            rgb[front] += (c[name] * 0.85 + c["lamp"] * 0.15) * alive
            rgb[back] += c["brake"] * alive
            rgb[blade] += c[name] * (alive * (0.75 + 0.35 * ear.thump))
            rgb[near] += c["lamp"] * alive
        st["fly"] += beats
        if st["fly"] >= 4.0:                      # down again: wrong groove, wrong way
            st["fly"], st["land"] = 99.0, 0.0
            for i in range(1 + st["both"]):
                st["pos"][i] = (st["pos"][i] + n / 2) % n
                st["way"][i] = -st["way"][i]
            st["to"][0] = st["to"][1]
            st["spot"] = st["aim"] if st["both"] else st["aim"][[0, 0]]
    if st["land"] < 2.0:                          # sparks fly along the frame from where it hit
        far = np.minimum(*(np.linalg.norm(cube.xyz - spot, axis=1) for spot in st["spot"]))
        ring = np.abs(far - 0.2 - 1.5 * st["land"] ** 0.7)
        spark = (ring < 0.16) * (st["at"].grain > 0.45) * (1 - st["land"] / 2.0)
        rgb += c["lamp"] * (spark * alive)[:, None]
        st["land"] += beats
    rgb *= max(s.light, 0.0)
