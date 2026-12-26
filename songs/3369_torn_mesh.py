"""One torn mesh in a net. Grey-green cords cross every beam in diamonds and are winched in from the corners, kick
by kick, until hardly a gap is left; one slim rose-silver fish noses along the front from gap to gap with every
phrase of the voice, and now and then a frayed diamond low in a front corner shows clear blue. The drop is her
finding it: the net snaps shut on nothing, and she streaks round the front with a long wake unrolling behind, the
net's diamonds turned into ripples that open from her on every kick, over a swelling turquoise tide. From the second
drop on another fish is out too, and they pass each other head on. When the beat goes, the net comes back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Escape (Extended Mix)", "artist": "Kaskade, deadmau5, Kx5, Hayla", "bpm": 126, "seconds": 314}
SWATCHES = {"cord": "#5c9468", "taut": "#c8ffd0", "fish": "#ffb4c0", "rose": "#ff4a78", "sea": "#00d8c8",
            "deep": "#0048c0", "foam": "#d8fff6"}
RING = (1, 3, 7, 5)                       # the corners of the front face, in order
AXES = (4, 2, 1)
HOLE = np.array([1.0, -1.0, 1.0])         # the frayed diamond, low on the crowd's side


def setup(cube):
    at, p = Place(cube), np.abs(cube.xyz)
    lap = np.full(cube.n, -99.0, np.float32)
    for flip in (0, 1):                   # the front face, and its reflection at the back
        ring = [v ^ flip for v in RING]
        for j, a in enumerate(ring):
            b, z = ring[(j + 1) % 4], ring[j - 1]
            idx, along = cube.route(a, b)
            keep = ~cube.corners[idx]
            lap[idx[keep]] = j + along[keep]
            k = cube.corner[a]
            deep = np.abs(cube.xyz[k] - cube.corner_xyz[a]) / 2.6
            lap[k] = j + (deep[:, AXES.index(a ^ b)] - deep[:, AXES.index(a ^ z)]) * 0.9
    use = np.flatnonzero(lap > -50)
    along = p.min(axis=1)                 # metres from the middle of the beam
    across = p.sum(axis=1) - along - 2.45
    xyz = np.stack((at.x, at.y, at.z)).astype(np.float32)
    hole = np.abs(xyz - HOLE[:, None]).sum(axis=0)
    return {"hero": Hero("voice", 250, 1300), "score": Score(), "at": at, "xyz": xyz, "use": use, "lap": (lap[use] % 4).astype(np.float32),
            "far": np.where(at.z[use] > 0, 1.0, 0.4).astype(np.float32), "strip": across[use].astype(np.float32), "across": across.astype(np.float32),
            "along": along.astype(np.float32), "hole": hole, "lace": np.flatnonzero(cube.diagonals & (at.y > 0) & (at.z > 0)),
            "open": False,
            "tight": 0.0, "winch": 0.0, "haul": 0.0, "fish": 0.5, "goal": 0.5, "tries": 0, "way": 1.0,
            "dart": 0.0, "swim": 0.0, "tide": -0.6, "ripples": [], "odd": 0,
            "near": np.clip(0.75 + 0.5 * at.z, 0, 1).astype(np.float32), "peek": 0.0}


def where(pos):
    """The spot on the front face this far round it, in the cube's -1 to 1."""
    j, k = int(pos) % 4, pos % 1.0
    sign = [np.array([1 if v & bit else -1 for bit in AXES], float) for v in (RING[j], RING[(j + 1) % 4])]
    return sign[0] + (sign[1] - sign[0]) * k


def swimmer(st, pos, way, wake, colours, power):
    """A fish seen on the front face: a bright nose, a body that wriggles, and a wake that unrolls behind."""
    gap = ((st["lap"] - pos) * way + 0.1) % 4 - 0.1      # ahead is positive, so behind is counted the long way
    behind = np.where(gap > 0.1, 4 - gap, -gap)
    body = (behind > -0.08) & (behind < 0.46)
    slim = np.abs(st["strip"] - 0.10 * np.sin(behind * 13 - st["swim"])) < 0.13
    ink = np.zeros((3, len(behind)), np.float32)
    ink[0] = body * (0.40 + 0.60 * slim) * (1.15 - behind)
    ink[1] = ((behind >= 0.36) & (behind < 0.56)) * 0.9
    if wake > 0.05:
        fade = np.clip(1 - (behind - 0.5) / wake, 0, 1) * (behind >= 0.5)
        curl = (behind * 5 + np.abs(st["strip"]) * 4 - st["swim"] * 0.3) % 1.0 < 0.5
        ink[2] = fade * (0.10 + 0.90 * curl)
    ink *= st["far"] * power
    return ink.T @ np.stack(colours).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["ripples"], st["open"], st["tight"] = [], False, 0.3
    if s.drop:
        if st["open"]:
            st["way"] = -st["way"]
        else:
            st["fish"] = 3.0                      # she goes through the hole, so she starts from that corner
        st["open"], st["tight"] = True, 0.0
        st["ripples"].append([0.0, HOLE.copy()])
    elif st["open"] and s.calm > 6 and s.since > 24:
        st["open"], st["goal"] = False, np.round(st["fish"] * 2) / 2
    full = max(s.storm, s.drive)
    st["swim"] += beats * (2.2 + 4 * full)
    st["dart"] = 1.0 if h.note else st["dart"] * np.exp(-beats / 0.6)

    # --- the net ------------------------------------------------------------------------------------
    st["haul"] = 1.0 if ear.kick else st["haul"] * np.exp(-beats / 0.25)
    st["winch"] += beats * (0.06 + 0.9 * st["haul"] * (0.3 + 0.7 * s.drive))
    snap = s.since if st["open"] else 9.0
    if not st["open"] or snap < 1.4:
        if not st["open"]:
            st["tight"] = min(1.0, st["tight"] + beats / 72)
        tight = max(st["tight"], 1 - s.togo / 24 if s.togo < 24 else 0.0)
        mesh = 0.60 - 0.22 * tight
        u, v = st["along"] / mesh + st["winch"], st["across"] / mesh * 1.2
        one, two = (u + v) % 1.0 < 0.22, (u - v) % 1.0 < 0.22
        if snap < 1.4:                            # shut on nothing: the cords whip to the middle and are gone
            level = (at.arm > snap / 1.4) * 0.9
            rgb += c["taut"] * ((one | two) * level * alive)[:, None]
        else:
            cover = at.arm < 0.45 + 0.65 * tight
            rim = cover & (at.arm > 0.45 + 0.65 * tight - 0.07)
            base = 0.20 + 0.14 * s.drive
            lit = np.maximum(one * (base + 0.65 * ear.thump * s.drive), two * (base + 0.65 * ear.crack * s.drive))
            fade = np.clip(s.togo / 4, 0.15, 1)       # the last bar: almost out of light
            rgb += c["cord"] * (lit * cover * alive * fade)[:, None]
            rgb += c["taut"] * (rim * (0.25 + 0.55 * st["haul"]) * alive * fade)[:, None]
            # the one torn mesh, glimpsed for two beats in every sixteen
            seen = (ear.beats % 16) in (12, 13) or s.togo < 3
            st["peek"] += (seen - st["peek"]) * (1 - np.exp(-beats / 0.3))
            tear = st["hole"] < 0.62
            rgb[tear] *= 1 - st["peek"]
            rgb[tear] += c["sea"] * (0.8 * st["peek"] * alive)

    # --- open water ---------------------------------------------------------------------------------
    if st["open"]:
        come = min(1.0, s.since / 2)
        st["tide"] += (-0.95 + 0.62 * ear.rumble * full - st["tide"]) * (1 - np.exp(-beats / 0.35))
        flip = -1.0 if s.scene % 4 == 2 else 1.0      # for eight bars the sea is overhead
        top = st["tide"] + 0.17 * np.sin(2.6 * at.x + st["swim"] * 0.35) + 0.08 * np.sin(3.1 * at.z - st["swim"] * 0.2)
        depth = top - at.y * flip
        rgb += c["deep"] * ((depth > 0) * (0.34 + 0.22 * ear.thump) * come * alive)[:, None]
        rgb += c["sea"] * ((np.abs(depth) < 0.075) * 0.85 * come * alive)[:, None]
        st["odd"] += ear.kick
        if ear.kick and full > 0.3 and st["odd"] % 2:
            st["ripples"].append([0.0, where(st["fish"])])
        rings = np.zeros(at.n, np.float32)
        for ring in st["ripples"]:
            d = sum(np.abs(line - np.float32(there)) for line, there in zip(st["xyz"], ring[1]))
            wide = 0.24 if s.since < 4 else 0.15
            rings = np.maximum(rings, (np.abs(d - 0.25 - 1.35 * ring[0]) < wide) * (1 - ring[0] / 3))
            ring[0] += beats
        st["ripples"] = [r for r in st["ripples"] if r[0] < 2.8][-2:]
        rgb += c["sea"] * (rings * st["near"] * 0.95 * alive)[:, None]
        rgb[st["lace"]] += c["foam"] * (0.7 * ear.crack * full * alive)
    else:
        st["ripples"] = []
    rgb *= s.light

    # --- her ----------------------------------------------------------------------------------------
    if st["open"]:
        st["fish"] = (st["fish"] + st["way"] * beats * (0.30 + 0.28 * full + 0.55 * st["dart"]) * alive) % 4
        wake = min(1.6, 0.3 + s.since * 0.4)
    else:
        if h.note:                                    # another gap, too small, and every third time she turns back
            st["tries"] += 1
            if st["tries"] % 3 == 0:
                st["way"] = -st["way"]
            st["goal"] = st["goal"] + 0.5 * st["way"]
        step = (st["goal"] - st["fish"] + 2) % 4 - 2
        st["fish"] = (st["fish"] + step * (1 - np.exp(-beats / 0.45))) % 4
        wake = 0.0
    power = (0.55 + 0.45 * h.level) * alive * s.hero_light
    water = c["sea"] * 0.75 + c["foam"] * 0.25
    out = swimmer(st, st["fish"], st["way"], wake, (c["fish"], c["rose"], water), power)
    if st["open"] and (s.drops > 1 or s.scene % 2):
        other = (1.0 - st["fish"]) % 4
        out = out + swimmer(st, other, -st["way"], wake * 0.6, (c["foam"], c["sea"], c["rose"]), power * 0.85)
    keep = 1 - 0.75 * np.clip(out.max(axis=1), 0, 1)
    rgb[st["use"]] = rgb[st["use"]] * keep[:, None] + out
