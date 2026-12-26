"""A seventh nitrogen. Seven electric-blue atoms are crammed on a ring that only has six sides (the
hexagon you can walk round a cube, missing two corners). They never sit still: every bass note shoves
them apart, the bonds between them bow and thin in the middle, and then they snap back. At the drop
the ring lets go. Seven atoms take seven corners and the eighth stays black, and from then on the hole
is what moves: on every beat one neighbour leaps down an edge to fill it and leaves a new one behind,
while the bass makes the atoms reach for each other along the frame. Later the ring forms again, too
fast to hold. The second drop is less stable still, with two leaps a beat and sulphur sparks.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "N7 - Culprate Remix", "artist": "Etnik, Culprate", "bpm": 125, "seconds": 353}
SWATCHES = {"arc": "#0a5cff", "white": "#cfeaff", "ultra": "#3a08e0", "sulphur": "#ffe800"}
PADS = {"split": Pad("fire", "white"), "new ring": Pad("fire", "arc")}
HEX = (1, 3, 2, 6, 4, 5)
REST = 6 / 7


def setup(cube):
    xyz, ends = cube.xyz, np.asarray(cube.corner_xyz)
    rings = []
    for skip in (0, 1, 2, 4):  # four such hexagons, each missing a different pair of corners
        place, best = np.full(cube.n, -99, np.float32), np.full(cube.n, 9.0, np.float32)
        deep = np.zeros(cube.n, np.float32)
        for i in range(6):
            a, b = HEX[i] ^ skip, HEX[(i + 1) % 6] ^ skip
            idx, along = cube.route(a, b)
            axis = (4, 2, 1).index(a ^ b)
            rest = [k for k in range(3) if k != axis]
            away = np.linalg.norm(xyz[idx][:, rest] - ends[a][rest], axis=1)
            out = np.linalg.norm(xyz[idx][:, rest], axis=1)
            closer = away < best[idx]
            at = idx[closer]
            place[at], best[at] = i + along[closer], away[closer]
            deep[at] = ((out - out.min()) / max(1e-3, np.ptp(out)))[closer]
        on = np.flatnonzero(place > -9)
        rings.append((on, place[on], deep[on]))
    near = np.linalg.norm(xyz[:, None] - ends[None], axis=2).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "rings": rings, "near": near, "ring": 0,
            "turn": 0.0, "push": np.zeros(7), "speed": np.zeros(7), "hole": 7, "from": 7, "last": 7,
            "leap": 9.0, "trail": [], "axis": 0, "half": False, "kick": 0.0, "burst": 9.0, "act": 0, "spark": 9.0,
            "own": near.argmin(axis=1)}


def leap(st, rng):
    """One neighbour of the hole jumps into it."""
    ways = [st["hole"] ^ d for d in (4, 2, 1) if st["hole"] ^ d != st["last"]]
    mover = int(ways[int(rng.integers(len(ways)))])
    st["trail"] = st["trail"][-2:] + [[mover, st["hole"], 0.0]]
    st["last"], st["hole"] = st["hole"], mover


def render(f, rgb):
    st, c, cube = f.state, f.colour, f.cube
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["trail"], st["burst"], st["act"] = [], 9.0, 0
        st["push"][:] = st["speed"][:] = 0
    st["burst"] += beats
    st["spark"] += beats
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    storm = s.storm
    if s.drop or f.pad["split"].pressed:
        st["burst"], st["hole"], st["last"], st["trail"] = 0.0, 7 if s.drops % 2 else 0, 9, []
    wild = s.drops >= 2
    scene = (s.scene + wild) % 4
    split = storm > 0.35 and s.since < 900 and scene != 2 or st["burst"] < 8
    calm = s.calm > 8
    act = s.opened // 32 + (s.scene if storm > 0.35 else 0)
    if act != st["act"] and ear.beat or f.pad["new ring"].pressed:
        st["act"], st["ring"] = act, (st["ring"] + 1) % 4
    white, arc, ultra = c["white"], c["arc"], c["ultra"]

    if not split:
        # --- seven on a ring of six ---
        strain = 0.45 + 0.2 * min(2, s.opened // 64) + 0.8 * ear.lift * (not s.storm > 0.5)
        if h.note:  # a shove: neighbours go opposite ways, and the odd one out has nowhere to go
            shove = np.where(np.arange(7) % 2, 1.0, -1.0)
            st["speed"] += np.roll(shove, int(cube.rng.integers(7))) * 2.6 * strain
        n = 3
        for _ in range(n):
            st["speed"] += (-42 * st["push"] - 5.0 * st["speed"]) * beats / n
            st["push"] = np.clip(st["push"] + st["speed"] * beats / n, -0.33, 0.33)
        fast = 1.5 if storm > 0.35 else 0.10 + 0.14 * s.drive + 0.9 * ear.lift**2 * calm
        st["turn"] += way * beats * fast * 0.5
        atoms = (np.arange(7) * REST + st["turn"] + st["push"]) % 6
        order = np.argsort(atoms)
        spots = atoms[order]
        on, place, deep = st["rings"][st["ring"]]
        k = np.searchsorted(spots, place) - 1  # the atom behind each light
        behind = spots[k % 7]
        length = (spots[(k + 1) % 7] - behind) % 6 + 1e-3
        q = ((place - behind) % 6) / length
        stretch = np.clip((length - REST) / 0.45, -1, 1)
        # The bond bows across the truss, and opens in the middle when it's pulled too far
        bow = np.abs(deep - (0.5 + 0.5 * np.sin(np.pi * q) * np.sign(stretch) * np.minimum(1, 0.3 + 2 * np.abs(stretch))))
        whole = np.abs(q - 0.5) > 0.42 * np.clip(stretch * 1.6, 0, 1)
        bond = (bow < 0.42) * whole * (0.07 + 0.55 * np.abs(stretch) + 0.22 * h.level * s.drive)
        reach = np.minimum(q, 1 - q) * length
        size = 0.09 + 0.045 * st["kick"] * s.drive
        atom = np.clip((size - reach) * 40, 0, 1)
        core = np.clip((size * 0.45 - reach) * 50, 0, 1)
        light = (bond * (1 - atom))[:, None] * (ultra + (arc - ultra) * np.clip(0.5 + stretch, 0, 1)[:, None])
        light += atom[:, None] * arc + core[:, None] * white * (0.5 + 0.5 * h.level)
        rgb[on] += light * alive * (0.55 if calm else 1.0)
    else:
        # --- seven corners and a hole ---
        fast = scene == 3
        half = f.audio.beat >= 0.5
        if st["burst"] > 3.5 and (ear.beat or fast and half and not st["half"]):
            leap(st, cube.rng)
        st["half"] = half
        if h.note:
            st["axis"] = (st["axis"] + 1) % 3
        live = np.ones(8)
        live[st["hole"]] = 0.0
        # Whoever is still in the air isn't home yet
        time = 0.28 if fast else 0.45
        for one in st["trail"]:
            one[2] += beats / time
            if one[2] < 1:
                live[one[1]] = 0.0
        size = 0.34 + 0.10 * st["kick"] + 0.5 * np.exp(-st["burst"] / 0.6)
        own = st["own"]
        gap = st["near"][np.arange(cube.n), own]
        home = np.clip((size - gap) * 18, 0, 1) * live[own]
        core = np.clip((0.17 - gap) * 25, 0, 1) * live[own]
        rgb += (home * (0.75 + 0.35 * st["kick"]))[:, None] * arc + (core * (0.35 + 0.5 * st["kick"]))[:, None] * white
        # The ring letting go: a shell bursts from each atom and dies where it meets the next
        if st["burst"] < 4:
            for a in range(8):
                for d in (4, 2, 1):
                    if a != st["hole"] and a ^ d != st["hole"]:
                        idx, along = cube.route(a, a ^ d)
                        front = 0.55 * (1 - np.exp(-st["burst"] / 0.7))
                        shell = ((along < front) & (along > front - 0.13)) * np.exp(-st["burst"] / 1.6)
                        rgb[idx] += shell[:, None] * white
        # The bass reaches out along one axis at a time, never toward the hole
        else:
            for axis in ((st["axis"],) if scene else (1,)):
                d = (4, 2, 1)[axis]
                for a in range(8):
                    if live[a] and live[a ^ d]:
                        idx, along = cube.route(a, a ^ d)
                        arm = np.clip((0.08 + 0.42 * h.level - along) * 60, 0, 1) * (along > 0.1)
                        tip = arm * (along > 0.02 + 0.42 * h.level)
                        rgb[idx] += (arm * 0.55 * h.shine)[:, None] * ultra + (tip * 0.8 * h.level)[:, None] * arc
        hot = c["sulphur"] if wild else white
        for a, b, done in st["trail"]:
            if done > 5:
                continue
            idx, along = cube.route(a, b)
            head = done * 1.05
            body = (along < head) * (along > head - 0.30) * (done < 1.3)
            wake = (along < head) * np.exp(-np.maximum(0, head - along) / 0.8) * 0.45 * np.exp(-max(0, done - 1) / 0.8)
            rgb[idx] += body[:, None] * hot + wake[:, None] * ultra
    rgb *= max(s.light, 0.0 if split else 0.9 * s.hero_light)
