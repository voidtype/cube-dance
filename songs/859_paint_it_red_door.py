"""A red door, painted black. The front face of the cube is a crimson door frame, and every note of the sitar
is a stroke of a wide black brush across it, from the lintel down. The brush can only be seen by its wet rim and
by the red it takes away, and the paint drips down the posts in black fingers of different lengths. When the
last of it is gone there's nothing for a moment, then the door draws itself red and it starts again.
In the drop everything has been painted, and the red scratches back through: a great hand rips down the
crowd's side, one way and then the other, and four parallel claw marks torn
diagonally across the whole frame, and single strips that tremble like sitar strings, and each time the black
closes over them from both ends. Later the last red posts stand while a black slab swings through them.
While the band plays somebody hammers on it: every kick is a knock that runs from the
middle of each beam out to its corners, every snare a nail scratched right across, and the drone of the bass
makes red waves stand along the floor and the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, slab, turned

API = 1
CROWD_TURN = 0  # the door is already on the crowd's side
SONG = {"title": "The Rolling Stones - Paint It, Black", "artist": "", "bpm": 157.25, "seconds": 204}
SWATCHES = {"door": "#d3001c", "wet": "#ff3a4c", "raw": "#ffc4ba", "old": "#4a0010"}
BANDS = 7


def add(rgb, tone, much, where=None):
    """Add a colour where there's any of it. ``where`` says which lights ``much`` is about."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        spot, much = lit if where is None else where[lit], much[lit].astype(np.float32)
        for k in range(3):
            rgb[spot, k] += tone[k] * much


def setup(cube):
    g = Place(cube)
    rng = np.random.default_rng(66)
    doors = []
    for u, out in ((g.x, g.z),):  # the one the crowd stands in front of
        idx = np.flatnonzero(out > 0.80)                      # all the lights of this face
        doors.append((idx, (u[idx] + 1) / 2, g.up[idx], 0.25 + 1.0 * rng.random(len(cube.runs))[g.run[idx]] ** 2))
    # Strings: the long single strips, each with how far along it every light is
    strings = [np.arange(r.start, r.stop) for r in cube.runs if r.stop - r.start > 90]
    beams = np.flatnonzero(~g.post & ~g.corner)
    along = np.where(np.abs(g.x) < np.abs(g.z), g.x, g.z)[beams]
    return {"near": np.where(g.z > 0, 1.0, 0.65).astype(np.float32), "beams": beams, "wave": along.astype(np.float32), "knocks": [],
            "nails": [], "bass": 0.0, "sway": 0.0, "hero": Hero("lead", 300, 1300), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32), "doors": doors,
            "strings": strings, "drawn": 0.0, "strokes": [], "idle": 0.0, "bare": 0.0, "plucks": [], "claws": [],
            "hit": 0.0, "slab": 0.0, "beat": 0, "rips": 0, "rng": np.random.default_rng(3), "flare": 0.0}


def _new_door(st):
    st["drawn"], st["strokes"], st["bare"], st["idle"] = 0.0, [], 0.0, 0.0


def _claw(st, strength=1.0):
    """Four fingers: parallel sheets that all hold the direction they're torn in."""
    rng = st["rng"]
    way = rng.normal(size=3) * (1, 0.55, 1) - (0, 0.5, 0)
    way /= np.linalg.norm(way)
    flat = np.cross(way, rng.normal(size=3))
    flat /= np.linalg.norm(flat)
    p = st["xyz"]
    along, off = p @ way.astype(np.float32), p @ flat.astype(np.float32)
    finger = off / 0.52 + 0.5
    mark = (np.abs(finger - np.round(finger)) * 0.52 < 0.095) & (np.abs(off) < 1.05)
    idx = np.flatnonzero(mark)
    ragged = 0.12 * np.sin(5 * np.round(finger[idx]) + 1)
    st["claws"] = st["claws"][-3:] + [[0.0, idx, along[idx] + ragged, strength]]


def _rip(st, back):
    """A great hand straight down across the crowd's side: four thick fingers, one way and then the other."""
    p = st["xyz"]
    lean = -1.0 if back else 1.0
    along, off = 0.72 * lean * p[:, 0] - 0.69 * p[:, 1], 0.69 * lean * p[:, 0] + 0.72 * p[:, 1]
    finger = off / 0.66 + 0.5
    idx = np.flatnonzero((np.abs(finger - np.round(finger)) * 0.66 < 0.19) & (p[:, 2] > 0.9))
    st["claws"] = st["claws"][-3:] + [[0.0, idx, along[idx] + 0.12 * np.sin(5 * np.round(finger[idx]) + 1), 1.25]]


def _nail(st):
    """One thin scratch right across the cube."""
    rng, p = st["rng"], st["xyz"]
    way = rng.normal(size=3) * (1, 0.7, 0.5)
    way /= np.linalg.norm(way)
    flat = np.cross(way, (0.0, 0.0, 1.0)) + 0.25 * rng.normal(size=3)
    flat /= np.linalg.norm(flat)
    idx = np.flatnonzero(np.abs(p @ flat.astype(np.float32) - 0.7 * rng.uniform(-1, 1)) < 0.12)
    st["nails"] = st["nails"][-3:] + [[0.0, idx, p[idx] @ way.astype(np.float32)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p = s.ear, st["xyz"]
    beats = 0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    fury = float(np.clip((s.storm - 0.6) / 0.3, 0, 1)) if s.drops else 0.0
    if f.discontinuity:
        st["plucks"], st["claws"] = [], []
        _new_door(st)
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.4)
    st["flare"] = 1.0 if h.note else st["flare"] * np.exp(-beats / 0.6)
    st["beat"] += ear.beat
    light = alive * s.hero_light

    # --- the door and the brush
    if fury < 0.98:
        st["idle"] += beats
        if (h.note or st["idle"] > 5) and st["drawn"] > 1.2 and len(st["strokes"]) < BANDS and (st["idle"] > 0.45):
            st["strokes"].append([0.0, len(st["strokes"]) % 2])
            st["idle"] = 0.0
        st["drawn"] += beats / 2
        for one in st["strokes"]:
            one[0] += beats
        if len(st["strokes"]) == BANDS and st["strokes"][-1][0] > 1.5:
            st["bare"] += beats
            if st["bare"] > 1.5 and (ear.beat or st["bare"] > 4):
                _new_door(st)
    if fury < 0.98:
        idx, u, up, slow = st["doors"][0]
        # It's drawn from the hinge: up the near post, over the top, down the far one
        order = np.where(u < 0.12, up * 0.33, np.where(u > 0.88, 1 - up * 0.33, 0.33 + 0.33 * u))
        red = np.clip((st["drawn"] - order) * 30, 0, 1)
        tip = (np.abs(st["drawn"] - order) < 0.05) * 1.0
        gloss = np.zeros(len(idx), np.float32)
        for k, (age, back) in enumerate(st["strokes"]):
            top, foot = 1.02 - k / BANDS, 1.02 - (k + 1) / BANDS - 0.005
            across = 1 - u if back else u
            front = age / 0.7 * 1.25
            painted = across < front
            band = (up <= top) & (up > foot)
            red = np.where(band & painted, 0, red)
            gloss += band * (np.abs(across - front + 0.03) < 0.07)   # the wet rim of the brush
            run = foot - 0.30 * slow * (1 - np.exp(-np.maximum(age - 0.4, 0) / 3))  # and what drips from it
            drip = painted & (up <= foot) & (up > run) & (age > 0.4)
            red = np.where(drip, 0, red)
            bead = painted & (np.abs(up - run) < 0.018) & (age > 0.4) & (age < 6) & (up < foot) & (red > 0)
            gloss += bead * 0.8
        body = c["door"] * (0.80 + 0.35 * st["hit"] * s.drive)
        rgb[idx] += ((red[:, None] * body + np.minimum(tip + gloss, 1)[:, None] * c["raw"] * 1.1) * ((1 - fury) * light)).astype(np.float32)

    # --- the drop: all black, and the red scratching through
    if fury > 0.02:
        posts = (s.drops + s.scene) % 2 == 0                  # every other eight bars
        if s.drop:
            _claw(st, 1.3)                                    # two hands at once, crossing
            _claw(st, 1.3)
            st["plucks"] = [[0.0, int(k), k % 2, 0.5] for k in st["rng"].integers(len(st["strings"]), size=9)]
            _rip(st, False)
            _new_door(st)
        elif ear.beat and (st["beat"] % 4 == 2 or s.since < 8 and s.since > 1.5 and st["beat"] % 2 == 0):
            st["rips"] += 1
            _rip(st, st["rips"] % 2 == 1)
        elif ear.beat and st["beat"] % (4 if not posts else 8) == 0:
            _claw(st)
        if posts:
            # What's left of the door frames, and the black slab that swings through them, its rims wet
            st["slab"] += beats / 8
            q = turned(p, yaw=TAU * st["slab"], roll=0.75, at=(0, 0.75 * np.sin(TAU * st["slab"] * 1.5), 0))
            cut = slab(q, 0.62)
            keep = (cut > 0.05) & g.post
            add(rgb, c["door"], keep * (0.65 + 0.45 * st["hit"]) * fury)
            add(rgb, c["wet"], (np.abs(cut) < 0.05) * 1.1 * fury)
        for one in st["claws"]:
            age, idx, along, much = one
            one[0] += beats
            front = -1.7 + 4.0 * min(1.0, age / 0.5)         # torn in half a beat
            close = -2.3 + 4.6 * np.clip((age - 1.3) / 2.6, 0, 1)   # and painted over again, slowly
            shown = (along < front) & (along > close)
            nail = (np.abs(along - front) < 0.16) | shown & (along < close + 0.10)
            hot = np.exp(-age / 0.5)
            add(rgb, c["door"] * 1.15 + c["raw"] * 0.5 * hot, shown * much * fury, idx)
            add(rgb, c["raw"], nail * (0.9 if age < 3.8 else 0) * fury, idx)
        st["claws"] = [one for one in st["claws"] if one[0] < 4]
    # --- the hammering: as hard as the band plays, in the verses as well
    go = s.drive * alive * min(1.0, 0.3 + s.opened / 24)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.12)))
    st["sway"] += beats / 8
    if go > 0.25:
        dark, near = np.maximum(rgb[:, 0], rgb[:, 1]) < 0.10, st["near"]
        dark &= g.z > 0  # it's at the front door
        i = st["beams"]
        stand = np.abs(np.sin(np.pi * 2.5 * st["wave"] + np.pi * st["sway"])) < 0.03 + 0.42 * st["bass"]
        much = (stand & dark[i]) * near[i] * (0.28 + 0.42 * st["bass"]) * go
        add(rgb, c["door"], much, i)
        if ear.kick:
            st["knocks"] = st["knocks"][-1:] + [0.0]
        if ear.snap:
            _nail(st)
        for age in st["knocks"]:
            gap = g.arm - (1.0 - 1.35 * age ** 0.8)
            much = (gap > 0) * np.clip(1 - gap / 0.32, 0, 1) * dark * near * go * (1.15 - 0.6 * age)
            lit = np.flatnonzero(much > 0.01)
            tone = np.where((gap[lit] < 0.10)[:, None], c["wet"], c["door"])
            rgb[lit] += tone * much[lit, None].astype(np.float32)
        for age, idx, along in st["nails"]:
            shown = (along < -1.8 + 3.8 * min(1.0, age / 0.4)) & (along > -1.8 + 3.8 * max(0.0, age - 0.8))
            tone = c["door"] + c["raw"] * 0.45 * np.exp(-age / 0.4)
            rgb[idx] = np.maximum(rgb[idx], tone * (shown * 0.95 * go * near[idx])[:, None].astype(np.float32))
    st["knocks"] = [age + beats for age in st["knocks"] if age + beats < 1.3]
    st["nails"] = [[age + beats, idx, along] for age, idx, along in st["nails"] if age + beats < 1.8]
    rgb *= (1 - 0.35 * h.shine * fury) * s.light

    # --- the sitar in the drop: strings that are scratched bare, tremble and go under again
    if h.note and fury > 0.3:
        for _ in range(3):
            st["plucks"].append([0.0, int(st["rng"].integers(len(st["strings"]))), int(st["rng"].integers(2)), h.pitch])
        st["plucks"] = st["plucks"][-12:]
    for one in st["plucks"]:
        age, which, back, pitch = one
        one[0] += beats
        idx = st["strings"][which]
        u = np.linspace(0, 1, len(idx))
        u = 1 - u if back else u
        shut = np.clip((age - 0.9) / 0.9, 0, 0.5)
        there = (u < age / 0.3) & (u > shut) & (u < 1 - shut)
        shake = np.abs(np.sin(np.pi * u * (3 + round(5 * pitch)))) > 0.75 * np.clip(age - 0.3, 0, 0.7)  # standing waves
        hot = np.exp(-age / 0.4)
        rgb[idx] += np.outer(there & shake, (c["wet"] * 0.9 + c["raw"] * 0.8 * hot) * (fury * light)).astype(np.float32)
    st["plucks"] = [one for one in st["plucks"] if one[0] < 1.8]
