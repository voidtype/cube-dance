"""A red door, painted black. One upright face of the cube is a crimson door frame, and every note of the sitar
is a stroke of a wide black brush across it, from the lintel down. The brush can only be seen by its wet rim and
by the red it takes away, and the paint drips down the posts in black fingers of different lengths. When the
last of it is gone there's nothing for a moment, then the next face draws itself red and it starts again.
In the drop everything has been painted, and the red scratches back through: four parallel claw marks torn
diagonally across the whole frame, and single strips that tremble like sitar strings, and each time the black
closes over them from both ends. Later the last red posts stand while a black slab swings through them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, slab, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "The Rolling Stones - Paint It, Black", "artist": "", "bpm": 157.25, "seconds": 204}
SWATCHES = {"door": "#d3001c", "wet": "#ff3a4c", "raw": "#ffc4ba", "old": "#4a0010"}
BANDS = 7


def setup(cube):
    g = Place(cube)
    rng = np.random.default_rng(66)
    doors = []
    for u, out in ((g.x, g.z), (-g.z, g.x), (-g.x, -g.z), (g.z, -g.x)):
        idx = np.flatnonzero(out > 0.80)                      # all the lights of this face
        doors.append((idx, (u[idx] + 1) / 2, g.up[idx], 0.25 + 1.0 * rng.random(len(cube.runs))[g.run[idx]] ** 2))
    # Strings: the long single strips, each with how far along it every light is
    strings = [np.arange(r.start, r.stop) for r in cube.runs if r.stop - r.start > 90]
    return {"hero": Hero("lead", 300, 1300), "score": Score(), "at": g, "xyz": cube.xyz.astype(np.float32), "doors": doors,
            "strings": strings, "door": 0, "drawn": 0.0, "strokes": [], "idle": 0.0, "bare": 0.0, "plucks": [], "claws": [],
            "hit": 0.0, "slab": 0.0, "beat": 0, "rng": np.random.default_rng(3), "flare": 0.0}


def _new_door(st, step=1):
    st["door"] = (st["door"] + step) % 4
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
    mark = (np.abs(finger - np.round(finger)) * 0.52 < 0.115) & (np.abs(off) < 1.05)
    idx = np.flatnonzero(mark)
    ragged = 0.12 * np.sin(5 * np.round(finger[idx]) + 1)
    st["claws"] = st["claws"][-2:] + [[0.0, idx, along[idx] + ragged, strength]]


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
        _new_door(st, 0)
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
        idx, u, up, slow = st["doors"][st["door"]]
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
            _new_door(st)
        elif ear.beat and st["beat"] % (4 if not posts else 8) == 0:
            _claw(st)
        if posts:
            # What's left of the door frames, and the black slab that swings through them, its rims wet
            st["slab"] += beats / 8
            q = turned(p, yaw=TAU * st["slab"], roll=0.75, at=(0, 0.75 * np.sin(TAU * st["slab"] * 1.5), 0))
            cut = slab(q, 0.62)
            keep = (cut > 0.05) & g.post
            rgb += c["door"] * (keep * (0.65 + 0.45 * st["hit"]) * fury)[:, None]
            rgb += c["wet"] * ((np.abs(cut) < 0.05) * 1.1 * fury)[:, None]
        for one in st["claws"]:
            age, idx, along, much = one
            one[0] += beats
            front = -1.7 + 4.0 * min(1.0, age / 0.5)         # torn in half a beat
            close = -2.3 + 4.6 * np.clip((age - 1.3) / 2.6, 0, 1)   # and painted over again, slowly
            shown = (along < front) & (along > close)
            nail = (np.abs(along - front) < 0.16) | shown & (along < close + 0.10)
            hot = np.exp(-age / 0.5)
            rgb[idx] += (shown[:, None] * (c["door"] * 1.15 + c["raw"] * 0.5 * hot) * much
                         + nail[:, None] * c["raw"] * (0.9 if age < 3.8 else 0)).astype(np.float32) * fury
        st["claws"] = [one for one in st["claws"] if one[0] < 4]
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
