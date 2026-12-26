"""Rain that eats metal. A clean frame of steel-white girders hangs in the dark, and sickly chartreuse drops
run down it, land, fizz and leave a black bite that never closes. The bites are the memory of the song: a verse
slowly ruins the frame. The drop is the downpour: every kick burns a wide hole in the front, every snare
cuts a length of girder loose and it falls to the floor rail, until only the eight corners stand,
boiling with the bass. Then new steel is welded in from the corners and the rain starts again, from another side."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Acid Rain", "artist": "Culprate", "bpm": 170.0, "seconds": 254}
SWATCHES = {"steel": "#cfe0ff", "acid": "#b4ff00", "bile": "#4f8a00", "burn": "#f4ffb0"}


def setup(cube):
    g = Place(cube)
    rng = cube.rng
    p = cube.xyz.astype(np.float32)
    front = g.z > 0.8
    # the way along each girder, cut into hand-wide cells for the splashes
    along = np.where(g.post, g.y, np.where(np.abs(g.x) < np.abs(g.z), g.x, g.z))
    cell = (g.edge * 40 + np.floor((along + 1) * 9)).astype(int)
    return {"hero": Hero("bass"), "score": Score(), "at": g, "p": p, "front": front,
            "pick_front": np.flatnonzero(front & ~g.corner), "pick_any": np.flatnonzero(~g.corner),
            "pick_top": np.flatnonzero(front & ~g.corner & (g.y > 0.8)),
            "hash": rng.random(600)[cell], "pace": 0.75 + 0.5 * rng.random(600)[cell],
            "beam": np.where(front, 1.0, np.where(g.corner, 0.0, (g.lane < 0.3) * 0.4)).astype(np.float32),
            "px": p.T.copy(), "twinkle": (g.grain * 44).astype(np.float32), "speed": (6.283 * (1 + g.grain)).astype(np.float32),
            "solid": ~g.corner,
            "whole": np.ones(cube.n, np.float32), "fizz": np.zeros(cube.n, np.float32),
            "bites": [], "runs": [], "loose": [], "fall": 0.0, "weld": 9.0, "since": 0.0, "kick": 0.0,
            "boil": 0.0, "scene": 0, "turn": 0, "slow": 0.0}


def bite(st, rng, where, size):
    """A drop lands on one light and starts to eat."""
    i = int(where[rng.integers(len(where))])
    st["bites"].append([st["p"][i], 0.0, size])
    return i


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, p, rng = st["hero"], st["at"], st["p"], f.cube.rng
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["bites"], st["runs"], st["loose"] = [], [], []
        st["whole"][:] = 1
        st["fizz"][:] = 0
        st["since"], st["weld"] = 0.0, 9.0
    drive = s.drive
    hard = drive > 0.5
    st["since"] += beats
    st["weld"] += beats
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)

    # --- new steel: at a drop, and every eight bars while the drums play
    if s.drop or st["since"] > (32 if hard else 48) and (ear.beat or not hard):
        st["bites"], st["loose"] = [], []
        st["whole"][:] = 1
        st["since"], st["weld"] = 0.0, 0.0
        st["scene"] += 1
    side = st["scene"] % 3

    # --- drops land
    if ear.beat and hard:
        st["turn"] += 1
        bite(st, rng, st["pick_front"], 0.22 + 0.14 * s.storm)
        if s.storm > 0.4:
            bite(st, rng, st["pick_any"], 0.40)
    if h.note and len(st["bites"]) < 8:   # the bass throws the big ones
        bite(st, rng, st["pick_front"], 0.20 + 0.22 * h.pitch if hard else 0.13)
    st["slow"] += beats * alive
    if st["slow"] > (1.0 if hard else 2.0):   # and it never stops dripping: down a front post, or a back one
        st["slow"] = 0.0
        k = int(rng.integers(6))
        st["runs"].append([(-1, 1, -1, 1, -1, 1)[k], 1 if k < 4 else -1, 1.0, 1.0 - 1.7 * rng.random()])
    if ear.snap and hard:   # a length of the top girder comes loose
        x = float(rng.uniform(-0.65, 0.65))
        z = 1 if rng.random() < 0.7 else -1
        half = 0.22 + 0.14 * s.storm
        st["whole"][(np.abs(g.x - x) < half) & (g.y > 0.8) & (g.z * z > 0.8) & ~g.corner] = 0
        st["loose"] = st["loose"][-3:] + [[x, z, half, 0.0]]

    # --- bites grow for a beat, with a burning lip
    st["fizz"] *= np.exp(-beats / (0.9 if hard else 1.8))
    for b in st["bites"]:
        b[1] += beats
        r = b[2] * (1 - np.exp(-b[1] / 0.35))
        x, y, z = st["px"]
        d = (x - b[0][0]) ** 2 + (y - b[0][1]) ** 2 + (z - b[0][2]) ** 2
        near = np.flatnonzero(d < (r + 0.12) ** 2)
        d = np.sqrt(d[near])
        st["whole"][near[(d < r) & st["solid"][near]]] = 0
        lip = np.where(d > r, 1.0, np.exp(-b[1] / 0.45)) * np.exp(-b[1] / 1.2)
        st["fizz"][near] = np.maximum(st["fizz"][near], lip)
    st["bites"] = [b for b in st["bites"] if b[1] < 1.8]

    # --- the steel
    weld = st["weld"]
    grown = g.arm < weld * 0.9   # from the corners to the middle of each girder
    seam = np.clip(1 - np.abs(g.arm - weld * 0.9) / 0.10, 0, 1) if weld < 1.4 else 0.0
    dim = (0.30 + 0.20 * s.storm + 0.25 * st["kick"] * drive) * (0.65 + 0.35 * drive)
    steel = st["beam"] * st["whole"] * grown * dim
    # corners stand, and ring with each kick
    steel = np.where(g.corner, steel * (0.55 + 0.9 * st["kick"] * drive), steel)
    rgb += c["steel"] * (steel * alive)[:, None]
    if weld < 1.4:
        rgb += c["burn"] * (seam * alive)[:, None]

    # --- the downpour
    st["fall"] += beats * (0.5 + 0.35 * s.storm)
    wet = 1.3 * s.storm * drive + 0.30 * drive * (1 - s.storm)
    if wet > 0.02:
        # streaks down the posts, splashes along the girders, leaning in from a side that changes
        lean = (0.0, 0.35, -0.35)[side] * g.x
        run = (g.y * 0.9 + lean + st["fall"] + 0.37 * (g.z < 0)) % 1.0
        hit = (st["fall"] * st["pace"] + st["hash"] + lean) % 1.0
        rain = np.where(g.post, np.clip(1 - run / 0.42, 0, 1) ** 1.3, np.clip(1 - hit / 0.35, 0, 1) ** 1.6)
        rain = rain * st["solid"] * np.where(st["front"], 1.0, 0.45 * (g.lane < 0.5))
        rain = rain * (1 - 0.85 * st["whole"])   # it pours through the holes it has made
        rgb += c["acid"] * (rain * wet * (0.55 + 0.45 * st["kick"]) * alive)[:, None]

    # --- girders that fell: through the air, then ringing on the floor rail
    for one in st["loose"]:
        one[3] += beats
        x, z, half, age = one
        y = 1 - 2 * min(1.0, age / 0.8) ** 2
        there = (np.abs(g.x - x) < half) & (g.z * z > 0.8) & (np.abs(g.y - y) < 0.12 if age < 0.8 else g.y < -0.8)
        rgb += c["steel"] * (there * (1.0 if age < 0.8 else np.exp(-(age - 0.8) / 0.6)) * alive)[:, None]
    st["loose"] = [o for o in st["loose"] if o[3] < 3]

    # --- fizz: chartreuse, spitting
    spit = 0.6 + 0.4 * np.sin(st["twinkle"] + f.t % 1000 * st["speed"])
    fz = st["fizz"] * spit * alive
    rgb += (c["acid"] * fz[:, None] + c["burn"] * (0.5 * fz**3)[:, None]) * (1.0 + 0.2 * s.storm)

    # the last bar before a chorus: the steel goes dull and narrows to the corners
    if 0 < s.togo < 8:
        rgb *= np.clip(0.12 + 0.75 * s.togo / 8 + 0.35 * g.corner, 0, 1)[:, None]
    rgb *= s.light

    # --- slow drops running down the posts
    for r in st["runs"]:
        r[2] -= beats * (0.55 + 0.7 * drive)
        near = (g.post | g.corner) & (g.x * r[0] > 0.75) & (g.z * r[1] > 0.75)
        up = g.y - r[2]
        tail = np.where(up < 0, np.clip(1 + up / 0.05, 0, 1), np.clip(1 - up / 0.45, 0, 1) ** 2)
        rgb += c["acid"] * (near * tail * alive * s.hero_light)[:, None]
        if r[2] < r[3]:
            here = np.flatnonzero(near & (np.abs(g.y - r[3]) < 0.05) & ~g.corner)
            if len(here):
                bite(st, rng, here, 0.15 + 0.1 * drive)
    st["runs"] = [r for r in st["runs"] if r[2] >= r[3]]

    # --- the hero: the bass boils up inside the corners, low ones first, higher as it opens
    st["boil"] += (h.level - st["boil"]) * (1 - np.exp(-beats / 0.15))
    level = -1.1 + 2.3 * np.clip(st["boil"] * (0.45 + 0.75 * h.pitch), 0, 1)
    pot = g.corner * np.clip((level - g.y) * 8, 0, 1) * np.where(st["front"], 1.0, 0.5 * s.storm)
    pot = pot * (0.55 + 0.45 * spit) * st["boil"] * (0.35 + 0.65 * drive)
    rgb *= (1 - 0.6 * pot)[:, None]
    rgb += c["acid"] * (pot * alive * s.hero_light)[:, None]
