"""A jungle at night, and something in it is watching you.

Fern. The voice is the only thing here that makes light. Each syllable wakes a fern in one corner:
a coiled head climbs the post, splits in two at the top and unrolls along both rails, and its
leaflets open behind it for as long as she holds the note. When she stops it curls back up.
Panther. You never see it, only the gap it leaves. In the intro and verses a hole prowls round the
glowing undergrowth with two amber eyes in it, and every kick is a footfall that lights the moss.
Pounce. On the drop it's in your face: a whole side of the cube becomes its head, two top corners
are slit-pupilled eyes and the bass opens the pupils. Every bar it blinks and it's on another side.
The bass opens its jaw too: ragged fangs push up from the floor under the eyes.
Claw. Snares rake long solid gashes from one eye back along the roof and down the far post, white
where they tear and then bleeding pink. Dashes are plants, whole lines are the cat.
In the second drop there are two of them, one on each side, the ferns hang down from the canopy
in violet and the gashes run on along the floor to meet. In the breakdown it keeps its distance, a gap in the moss, and a few fireflies come out.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "1991 & Alex Hosking - Jungle (2024) SKIP IF YOU WANT", "artist": "1991/Alex Hosking",
        "bpm": 174, "seconds": 211}
SWATCHES = {"frond": "#00ff9c", "dew": "#c8ffe6", "moss": "#0078a0", "amber": "#ffa000", "iris": "#ffe03c",
            "orchid": "#c81eff", "wound": "#ff2882"}
KNOBS = {"ferns": Knob(1.0, 0, 1.4), "eyes": Knob(1.0, 0, 1.4), "claws": Knob(1.0, 0, 1.4)}
PADS = {"claw": Pad("fire", "wound"), "stare": Pad("hold", "amber")}

FACES = ((2, 3), (3, 7), (7, 6), (6, 2))  # the two top corners of each side, going round
WAKE = (1, 6, 0, 5, 4, 3)                # which fern a syllable wakes: never the one next door
LEAF = 0.125                             # leaflet spacing, in edges


def _fern(cube, at, root):
    """Lights of one fern, how far along it each is (the post is 1, the rails 2), and which rail."""
    away = np.abs(cube.xyz - cube.corner_xyz[root]) / 2.6
    x, y, z = away.T
    post = (x < 0.16) & (z < 0.16)
    rail = (y > 0.90) & (np.minimum(x, z) < 0.10)
    idx = np.flatnonzero(post | rail)
    way = np.where(rail, 0.95 + np.maximum(x, z), y)[idx]
    return idx, way.astype(np.float32)


def _gash(cube, lane, face, side):
    """From an eye back along the roof, down the far post and forward along the floor, 0 to 3."""
    eye, back = FACES[face][side], FACES[(face + 2) % 4][1 - side]
    legs = [cube.route(a, b) for a, b in ((eye, back), (back, back & 5), (back & 5, eye & 5))]
    idx = np.concatenate([leg[0] for leg in legs])
    along = np.concatenate([leg[1] + n for n, leg in enumerate(legs)])
    keep = lane[idx] > 0.35  # some strips are missed, so it's claws and not a bar
    idx, along = idx[keep], along[keep]
    return idx, (along + 0.45 * (lane[idx] - 0.35)).astype(np.float32), along


def _eye(cube, face, which):
    """Across and up from the middle of one eye, and the lights near enough to be in it."""
    pair = cube.corner_xyz[list(FACES[face])]
    mine, other = pair[which], pair[1 - which]
    inward = (other - mine) / np.linalg.norm(other - mine)
    out = pair.mean(axis=0) * (1, 0, 1)
    out = out / np.linalg.norm(out)
    away = cube.xyz - mine
    across, up = away @ inward - 0.30, away[:, 1] + 0.24
    idx = np.flatnonzero((away @ out > -0.45) & (np.abs(across) < 0.6) & (np.abs(up) < 0.6))
    across, up = across[idx], up[idx]
    return idx, across.astype(np.float32), (up + 0.25 * across - 0.02).astype(np.float32)  # slants to the nose


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "flies": Walkers(cube, 7),
        "ferns": [_fern(cube, at, c) for c in range(8)],
        "eyes": [[_eye(cube, k, e) for e in (0, 1)] for k in range(4)],
        "gash": [[_gash(cube, at.lane, k, e) for e in (0, 1)] for k in range(4)],
        "fangs": [np.flatnonzero(at.post & (np.minimum(at.gaps[:, a & 5], at.gaps[:, b & 5]) < 0.55))
                  for a, b in FACES],
        "floor": np.flatnonzero(at.up < 0.09),
        "steps": [np.abs(cube.xyz - cube.corner_xyz[c]).sum(axis=1) / 2.6 for c in (0, 1, 5, 4)],
        "reach": np.zeros(8), "leaf": np.zeros(8), "lit": np.zeros(8), "awake": -1, "turn": 0,
        "prowl": 0.1, "paws": [], "claws": [], "foot": 0, "wait": 9.0, "side": 0, "clock": 0.0,
        "face": 0, "blink": 9.0, "cat": 0.0,
    }


def draw_eyes(rgb, st, face, wide, pupil, look, c, power):
    if wide < 0.03:
        return
    for idx, across, up in st["eyes"][face]:
        lid = 0.46 * wide * (1 - np.square(across / 0.56))
        shape = np.clip((lid - np.abs(up)) * 40, 0, 1) * (np.abs(across) < 0.56)
        gap = np.abs(across - look)
        slit = np.clip((gap - pupil * np.sqrt(np.clip(1 - np.square(up / 0.4), 0, 1))) * 50, 0, 1)
        ring = np.clip(1 - (gap - pupil) / 0.13, 0, 1)[:, None]
        rgb[idx] += (c["amber"] * (1 - ring) + c["iris"] * ring) * (shape * slit * power)[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, f.cube.xyz
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["paws"].clear(), st["claws"].clear()
        st["reach"][:] = st["leaf"][:] = st["lit"][:] = 0
        st["awake"] = -1
    st["clock"] += beats
    st["wait"] += beats
    st["blink"] += beats
    storm, second = s.storm, s.drops >= 2
    scene = s.scene % 3

    # --- undergrowth, with something walking through it ---------------------------------------
    quiet = s.drive < 0.4
    st["prowl"] = (st["prowl"] + way * beats * (0.018 if quiet else 0.035)) % 1
    low = st["floor"]
    off = (g.around[low] - st["prowl"] + 0.5) % 1 - 0.5  # turns away from the cat's head
    hidden = np.clip((np.abs(off + 0.05) - 0.12) * 60, 0, 1)
    blades = g.grain[low] > 0.40
    sway = 0.55 + 0.45 * np.sin(2 * np.pi * 9 * g.around[low] + 0.6 * st["clock"])
    moss = (0.50 + 0.35 * ear.rumble) * (1 - storm) * alive * (1 if s.drops or s.opened > 32 else 0.7)
    rgb[low] += c["moss"] * (blades * hidden * sway * moss)[:, None]
    # Its eyes shine in the gap. It blinks every so often
    shut = st["clock"] % 13 < 0.35
    if not shut:
        for spot in (-0.026, 0.026):
            glint = np.clip((0.017 - np.abs(off - spot)) * 200, 0, 1)
            rgb[low] += c["amber"] * (glint * (1 - storm) * alive * k["eyes"] * 1.1)[:, None]

    # Footfalls: the moss lights where a paw lands
    if ear.beat and s.drive > 0.4:
        st["foot"] += 1
        near = int(st["prowl"] * 4)
        place = st["foot"] * 2 % 4 + (st["foot"] // 2) % 2 if storm > 0.5 else near + st["foot"] % 2
        st["paws"] = st["paws"][-3:] + [[0.0, int(place) % 4]]
    for paw in st["paws"]:
        paw[0] += beats
        if paw[0] < 2:
            gone = st["steps"][paw[1]]
            edge = 0.10 + 0.30 * (1 - np.exp(-paw[0] * 3))
            pad = np.clip((edge - gone) * 30, 0, 1) * np.clip((gone - edge + 0.16) * 30, 0, 1)
            rgb += c["moss"] * (pad * np.exp(-paw[0] / 0.55) * (1.1 - 0.3 * storm))[:, None]

    # --- the cat, face to face ----------------------------------------------------------------
    stare = f.pad["stare"].held
    if s.drop:
        st["face"], st["blink"] = (st["face"] + 1) % 4, 0.0
    elif ear.beat and storm > 0.3 and st["blink"] > (3.5 if scene != 1 else 7.5):
        st["face"], st["blink"] = (st["face"] + (1 if second else (1, 2, 3)[scene])) % 4, 0.0
    hold = 4 if scene != 1 else 8
    wide = np.clip(st["blink"] * 3.5, 0, 1) * np.clip((hold - 0.05 - st["blink"]) * 5, 0.08, 1)
    st["cat"] += (max(storm if storm > 0.45 else 0, stare) - st["cat"]) * (1 - np.exp(-f.dt / 0.15))
    if st["cat"] > 0.05:
        wide = max(wide, stare)
        pupil = 0.025 + 0.11 * ear.rumble
        look = 0.12 * np.sin(0.4 * st["clock"])
        power = st["cat"] * k["eyes"] * (0.95 + 0.35 * ear.thump)
        draw_eyes(rgb, st, st["face"], wide, pupil, look, c, power)
        for face in (st["face"], (st["face"] + 2) % 4)[:2 if second else 1]:
            idx = st["fangs"][face]
            tall = (0.10 + 0.36 * ear.rumble) * (0.45 + 0.55 * g.lane[idx]) + 0.10
            fang = np.clip((tall - g.up[idx]) * 40, 0, 1) * min(1.0, wide)
            rgb[idx] += c["amber"] * (fang * st["cat"] * 0.75)[:, None]
        if second:
            draw_eyes(rgb, st, (st["face"] + 2) % 4, wide, pupil, -look, c, power)

    # --- claws --------------------------------------------------------------------------------
    rake = ear.snap and storm > 0.5 and st["wait"] > 1.6
    if s.drop or rake or f.pad["claw"].pressed:
        st["wait"] = 0.0
        st["side"] ^= 1
        for side in ((0, 1) if s.drop or second else (st["side"],)):
            st["claws"] = st["claws"][-3:] + [[0.0, st["gash"][st["face"]][side], 3.2 if second else 2.05,
                                               2.2 if s.drop else 0.7]]
    for claw in st["claws"]:
        claw[0] += beats
        age, (idx, ragged, along), length, last = claw
        front = age / 0.32  # an edge in a third of a beat
        torn = np.clip((front - ragged) * 14, 0, 1) * (along < length)
        fresh = np.clip(1 - (front - ragged) / 1.1, 0, 1)[:, None]
        # It heals from where it began
        heal = np.clip(1 - (age - 0.5 - 0.3 * ragged) / last, 0, 1)
        rgb[idx] += (c["wound"] * (1 - fresh) + c["dew"] * fresh) * \
            (torn * heal * k["claws"] * max(storm, 0.6))[:, None]

    # --- fireflies ----------------------------------------------------------------------------
    calm = (1 - s.drive) * (1 - storm) * alive
    st["flies"].move(beats * 0.05 * abs(way))
    if calm > 0.05:
        dots = st["flies"].light(0.24)
        pulse = np.clip(np.sin(st["clock"] * 0.7 + np.arange(7) * 2.4) + 0.3, 0, 1)
        rgb += c["iris"] * ((dots @ pulse.astype(np.float32)) * calm * 1.0)[:, None]

    rgb *= (1 - 0.35 * h.shine * (1 - 0.5 * storm)) * s.light

    # --- ferns: the voice ---------------------------------------------------------------------
    if h.note:
        st["turn"] += 1
        fern = WAKE[st["turn"] % len(WAKE)]
        base = fern & 5
        st["awake"] = base | 2 if second and storm > 0.4 else base  # they hang from the canopy later
        st["lit"][st["awake"]] = 1.0
        st["reach"][st["awake"]] = max(st["reach"][st["awake"]], 0.35 + 0.5 * h.pitch)
    elif ear.snap and storm < 0.45 and h.shine < 0.3:  # nobody singing: the cat brushes past one
        st["turn"] += 1
        one = WAKE[st["turn"] % len(WAKE)] & 5
        st["reach"][one], st["leaf"][one], st["lit"][one] = 0.55 + 0.6 * f.cube.rng.random(), 0.6, 0.75
    grow = np.arange(8) == st["awake"]
    grow = grow & h.on
    st["reach"] += np.where(grow, (1.95 - st["reach"]) * (1 - np.exp(-beats / 1.8)),
                            -st["reach"] * (1 - np.exp(-beats / 3.0)))
    st["leaf"] += (grow * h.level - st["leaf"]) * (1 - np.exp(-beats / np.where(grow, 1.0, 2.5)))
    st["lit"] += (grow - st["lit"]) * (1 - np.exp(-beats / np.where(grow, 0.1, 1.6)))
    tint = c["orchid"] if second and storm > 0.4 else c["frond"]
    for i in np.flatnonzero((st["lit"] > 0.04) & (st["reach"] > 0.04)):
        idx, along = st["ferns"][i]
        tip = st["reach"][i]
        behind = tip - along
        # Leaflets are shut at the tip and wide open lower down
        size = np.clip(0.18 + 0.9 * st["leaf"][i] * np.clip(behind * 1.6, 0, 1), 0, 0.68)
        tooth = np.abs(along / LEAF % 1 - 0.5) * 2
        leaf = np.clip((size - tooth) * 8, 0, 1) * (behind > 0)
        coil = np.clip(1.6 - np.abs(behind) / 0.05, 0, 1)
        glow = st["lit"][i] * k["ferns"] * s.hero_light * alive
        rgb[idx] += tint * (leaf * (0.45 + 0.55 * h.level * grow[i]) * glow)[:, None]
        rgb[idx] += c["dew"] * (coil * glow * 1.1)[:, None]
    f.light("claw", c["wound"], 0.2 + 0.8 * storm)
    f.light("stare", c["amber"], 0.3 + 0.7 * st["cat"])
