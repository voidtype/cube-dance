"""A slasher film in a black house, for a rap over stolen horror-film strings.

Violin stabs are the killer's cuts: each one slashes a tilted red line across the frame, corner to
corner, which gapes open and then drips down the posts. The intro is one bad light bulb swinging from
a top corner, with someone climbing the stairs a kick at a time and a pair of eyes on the top rail.
Before a chorus the fuse goes and only the eyes are left. Then four knives drive down the posts at
once and blood runs out along the floor. Later knives come one a beat, a door swings open on a
wedge of light, and the chase runs up the stairs. The second drop cuts a slab out of the house
itself, hanging red in the dark between two blades.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gimme Some More", "artist": "Busta Rhymes", "bpm": 136.47, "seconds": 158}
SWATCHES = {"blood": "#ff0818", "gore": "#8c0010", "steel": "#9fd4ff", "bulb": "#ffa43a", "eyes": "#e6ffc0"}
KNOBS = {"cuts": Knob(1.0, 0, 1.5), "gore": Knob(1.0, 0, 1.5), "house": Knob(1.0, 0, 1.5)}
PADS = {"slash": Pad("fire", "blood"), "knives": Pad("fire", "steel")}

POSTS = ((-1, -1), (1, 1), (-1, 1), (1, -1))  # stabbed across the room, never next door
STEPS = 12


def setup(cube):
    at = Place(cube)
    half = np.abs(cube.xyz).max()
    x, y, z = cube.xyz.T
    # Every light's distance to each post, counted along the floor
    reach = [np.abs(x - a * half) + np.abs(z - b * half) for a, b in POSTS]
    # A winding stair: twelve treads, one and a half times round the house. A tread is a hard block.
    treads = []
    for i in range(STEPS):
        turn = 1.5 * i / STEPS + 0.125
        gap = np.abs((at.around - turn + 0.5) % 1.0 - 0.5)
        treads.append(((gap < 0.075) & (np.abs(at.up - (i + 0.5) / STEPS) < 0.075))
                      | ((gap < 0.075) & (i in (0, STEPS - 1)) & (np.abs(at.up - i / (STEPS - 1)) < 0.08)))
    # The door hangs on one post. Angle from it, 0 along one wall and 1 along the next.
    door = np.arctan2(z + half, x + half) / (np.pi / 2)
    hang = cube.corner_xyz[7]
    return {"hero": Hero("stab", 620, 1900), "score": Score(), "at": at, "half": half,
            "reach": np.array(reach, np.float32), "column": np.array(reach) < 0.42,
            "treads": np.array(treads), "door": door.astype(np.float32), "hang": hang,
            "from_bulb": (cube.xyz - hang).astype(np.float32),
            "bulb_gap": np.linalg.norm(cube.xyz - hang, axis=1),
            "cuts": [], "runs": np.clip(at.lane * 3 - 2, 0, 1) * at.post,  # only some strips let the blood run
            "cut_no": 0, "knife": np.full(4, 99.0), "stab_no": 0, "step": 0, "foot": 99.0,
            "swing": 0.0, "open": 0.0, "clock": 0.0, "slab": 99.0, "slab_no": 0, "eye": 0.0, "hum": 1.0,
            "ink": np.zeros((4, cube.n), np.float32)}


def slash(f, s):
    """A new cut: a tilted plane, and how far along it the blade has to travel."""
    n = s["cut_no"] = s["cut_no"] + 1
    rng = f.cube.rng
    lean = (1 if n % 2 else -1) * rng.uniform(0.35, 0.72)  # left, right, left, right
    turn = (n % 4) * np.pi / 2 + rng.uniform(0.1, 0.7)
    side = np.array([np.cos(turn), 0, np.sin(turn)])
    normal = np.array([side[0] * np.sin(lean), np.cos(lean), side[2] * np.sin(lean)])
    gap = (f.cube.xyz @ normal - rng.uniform(-0.65, 0.75)).astype(np.float32)
    way = ((f.cube.xyz @ side) / 3.7 + 0.5).astype(np.float32)
    s["cuts"] = s["cuts"][-2:] + [[0.0, gap, way, gap / -normal[1]]]


def render(f, rgb):
    s, c, k = f.state, f.colour, f.knob
    at, hero = s["at"], s["hero"]
    o = s["score"].follow(f, hero)
    ear, beats = o.ear, f.dt / o.span
    up, y, half = at.up, f.cube.xyz[:, 1], s["half"]
    if f.discontinuity:
        s["cuts"].clear()
        s["knife"][:] = 99.0
        s.update(slab=99.0, foot=99.0, step=0)
    alive = min(1.0, 3 * f.energy)
    # One sheet of brightness for each colour, mixed once at the end
    blood, gore, steel, bulb = s["ink"]
    s["ink"][:] = 0
    s["clock"] += beats
    clock = s["clock"]
    chorus = o.storm > 0.68
    second = o.drops > 0 and o.drops % 2 == 0  # knives and carving take turns after that
    # The fuse goes over the last bar before a chorus
    fuse = float(np.clip((o.togo - 1.0) / 3.0, 0, 1))
    scene = int(o.scene) % 3 if chorus else 3 + int(o.opened // 32) % 2

    # --- the house ------------------------------------------------------------------
    house = k["house"] * alive * fuse
    if not chorus:
        # One bulb on a cord. Its beam is a hard cone that swings through the frame.
        s["swing"] += beats * np.pi / 4
        # A bad contact: it sags now and then, slowly enough not to strobe
        bad = np.sin(clock * 1.7) * np.sin(clock * 0.61) > 0.72
        s["hum"] += ((0.12 if bad else 1.0) - s["hum"]) * (1 - np.exp(-beats / 0.10))
        aim = np.array([-0.62 + 0.55 * np.sin(s["swing"]), -0.8, -0.62 - 0.55 * np.sin(s["swing"])])
        aim /= np.linalg.norm(aim)
        ahead = s["from_bulb"] @ aim
        beam = np.clip((ahead / (s["bulb_gap"] + 1e-3) - 0.955) * 60, 0, 1)
        bulb += beam * house * s["hum"] * 0.55
        bulb += (s["bulb_gap"] < 0.30) * (0.35 + 0.75 * s["hum"]) * house
    # Someone on the stairs, one tread a kick. In the chase they run, and leave red prints.
    walking = not chorus or scene == 1
    s["foot"] += beats
    if walking and (ear.beat or ear.kick and scene == 1) and s["foot"] > 0.3:
        s["step"], s["foot"] = (s["step"] + 1) % STEPS, 0.0
    if walking:
        prints = 6 if scene == 1 else 2
        for back in range(prints):
            tread = s["treads"][(s["step"] - back) % STEPS]
            if back == 0:
                steel[tread] += house * (0.45 + 0.75 * np.exp(-s["foot"] / 0.5))
            else:
                (blood if scene == 1 else steel)[tread] += house * 0.5 * (1 - back / prints) ** 1.3
    # A door swings open over two bars and slams on the backbeat that ends them
    if scene in (2, 4):
        part = (clock % 8) / 8
        goal = 0.06 + 0.42 * part ** 1.5
        s["open"] += (goal - s["open"]) * (1 - np.exp(-beats / 0.12))
        gap = s["door"] - s["open"]
        leak = np.clip(-gap * 40, 0, 1) * (s["door"] > 0.03)
        edge = np.clip(1.5 - np.abs(gap) * 26, 0, 1)
        # and there's a figure standing in it
        where = 0.45 * s["open"]
        figure = (np.abs(s["door"] - where) < 0.05) & (up < 0.8)
        bulb += leak * ~figure * house * (0.28 + 0.12 * ear.thump)
        steel += edge * house * 0.9

    # --- knives ---------------------------------------------------------------------
    s["knife"] += beats
    all_four = o.drop and not second or f.pad["knives"].pressed
    if all_four:
        s["knife"][:] = 0.0
    elif ear.beat and chorus and scene != 1 and o.since > 3.5 and not (scene == 0 and second):
        s["knife"][s["stab_no"] % 4] = 0.0
        s["stab_no"] += 1
    whole = np.exp(-o.since / 2.5) if chorus else 0.0  # on the drop the blades shine from tip to handle
    for i, age in enumerate(s["knife"]):
        if age > 3.5:
            continue
        # Down in a sixth of a beat, stuck there, then pulled slowly out
        tip = 1 - min(1.0, age / 0.17) + max(0.0, age - 1.0) * 0.55
        blade = s["column"][i] * np.clip((up - tip) * 30, 0, 1)
        point = s["column"][i] * np.clip(1.5 - np.abs(up - tip - 0.03) / 0.05, 0, 1)
        shine = 1.35 * np.exp(-age / (0.8 + 1.4 * whole)) * alive
        steel += blade * shine * (0.35 + 0.65 * np.maximum(up, whole)) + point * shine
        # What comes out runs along the floor from where it went in
        if age > 0.15:
            pool = np.clip((1.9 * (1 - np.exp(-(age - 0.15) / 1.3)) - s["reach"][i]) * 14, 0, 1)
            fade = np.clip((3.5 - age) / 2, 0, 1)
            blood += pool * (up < 0.10) * fade * 1.0 * k["gore"] * alive

    # --- the second drop: a slab carved out of the house, swinging between two blades -----
    if o.drop and second or chorus and second and scene == 0 and ear.beat and ear.beats % 4 == 0:
        s["slab"], s["slab_no"] = 0.0, s["slab_no"] + 1
    s["slab"] += beats
    # The first cut takes a thick slab of the house, which is then pared down
    land = np.exp(-o.since / 2.5) if chorus and second else 0.0
    if chorus and second and scene == 0:
        lean = (0.85, -0.6, 0.45, -1.0)[s["slab_no"] % 4]
        turn = s["slab_no"] * 2.2 + 0.05 * clock
        normal = np.array([np.cos(turn) * np.sin(lean), np.cos(lean), np.sin(turn) * np.sin(lean)])
        thick = 0.10 + 0.22 * (1 - np.exp(-s["slab"] / 0.7)) * (1 - land) + 0.55 * land
        d = np.abs(f.cube.xyz @ normal + 0.25 * np.sin(0.4 * clock)) - thick
        meat = np.clip(0.5 - d * 25, 0, 1)
        lips = np.clip(1.5 - np.abs(d) / (0.05 + 0.09 * land), 0, 1)
        blood += meat * alive * k["gore"] * max(0.55 + 0.45 * ear.thump, min(1.0, 1.4 * land))
        steel += lips * alive * (0.5 + 0.8 * np.exp(-s["slab"] / 0.8))

    dim = o.light * (1 - 0.5 * hero.shine * hero.level * (1 - max(land, whole)))
    s["ink"] *= dim

    # --- eyes, the one thing the blown fuse leaves -------------------------------------
    s["eye"] += beats * 0.045
    watch = max(1 - fuse, 1 - o.light, 0.8 * (o.drive < 0.5), 0.55 * (scene == 3)) * alive
    if watch > 0.02 and clock % 7 > 0.35:  # a blink
        mid = 0.62 * half * np.sin(s["eye"] * 2 * np.pi)
        far = np.abs(up - 1) * 2.6 + np.abs(at.x - 1) * 1.3
        for eye in (-0.17, 0.17):
            dot = (np.abs(f.cube.xyz[:, 2] - mid - eye) < 0.09) & (far < 0.45)
            rgb[dot] += c["eyes"] * watch

    # --- the violins: cuts -----------------------------------------------------------------
    if hero.note and (not s["cuts"] or s["cuts"][-1][0] > 0.22) or f.pad["slash"].pressed:
        slash(f, s)
    level = k["cuts"] * alive * o.hero_light
    carving = chorus and second and scene == 0  # the slab is the star there, so cuts are only a glint
    for one in s["cuts"]:
        age = one[0]
        one[0] += beats
        if age > 2.4:
            continue
        _, gap, way, below = one
        drawn = np.clip((age * 7 + 0.12 - way) * 12, 0, 1)  # the blade crosses in a seventh of a beat
        wide = 0.05 + 0.07 * min(1.0, age * 2)
        wound = np.clip(1.6 - np.abs(gap) / wide, 0, 1) * drawn
        fresh, old = np.exp(-age / 0.22), np.exp(-age / (0.25 if carving else 0.7))
        blood += wound * (1.0 * old + 0.3 * fresh) * level
        steel += wound * fresh * 0.8 * level
        if carving:
            continue
        long = s["runs"] * 1.5 * max(0.0, age - 0.2) ** 0.8
        run = (below > 0) & (below < long)
        gore += run * 1.5 * np.clip((2.4 - age) / 1.6, 0, 1) * 0.55 * k["gore"] * level * drawn
    rgb += s["ink"].T @ np.stack([c[n] for n in ("blood", "gore", "steel", "bulb")])
    f.light("slash", c["blood"], 0.25 + 0.75 * hero.shine)
