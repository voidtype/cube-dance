"""A field of solar mirrors. One gold sun wanders round the front of the cube, jumping on the kick and
swelling with the voice. Eight mirrors, one in each corner, tilt after it, each a little late, and on the
snare they throw pale glints out along the bars, the nearest first. At the drop they all lock on: beams from
every corner pour along the frame into a single front edge until it burns white-hot and heat runs out of it.
Every eight bars the field finds another front edge. From the second drop it burns two at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Follow the Light - Pola & Bryson Remix", "artist": "Sub Focus/Pola & Bryson", "bpm": 174.0,
        "seconds": 305}
SWATCHES = {"gold": "#ffae12", "glint": "#c4dcff", "hot": "#fffbea", "ember": "#ff4a08", "sky": "#1f49ff"}
KNOBS = {"sun": Knob(1.0, 0.3, 1.6), "beams": Knob(1.0, 0.2, 1.5)}
PADS = {"glint": Pad("fire", "glint")}
LAG = np.array([2.6, 0.7, 3.2, 0.4, 3.6, 1.1, 2.2, 0.55], np.float32)  # beats each mirror is late


def setup(cube):
    g = Place(cube)
    p = np.stack((g.x, g.y, g.z), 1)
    along = np.abs(p).argmin(axis=1)
    rows = np.arange(cube.n)
    snapped = np.where(p >= 0, 1.0, -1.0)
    snapped[rows, along] = p[rows, along]
    x, y, z = snapped.T

    def field(a, axis):  # how far a beam still has to go to a front edge: 0 on it, up to 5 half edges
        off = 1 - a + 1 - z
        on = (along == axis) & (off < 0.1)
        free = np.abs(snapped[:, axis])
        return np.where(on, 0.0, off + (along == axis) * (1 - free)).astype(np.float32), on

    fields = [field(y, 0), field(-x, 1), field(-y, 0), field(x, 1)]  # top, left, bottom, right
    away = (cube.xyz - cube.corner_xyz[g.near]).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1100), "score": Score(), "at": g,
        "xyz": cube.xyz.astype(np.float32), "corners": np.asarray(cube.corner_xyz, np.float32),
        "fields": fields, "pairs": [np.minimum(fields[i][0], fields[(i + 2) % 4][0]) for i in range(4)],
        "away": away, "plate": np.clip((0.62 - np.linalg.norm(away, axis=1)) * 10, 0, 1).astype(np.float32),
        "weight": np.where(g.z > 0.7, 1.0, 0.5).astype(np.float32),
        "tilt": np.tile(np.array([0.0, 1.0, 0.0], np.float32), (8, 1)),
        "sun": 0.5, "goal": 0.5, "way": 1.0, "flow": 0.0, "glint": 99.0, "from": np.zeros(8, np.float32),
        "kick": 0.0, "snap": 0.0, "trail": np.zeros(cube.n, np.float32), "burn": 0.0,
    }


def on_front(lap):
    """A place on the front square: 0 is the top left corner, then clockwise, 4 is once round."""
    side, a = int(lap % 4), 2.6 * (lap % 1.0) - 1.3
    x, y = ((a, 1.3), (1.3, -a), (-a, -1.3), (-1.3, a))[side]
    return np.array([x, y, 1.2], np.float32)


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, g = s.ear, dt / s.span, st["at"]
    alive = min(1.0, 3 * f.energy)
    drive, weight = s.drive, st["weight"]
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))  # nothing burns until they lock on
    if f.discontinuity:
        st["trail"][:] = 0
        st.update(kick=0.0, snap=0.0, glint=99.0, burn=0.0)
    if s.drop:
        st["kick"], st["burn"] = 1.0, 1.0
    if ear.kick or ear.beat and ear.beats % 2 == 0:
        st["kick"] = 1.0
        if s.togo > 16:
            st["goal"] += 0.27 * st["way"]
    if ear.beat and ear.beats % 32 == 0:
        st["way"] = -st["way"]  # it changes its mind
    st["kick"] *= np.exp(-beats / 0.55)
    st["snap"] *= np.exp(-beats / 0.6)
    st["burn"] *= np.exp(-beats / 3.0)
    kick, snap = st["kick"], st["snap"]

    # --- the sun
    st["goal"] += st["way"] * beats * (0.05 + 0.10 * h.level)
    if s.togo <= 16:  # it climbs to the top edge and waits there
        aim = np.round((st["goal"] - 0.5) / 4) * 4 + 0.5
        st["goal"] += (aim - st["goal"]) * (1 - np.exp(-beats / 3))
    st["sun"] += (st["goal"] - st["sun"]) * (1 - np.exp(-beats / 0.30))
    sun = on_front(st["sun"])
    far = np.sqrt(np.square(st["xyz"] - sun).sum(axis=1))
    to = sun - st["corners"]
    range_ = np.sqrt(np.square(to).sum(axis=1)) + 1e-3
    aim = to / range_[:, None]
    aim[range_ < 0.35] = st["tilt"][range_ < 0.35]
    late = 1 - np.exp(-beats / (LAG * (1 - 0.8 * storm)))
    st["tilt"] += (aim - st["tilt"]) * late[:, None]
    st["tilt"] /= np.linalg.norm(st["tilt"], axis=1, keepdims=True) + 1e-4
    if (ear.snap and st["glint"] > 0.7) or f.pad["glint"].pressed:
        st["snap"], st["glint"] = 1.0, 0.0
        st["from"] = range_ * 0.22  # beats before each mirror answers
    st["glint"] += beats
    calm = (1 - storm) * alive
    build = 0.2 + 0.8 * min(1.0, s.togo / 16) if s.togo < 16 else 1.0

    # --- the mirrors: a plate cuts the bars wherever it's turned edge on
    if calm > 0.01:
        n = st["tilt"][g.near]
        off = np.abs(np.einsum("ij,ij->i", st["away"], n))
        plate = np.clip(1.6 - off / 0.045, 0, 1) * st["plate"] * weight
        rgb += c["glint"] * (plate * calm * build * (0.42 + 0.75 * snap + 0.15 * h.level))[:, None]
        rgb += c["sky"] * (st["plate"] * (1 - plate) * weight * calm * build * 0.36 * drive * kick)[:, None]
        # and the glints they throw run out along the bars until two meet
        if st["glint"] < 3:
            gone = (st["glint"] - st["from"][g.near]) * 1.15
            tail = gone - g.arm
            ray = (tail > 0) * (tail < 0.34) * np.clip(2.4 - gone, 0, 1)
            rgb += c["glint"] * (ray * weight * calm * build * k["beams"] * (0.35 + 0.65 * drive))[:, None]

    # --- locked on: every beam pours into one front edge
    if storm > 0.01:
        two = s.drops >= 2
        one = s.scene % 4 if not two else s.scene % 2
        reach, edge = st["fields"][one]
        if two:
            reach, edge = st["pairs"][one], edge | st["fields"][one + 2][1]
        st["flow"] += beats * (0.85 + 1.1 * kick)
        size = 1.05 - 0.25 * (s.scene % 2)
        beam = (reach / size + st["flow"]) % 1.0  # the front of each pulse is its hard end
        long = 0.30 * np.where(weight > 0.9, 1.0, 0.55) + 0.10 * snap
        pulse = (beam < long) * (0.35 + 0.65 * (1 - beam / 0.6).clip(0, 1)) * ~edge
        close = np.clip(1.3 - 0.32 * reach, 0.12, 1)
        amp = storm * alive * k["beams"]
        rgb += c["glint"] * (pulse * close * weight * amp * (0.62 + 0.55 * snap))[:, None]
        rgb += c["sky"] * (pulse * (reach > 1.2) * weight * amp * 0.9)[:, None]
        # heat runs out of the edge on every kick and glows with the bass
        heat = 0.16 + 0.30 * ear.rumble + 0.62 * kick + 0.8 * st["burn"]
        hot = np.clip(1 - reach / heat, 0, 1) * ~edge
        rgb *= (1 - 0.8 * hot * storm)[:, None]
        rgb += (c["ember"] * (hot * amp * 1.1)[:, None] + c["gold"] * (hot * hot * amp)[:, None])
        rgb += c["hot"] * (edge * storm * alive * (0.72 + 0.6 * kick))[:, None]
        # all the mirrors flash as they push
        rgb[f.cube.corners] += c["glint"] * (storm * alive * 0.55 * snap)

    rgb *= s.light

    # --- last, the sun itself, with the warm path it has come along
    shown = alive * s.hero_light * k["sun"] * (1 - 0.85 * storm)
    size = 0.33 + 0.16 * h.level + 0.16 * kick * drive
    disc = np.clip((size - far) * 12, 0, 1)
    st["trail"] *= np.exp(-beats / 0.9)
    np.maximum(st["trail"], disc, out=st["trail"])
    halo = np.clip(1 - far / (size * 2.2), 0, 1) ** 2
    if shown > 0.02:
        rgb *= (1 - 0.85 * disc * shown)[:, None]
        rgb += c["gold"] * (shown * (0.50 * st["trail"] * (1 - disc) + halo * (0.35 + 0.5 * h.level)))[:, None]
        rgb += (c["gold"] * 0.55 + c["hot"] * 0.45) * (disc * shown * (0.85 + 0.4 * kick))[:, None]
    f.light("glint", c["glint"], 0.2 + 0.8 * snap)
