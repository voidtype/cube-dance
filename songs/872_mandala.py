"""A sand mandala. Monks' funnels start in the corners and lay saffron, indigo and white grains
inward in mirrored bands, one band for every note, always the same on all four sides. The breakdown
leaves the finished pattern glowing while loose grains run through it. At the drop a flat hand sweeps
straight across, dragging the whole thing into a heap on one side, and a sharper pattern is stamped
out behind it by the drums. The hand comes back every four bars. On the second drop two hands meet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mandala - Malux Remix", "artist": "Camo & Krooked/Mefjus/Malux", "bpm": 175, "seconds": 249}
SWATCHES = {"saffron": "#ff8a00", "indigo": "#3a1cff", "white": "#fff1dc", "rust": "#c22a00"}
KNOBS = {"sand": Knob(1.0, 0.3, 1.4)}
PADS = {"hand": Pad("fire", "saffron")}
CELLS, PLANS = 7, 8
WAYS = np.array([(1, 0), (0, -1), (-1, 0), (0, 1)], np.float32)


def setup(cube):
    g, rng = Place(cube), cube.rng
    flat = np.abs(np.stack((g.x, g.y, g.z), 1))
    kin = np.where(flat.argmin(axis=1) == 1, 0, 1)  # posts, and rails: the four sides always match
    inner = np.sort(flat, axis=1)[:, 1]             # how far this strip sits from the outside
    inner = (inner - inner.min()) / np.ptp(inner)
    arm = np.clip(g.arm, 0, 0.999)
    cell = (arm * CELLS).astype(int)
    part = arm * CELLS % 1.0
    tint, mask = np.zeros((PLANS, cube.n), int), np.zeros((PLANS, cube.n), np.float32)
    for p in range(PLANS):
        hue = rng.permuted(np.tile([0, 1, 2, 0, 1, 0, 1], (2, 1)), axis=1)
        kind = rng.permuted(np.tile([0, 0, 2, 3, 4, 5, 5], (2, 1)), axis=1)
        k, tint[p] = kind[kin, cell], hue[kin, cell]
        shapes = (part < 0.84, part < 0.46, np.abs(part - 0.46) < 0.08 + 0.38 * inner, part * 2 % 1 < 0.5,
                  np.abs(part - 0.15 - 0.55 * inner) < 0.17, part < 0)  # block, bar, diamond, pair, chevron, bare floor
        mask[p] = np.choose(k, shapes)
    c = np.array([[1.0, 0.33, 0.0], [0.13, 0.05, 1.0], [1.0, 0.88, 0.72]], np.float32)
    return {"hero": Hero("lead", 280, 1300), "score": Score(), "at": g, "cell": cell, "kin": kin, "arm": arm,
            "tint": tint, "mask": mask, "ink": c, "mix": c[rng.integers(0, 3, cube.n)],
            "stripe": c[np.digitize(g.lane, (0.70, 0.92))], "age": np.full((2, CELLS), 99.0), "hot": np.zeros((2, CELLS)),
            "tip": 0, "plan": 0, "sweep": 9.0, "way": 0, "heap": 9.0, "old": 0, "old_on": np.zeros((2, CELLS)),
            "laid": 0, "run": 0.0, "point": 0.0, "last": 0}


def lay(s, power=1.0):
    """The funnels pour the next band. Posts and rails take turns, so the two weave together."""
    kin, cell = s["tip"] % 2, s["tip"] // 2 % CELLS
    s["age"][kin, cell], s["hot"][kin, cell] = 0.0, power
    s["tip"] += 1
    if s["tip"] % (2 * CELLS) == 0:
        s["plan"] = (s["plan"] + 1) % PLANS


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        st["age"][:], st["hot"][:], st["sweep"], st["heap"] = 99.0, 0.0, 9.0, 9.0
    alive = min(1.0, 3 * f.energy)
    st["age"] += beats
    st["hot"] *= np.exp(-beats / 0.7)
    st["point"] = max(0.0, st["point"] - beats / 0.5)
    st["run"] += beats * (0.12 + 0.2 * drive) * (-1 if f.reverse else 1)

    # --- the hand -----------------------------------------------------------------------
    again = s.storm > 0.6 and s.since < 900 and ear.beat and (ear.beats - s._began) % 16 == 0 and s.since > 8
    if s.drop or f.pad["hand"].pressed or again:
        st["old"], st["old_on"] = st["plan"], np.maximum(np.exp(-st["age"] / 40), 0.85 if s.drop else 0.0)
        st["plan"], st["sweep"], st["heap"] = (st["plan"] + 1) % PLANS, 0.0, 0.0
        st["way"], st["tip"] = (st["way"] + 1) % 4, 0
        st["age"][:], st["hot"][:] = 99.0, 0.0
    st["sweep"] += beats / (3.0 if s.since < 8 else 2.0)
    st["heap"] += beats

    # --- laying the pattern --------------------------------------------------------------
    if h.note and alive > 0.2:
        lay(st, 1.0)
    if ear.beat and s.storm > 0.5:
        lay(st, 0.8), lay(st, 0.8)
    if ear.snap and drive > 0.4:
        st["point"] = 1.0
    stay = 6.0 + 5.0 * (drive < 0.5) if s.storm < 0.5 else 3.2
    if drive < 0.5:  # in a breakdown it rests, whole, and light breathes in from the corners
        breath = 0.05 + 0.65 * np.exp(-np.square(((np.arange(CELLS) / CELLS - st["run"] * 1.6) % 1.0 - 0.5) / 0.16))
    else:
        breath = 0.0
    on = np.maximum(np.where(st["age"] < 99, np.exp(-st["age"] / stay), 0), breath * alive)
    on = np.clip((on - 0.18) * 6, 0, 1) * (0.25 + 0.6 * on)
    kin, cell, plan = st["kin"], st["cell"], st["plan"]
    fill = np.clip(st["age"][kin, cell] * 3.5 - g.grain + 0.15, 0, 1) if s.storm < 0.5 else 1.0
    fill = np.maximum(fill, breath > 0) if np.ndim(breath) == 0 else np.maximum(fill, 1.0)
    shake = 1 - 0.65 * ear.rumble * drive * (g.grain < 0.45)  # the bass makes the grains jump
    body = st["mask"][plan] * on[kin, cell] * shake * fill
    ink = st["ink"][st["tint"][plan]]

    sweep = st["sweep"]
    place = (g.x * WAYS[st["way"], 0] + g.z * WAYS[st["way"], 1])
    both = s.drops >= 2 and s.drops % 2 == 0
    if both:
        place = 1 - 2 * np.abs(place)
    if sweep < 1.15:
        front = -1.15 + 2.35 * sweep
        behind = front - place
        ahead = behind < 0
        rgb += ink * (body * ~ahead)[:, None]
        old = st["mask"][st["old"]] * st["old_on"][kin, cell] * 0.75
        rgb += st["ink"][st["tint"][st["old"]]] * (old * ahead)[:, None]
        drag = np.exp(-np.maximum(behind, 0) / 0.42) * ~ahead * (g.lane > 0.35)
        rgb += st["stripe"] * (0.75 * drag)[:, None]
        thick = 0.05 + 0.30 * np.clip(sweep, 0, 1)
        pile = (behind < 0.02) * (behind > -thick) * (g.grain > 0.25)
        rgb += st["mix"] * (0.95 * pile)[:, None]
        edge = np.clip(1.6 - np.abs(behind) / 0.045, 0, 1)
    else:
        rgb += ink * body[:, None]
        edge = None
        if st["heap"] < 13:  # the heap on the far side slumps to the floor
            left = 1 - st["heap"] / 13
            top = 2.3 * left ** 0.7 - 1.15 + 0.12 * np.sin(5 * (g.x + 2 * g.z))
            rgb += st["mix"] * (0.6 * (place > 0.87) * (g.y < top) * (g.grain > 0.45))[:, None]

    # the snare pricks a white bead in the middle of every edge
    rgb += c["white"] * (st["point"] ** 1.5 * drive * (g.arm > 0.955) * 0.9)[:, None]
    # loose grains running down the outside lanes in a breakdown
    fall = (g.up * 1.4 + st["run"] * 2.2 * (0.7 + 0.6 * g.lane) + g.lane * 7) % 1.0
    rgb += c["saffron"] * ((fall < 0.05) * (g.lane < 0.4) * (1 - min(1.0, drive * 1.4)) * 0.8 * alive)[:, None]

    rgb *= (1 - 0.35 * h.shine) * s.light * f.knob["sand"]
    if edge is not None:
        rgb += c["white"] * (edge * 1.15)[:, None]

    # --- the hero: the band being poured, and the eight funnel tips that pour it ----------
    show = s.hero_light * alive
    poured = st["hot"][kin, cell] * np.maximum(st["mask"][plan], 0.0) * fill
    rgb += (0.72 * ink + 0.28 * c["white"]) * (poured * show)[:, None]
    last = max(0, st["tip"] - 1)
    tip = (last // 2 % CELLS + 0.5) / CELLS
    spot = np.clip(1.6 - np.abs(st["arm"] - tip) * CELLS * 3.2, 0, 1) * (kin == last % 2)
    rgb += c["white"] * (spot * show * (0.10 + 0.90 * h.shine) * (sweep > 1.0))[:, None]
    f.light("hand", c["saffron"], 0.2 + 0.8 * s.storm)
