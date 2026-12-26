"""A plastic slip-and-slide on a hot lawn. One long wet strip of banana yellow drops down a front post
and runs out along the front floor over dark green grass.

Coral and teal shapes take a lazy run-up along the front roof edge, flop over the corner with a splash
and glide the length of the strip far too smoothly, slowing as they go. Every sung syllable is a wet
glint running down the plastic, and the kick is a ripple under it. The drop turns the hose on: aqua
arcs over the top, everyone goes at once, overshoots the end and skims round the floor on their
bellies. Every eight bars the slide is laid out again: from the left, from the right, or from both
sides so that they meet in the middle.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1.01. Slide", "artist": "", "bpm": 104.04, "seconds": 230}
SWATCHES = {"banana": "#ffcf0a", "coral": "#ff3f3a", "teal": "#00b8a4", "lawn": "#0c7a1c", "water": "#8fe8ff"}
MANY = 8


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.72

    def way(x):
        """Distance along the slide, 1 is one edge: roof 0-1, post 1-2, floor 2-3, then round the lawn 3-6."""
        d = np.full(cube.n, -9.0, np.float32)
        roof, post, floor = front & (y > 0.72), front & (x < -0.72), front & (y < -0.72)
        d[roof] = ((1 - x) / 2)[roof]
        d[post] = (1 + (1 - y) / 2)[post]
        d[floor & ~post] = (2 + (x + 1) / 2)[floor & ~post]
        low = (y < -0.72) & ~front
        side = low & (x > 0.72)
        d[side] = (3 + (1 - z) / 2)[side]
        rear = low & (z < -0.72) & ~side
        d[rear] = (4 + (1 - x) / 2)[rear]
        last = low & (x < -0.72) & ~rear
        d[last] = (5 + (z + 1) / 2)[last]
        return d

    lanes = []
    for d in (way(x), way(-x)):   # the lights of each slide in order, so a shape touches only its own
        order = np.argsort(d, kind="stable")
        order = order[d[order] > -1]
        lanes.append((order, d[order]))
    return {
        "hero": Hero("voice"), "score": Score(fade=False), "at": at, "lanes": lanes,
        "grass": (cube.rng.random(cube.n) > 0.55) & (y < -0.72), "front": front,
        "gone": np.full(MANY, 99.0), "lane": np.zeros(MANY, int), "hue": np.zeros(MANY, int),
        "next": 0, "count": 0, "clock": 0.0, "kick": 0.0, "snare": 0.0, "hose": 0.0, "spray": 0.0,
        "glints": np.full(5, 99.0), "glint": 0, "ripple": 99.0, "lay": np.array([1.0, 0.0]),
    }


def part(lane, low, high):
    """The lights of a slide between two places along it, and how far along each one is."""
    a, b = np.searchsorted(lane[1], (low, high))
    return lane[0][a:b], lane[1][a:b]


def glide(t, far):
    """Where someone is, t beats after setting off: a lazy run-up, a flop, then a long smooth slide."""
    run = np.clip(t / 2.0, 0, 1)
    slide = np.clip((t - 2.0) / 5.5, 0, 1)
    return 0.15 + 0.75 * run**1.4 + (far - 0.9) * (1 - (1 - slide) ** 2.4)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        st["gone"][:] = 99
        st["glints"][:] = 99
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["gone"] += beats
    st["glints"] += beats
    st["ripple"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.35)

    # The hose is on from the drop for as long as the band plays
    on = drive if s.drops else 0.0
    st["hose"] += (on - st["hose"]) * (1 - np.exp(-beats / (0.25 if on > st["hose"] else 2)))
    if s.drop:
        st["hose"] = 1.0
    hose = st["hose"]
    st["spray"] += beats * (0.35 + 0.5 * ear.air)
    hush = float(np.clip(s.togo / 7, 0.0, 1)) if s.togo < 7 else 1.0

    since = s.since if s.since < 900 else st["clock"]
    scene = int(since // 32) % 3
    if s.drops == 0:
        lay = (1.0, 0.0) if scene != 1 else (0.0, 1.0)
    else:
        lay = ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0))[(scene + s.drops - 1) % 3]
    st["lay"] += (np.array(lay) - st["lay"]) * (1 - np.exp(-beats / 0.7))
    if s.drop:
        st["lay"][:] = lay
    both = min(lay) > 0

    # Who goes next: one a bar in the quiet, one every other beat with the drums, the whole queue at the drop
    if s.drop:
        for i in range(MANY):
            st["gone"][i], st["lane"][i], st["hue"][i] = 1.5 - 0.75 * (i // 2), i % 2 if both else int(lay[1]), i % 2
    elif ear.beat:
        st["count"] += 1
        if st["count"] % (2 if drive > 0.5 else 4) == 0 and hush > 0.9:
            for lane in ((0, 1) if both else (int(lay[1]),)):
                i = st["next"] % MANY
                st["gone"][i], st["lane"][i], st["hue"][i] = 0.0, lane, (st["count"] // 2 + lane) % 2
                st["next"] += 1
        st["ripple"] = 0.0
    if h.note:
        st["glints"][st["glint"] % 5] = 0.0
        st["glint"] += 1

    # --- the lawn, and a warm evening on the back posts ---
    rgb += c["lawn"] * (st["grass"] * (0.34 + 0.30 * st["kick"] * drive) * alive)[:, None]

    # --- the hose: aqua arcs that go up from the corners and fall across the frame ---
    if hose > 0.02:
        arc = 1 - np.square(at.x) * 0.9 + 0.35 * at.z
        drops_ = (arc * 1.2 + at.up * 0.9 - st["spray"]) % 1.0
        wet = np.clip((0.17 + 0.10 * st["snare"] - drops_) * 14, 0, 1) * (at.y > -0.72)
        rgb += c["water"] * (wet * hose * (0.42 + 0.55 * st["snare"]))[:, None]

    # --- the strip ---
    for k in (0, 1):
        laid = st["lay"][k]
        if laid < 0.03:
            continue
        end = 1.0 + 2.0 * laid * hush
        if both or min(st["lay"]) > 0.5:
            end = min(end, 2.5)  # two slides meet in the middle of the floor
        idx, d = part(st["lanes"][k], 0.96, end)
        wave = np.exp(-np.square((d - 1 - 1.6 * st["ripple"]) / 0.16)) * drive
        rgb[idx] += c["banana"] * (laid * alive * (0.36 + 0.14 * h.level + 0.45 * wave + 0.10 * hose))[:, None]
        for g in st["glints"]:
            if g < 2.2:
                at_ = 1.0 + 0.95 * g
                idx, d = part(st["lanes"][k], max(0.96, at_ - 0.15), min(end, at_ + 0.15))
                shine = np.exp(-np.square((d - at_) / 0.07)) * np.exp(-g / 1.4)
                rgb[idx] += c["water"] * (shine * laid * alive * 0.85)[:, None]

    rgb *= 0.25 + 0.75 * hush

    # --- the sliders: solid shapes, on top of everything ---
    for i in range(MANY):
        t = st["gone"][i]
        if t < 0 or t > 8.5:
            continue
        meet = both and s.since > 8
        far = 2.42 if meet else 5.4 if hose > 0.4 else 2.85
        lane = st["lanes"][st["lane"][i]]
        pos = glide(t, far)
        flat = np.clip((t - 1.8) * 4, 0, 1)                   # upright on the run, long on the belly
        size = 0.075 + 0.105 * flat + 0.02 * np.sin(6.283 * t) * (1 - flat)
        fade = float(np.clip((8.5 - t) * 1.2, 0, 1)) * alive
        hue = c["teal"] if st["hue"][i] else c["coral"]
        idx, _ = part(lane, pos - size, pos + size)
        rgb[idx] = rgb[idx] * (1 - fade) + hue * fade
        if t > 2:                                             # the wet it leaves behind
            idx, d = part(lane, pos - size - 0.55, pos - size)
            rgb[idx] += hue * ((1 - (pos - size - d) / 0.55) * fade * 0.40)[:, None]
        # the flop, and the splash when two meet
        for when, where in ((2.0, 1.0), (6.0, 2.5)) if meet else ((2.0, 1.0),):
            hit = t - when
            if 0 < hit < 1.6:
                reach = 0.42 * np.sqrt(hit)
                for spot in (where - reach, where + reach):
                    idx, _ = part(lane, spot - 0.05, spot + 0.05)
                    rgb[idx] += c["water"] * (np.exp(-hit / 0.6) * fade)
