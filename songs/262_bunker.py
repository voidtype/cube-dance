"""A nuclear bunker, seen from inside. Four ideas, and how each looks on the frame:

The crack: one thin sheet of cold daylight leans through a gap in the wall, and the frame lights
only where it's cut. A lead note forces the gap wider. Dust falls all the time but only shows in it.
The doors: three slabs of steel, one per axis, in hazard yellow with truly black bars. The bass is
the hero: every growl heaves the next door right across the cube, daylight along its leading lip.
The bolts: on a kick, short steel bars shoot out of four corners and draw back.
The breach: every drop breaks the bunker open another way, daylight flooding in behind the wreckage.
One: two leaves of the wall go, the right on the beat and the left a beat later. Two: the hatch is
blown up off the floor. Three: the box shears corner to corner, hazard one side, alarm the other.
Four: a blast rolls out of one low corner. Five: both walls at once, white where they cross.

The intro has a doorway torn in two, a corner of it up high and the other down low, and the crack. A breakdown is
a power cut: a tilted red beacon turns alone, one beam aimed up and one down, each slicing a corner clean off the frame,
yellow where it cuts the daylight, and one torch walks the frame a step at a time. A chorus moves on
every eight bars: doors heaved across, doors on hinges, an airlock clamping shut round the beacon, and
the vault wheel, its front spokes cranked one way and its back ones the other by each bass note. Two
doors that meet turn red where they cross. Each drop leaves the daylight on the doors a little wider.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, turned

API = 1
SONG = {"title": "Bunker", "artist": "Culture Shock", "bpm": 174.0, "seconds": 281}
SWATCHES = {"hazard": "#ffb400", "day": "#cfe6ff", "alarm": "#ff1408", "steel": "#2c4a78"}
KNOBS = {"doors": Knob(1.0, 0.2, 1.4), "dust": Knob(1.0, 0, 2), "crack": Knob(1.0, 0.3, 2.5)}
PADS = {"breach": Pad("fire", "day"), "lockdown": Pad("hold", "alarm")}
HINGES = ((-1, -1), (1, 1), (1, -1))  # the posts the three doors hang on


def torn(p, x, z, up):
    """Half a doorway: a jamb snapped off on a slant, and the sill or lintel it still holds."""
    side, y = np.abs(p[:, 2] - z) < 0.2, p[:, 1] * up
    along = np.abs(p[:, 0] - x)
    return side & ((along < 0.2) & (y > 0.05 + 0.8 * (along - 0.1)) | (y > 0.8) & (along < 1.35))


def breach(p, bars, b, kind):
    """What's lit ``b`` beats after a drop: hazard, alarm and daylight, all with hard sides."""
    go = 1 - np.exp(-b / 1.1)
    flood = 0.6 * np.exp(-b / 2.0)  # how deep the daylight stands behind the wreckage
    none = np.zeros(len(p), bool)
    x, y, z = p.T
    if kind == 0:
        late = 1 - np.exp(-max(0.0, b - 1) / 1.1)
        edge = np.abs(x + 0.22 * np.sign(x) * y) - 0.4 - 0.72 * np.where(x > 0, go, late)
        return (edge > 0) & (edge < 0.5) & bars, none, (edge <= 0) & (edge > -flood) & ((x > 0) | (b >= 1))
    if kind == 1:
        edge = y + 0.3 * x + 0.35 - 1.6 * go
        return (edge > 0) & (edge < 0.6) & bars, none, (edge <= 0) & (edge > -1.8 * flood)
    if kind == 2:
        d = (x + z) * 0.707
        gap = 0.12 + 0.75 * go
        return (d > gap) & (d < gap + 0.6) & bars, (d < -gap) & (d > -gap - 0.6) & ~bars, \
            (np.abs(d) < gap) & (np.abs(d) > gap - 0.6 * flood)
    if kind == 3:
        edge = np.sqrt((x + 1) ** 2 + (y + 1) ** 2 + (z - 1) ** 2) - 1.3 - 2.0 * go
        return (edge > 0) & (edge < 0.55) & bars, (edge < -flood) & (edge > -flood - 0.45) & ~bars, \
            (edge <= 0) & (edge > -flood)
    wide = 0.66 + 0.36 * go
    one, two = (np.abs(np.abs(v) - wide) < 0.2 for v in (x, z))
    both = one & two & (x * z > 0)  # two posts go white, one hazard, one alarm
    return one & ~both & bars & (z < 0), two & ~both & ~bars & (x < 0), both | (one ^ two) & (y > 0.75) & (b < 1)


def setup(cube):
    p = np.asarray(cube.xyz, np.float32) / np.abs(cube.xyz).max()
    # Dust falls in thin columns, so a rail shows it as single points and a post as a trickle
    col = (np.floor((p[:, 0] + 2) * 17) * 71 + np.floor((p[:, 2] + 2) * 17)).astype(int)
    chance = cube.rng.random(col.max() + 1).astype(np.float32)[col]
    corner = np.asarray(cube.corner_xyz) / 1.3
    near = np.linalg.norm(p[:, None] - corner[None], axis=2)
    return {"hero": Hero("bass", 60, 260), "lead": Hero("lead", 360, 820), "score": Score(), "at": Place(cube),
            "p": p, "col": chance, "bars": p.sum(axis=1), "arm": near.min(axis=1).astype(np.float32),
            "odd": near.argmin(axis=1) % 2,
            "gap": 0.0, "lean": 0.0, "fall": 0.0, "roll": 0.0, "beacon": 0.0, "side": 0,
            "pos": np.array([-1.0, -1.0, -1.0]), "goal": np.array([-1.0, -1.0, -1.0]),
            "glow": np.zeros(3), "door": 0, "swing": np.zeros(3), "turn": np.zeros(3),
            "wheel": 0.0, "crank": 0.0, "quiet": 0.0, "count": 0, "steps": 0.0, "torch": Walkers(cube, 1),
            "round": np.arctan2(p[:, 1], p[:, 0]), "clamp": 1.0, "shut": 1.0, "breach": 99.0, "kind": 0, "pads": 0, "drops": 0}


def render(f, rgb):
    st, h, lead = f.state, f.state["hero"], f.state["lead"]
    s = st["score"].follow(f, h)
    lead.hear(f.audio, s.ear, f.dt, s.span)
    p, beats = st["p"], f.dt / s.span
    yellow, day, red, steel = (f.colour[k] for k in ("hazard", "day", "alarm", "steel"))
    if f.discontinuity:
        st["glow"][:], st["breach"] = 0, 99.0
    st["breach"] += beats
    if s.drops < st["drops"] and not f.discontinuity and st["count"]:
        st["count"] -= 1  # the score took that one back: it was only the end of a loop
        st["breach"] = 99.0
    st["drops"] = s.drops
    if s.drop:
        st["breach"], st["kind"] = 0.0, st["count"] % 5
        st["count"] += 1  # not s.drops, which starts again when the DJ jumps
    elif f.pad["breach"].pressed:  # a breach of its own, that doesn't use up one of the song's
        st["pads"] += 1
        st["breach"], st["kind"] = 0.0, (st["count"] + 1 + st["pads"] % 3) % 5
    kind = st["kind"]
    raging = s.storm > 0.55 or f.pad["lockdown"].held
    st["roll"] += beats * 0.12
    st["fall"] += beats * (0.05 + 0.10 * s.storm)
    st["lean"] += beats / 64
    out = st["count"] > 0 and not raging  # the power is cut
    st["quiet"] += (out - st["quiet"]) * (1 - np.exp(-beats / 1.5))
    st["beacon"] += beats / (4 if raging else 16)

    # The bass heaves the next door
    if h.note:
        k = st["door"] = (st["door"] + 1) % 3
        st["goal"][k] *= -1
        st["turn"][k] += np.pi / 2
        st["crank"] += np.pi / 3
        st["glow"][k] = 1.0
        st["shut"] = 0.42 if st["shut"] > 0.7 else 1.0
    pull = 1 - np.exp(-beats / 0.22)
    st["pos"] += (st["goal"] - st["pos"]) * pull
    st["swing"] += (st["turn"] - st["swing"]) * pull * 0.8
    st["clamp"] += (st["shut"] - st["clamp"]) * pull
    st["wheel"] += (st["crank"] - st["wheel"]) * pull
    keep = np.exp(-beats / 2.2)
    st["glow"] = np.maximum(st["glow"] * keep, 0)
    st["glow"][st["door"]] = max(st["glow"][st["door"]], 0.85 * h.level, 0.6 * raging)

    # The crack of daylight, and the dust that only shows in it
    st["gap"] += ((0.045 + 0.17 * lead.level) * (1 - 0.45 * st["quiet"]) * f.knob["crack"] - st["gap"]) * (1 - np.exp(-beats / 0.5))
    q = turned(p, 0.9 * np.sin(st["lean"] * 6.283), 0.0, 0.32 + 0.25 * np.sin(st["lean"] * 4.1))
    sheet = np.abs(q[:, 0] - 0.35 * np.sin(st["lean"] * 9.0))
    dim = 1 - 0.8 * s.storm
    crack = inside(sheet - st["gap"], 0.015) * (0.45 + 0.55 * lead.shine)
    mote = ((p[:, 1] * 0.5 + st["fall"] + st["col"] * 7) % 1.0 < 0.035) & (st["col"] < 0.75)
    seen = np.clip(1 - sheet / 0.75, 0.0, 1) ** 1.5
    rgb += (np.maximum(crack, mote * seen * 0.8 * f.knob["dust"]) * dim)[:, None] * day

    # The beacon: a red lamp with two heads. Alone in the dark when the power's cut, yellow where it meets daylight
    act = (max(st["count"], 1) - 1 + s.scene) % 4
    ray = np.zeros(len(p), bool)
    if st["quiet"] > 0.02 or raging and act == 2:
        # Its two beams point opposite ways, one up and one down: each cuts a corner, then a whole rail, off the frame
        a = st["beacon"] * 2 * np.pi
        ray = np.abs(0.816 * (p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a)) + 0.577 * p[:, 1]) > 1.1
    if st["quiet"] > 0.02:
        meet = ray & (sheet < st["gap"] + 0.12)
        rgb[ray] = red * st["quiet"]
        rgb[meet] = yellow * st["quiet"]
        # One torch, a step a beat, resting between
        st["steps"] += beats
        st["torch"].move(beats * 0.8 * max(0.0, np.sin(st["steps"] * 2 * np.pi)))
        lamp = st["torch"].light(0.42)[:, 0] > 0.35
        rgb[lamp] = day * st["quiet"]

    # Bolts
    if s.drive > 0.3:
        if s.ear.beat:
            st["side"] ^= 1
        reach = 0.62 * s.ear.thump
        bolt = (st["arm"] < reach) & (st["arm"] > reach - 0.2) & (st["odd"] == st["side"])
        rgb += (bolt * s.ear.thump)[:, None] * (steel * 2)

    rgb *= s.light
    bars = (st["bars"] * 1.35 + st["roll"]) % 1.0 < 0.55
    paint, lip, hot = np.zeros((3, len(p)), np.float32)
    sill = 0.05 + 0.025 * min(st["count"], 5)  # the daylight on a moving door
    if st["breach"] < 4:  # the doors come in on the next bar
        b = st["breach"]
        fade = min(1.0, (4 - b) / 1.2)
        a, c, d = breach(p, bars, b, kind)
        paint, hot, lip = a * fade, c * fade, d * np.exp(-b / 4) * fade
    elif not raging:
        # A doorway at a time, corner to corner: the door isn't moving yet
        x, z = HINGES[st["door"]]
        up = 1 if st["door"] % 2 else -1
        jamb = np.maximum(torn(p, x, z, up), 0.6 * torn(p, -x, -z, -up))
        paint = jamb * bars * (0.5 + 0.5 * st["glow"][st["door"]]) * (0.5 + 0.5 * min(1, s.drive * 1.5))
        paint = paint * (1 - st["quiet"])
    elif act < 2:
        doors = np.zeros((3, len(p)), np.float32)
        for k, (x, z) in enumerate(HINGES):
            if act == 0:
                way = np.sign(st["goal"][k])
                d = p[:, (1, 0, 2)[k]] - st["pos"][k]
                door, moving = np.abs(d) < 0.17, 2 * abs(st["goal"][k] - st["pos"][k])
                light = np.abs(d * way - 0.17 - sill) < sill
            else:
                a = st["swing"][k] + k * np.pi / 2
                u, v = p[:, 0] - x, p[:, 2] - z
                near, off = np.abs(u * np.cos(a) + v * np.sin(a)) < 2.2, v * np.cos(a) - u * np.sin(a)
                door, moving = near & (np.abs(off) < 0.15), 1.5 * abs(st["turn"][k] - st["swing"][k])
                light = near & (np.abs(off - 0.15 - sill) < sill)
            doors[k] = door * st["glow"][k] * (st["glow"][k] > 0.2)
            lip = np.maximum(lip, light * min(1.0, moving))
        top = np.maximum(doors[0], doors[1])
        both = np.maximum(np.minimum(doors[0], doors[1]), np.minimum(top, doors[2]))  # where two doors cross
        hot = both * (both > 0.2)
        paint = np.maximum(top, doors[2]) * bars * (hot == 0)
    elif act == 2:
        # The clamp closes on each axis in turn, so the frame always cuts its jaws
        size, k = st["clamp"], st["door"]
        far = np.abs(p[:, k]) - size
        jaw = (np.abs(far) < 0.17) * max(0.4, st["glow"][k])
        paint = jaw * bars * ~ray
        lip = np.maximum((np.abs(far + 0.17 + sill) < sill) * min(1.0, 3 * abs(st["shut"] - size)), jaw * ray)
        hot = ray * (jaw == 0)
    else:
        # The vault wheel: front and back spokes go opposite ways, a notch a note, daylight leading
        way = np.where(p[:, 2] > 0, 1.0, -1.0)
        notch = (st["round"] * way - st["wheel"]) * 3 / (2 * np.pi) % 1.0
        on = 0.3 + 0.7 * st["glow"].max()
        spoke = (notch < 0.24) * on
        paint, hot = spoke * (way > 0), spoke * (way < 0)
        moving = min(1.0, 2 * abs(st["crank"] - st["wheel"]))
        lip = ((notch >= 0.24) & (notch < 0.24 + sill)) * moving
    level = f.knob["doors"] * s.hero_light
    solid = np.maximum(np.maximum(paint, lip), hot)
    rgb *= (1 - np.clip(solid * 1.5, 0, 1))[:, None]
    rgb += (paint * level * (lip == 0))[:, None] * yellow + (lip * level)[:, None] * day
    rgb += (hot * level * (lip == 0))[:, None] * red
    if f.pad["lockdown"].held:
        rgb[:] = rgb.max(axis=1, keepdims=True) * red
