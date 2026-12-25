"""An untuned television with something alive in the snow.

Four ideas. SNOW: a dirty blue band of blocky static rolling through the frame like a lost vertical hold.
SOMETHING: a solid moving in there, received as three ghosts, one red, one green, one blue, that don't
line up. TUNING: every note of the riff snaps the ghosts together into one clean white shape and the snow
drops out; then the signal slips and the colours come apart again. CHANNELS: every eight bars it's another
broadcast: a prowling ball, a tilted ring, rabbit ears feeling for a signal, a torn colour-bar card.

The intro is one band of snow with a hole in it where the something is. The breakdown is stray specks and
three slow ghosts creeping towards each other. The first drop is the tube switching on, a white line that
splits and opens the picture upwards and downwards. The next opens sideways, in negative: the something is
now a hard black hole in burning phosphor. After that there are two of them, and the other one only comes in on red.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, cone, inside, slab, turned

API = 1
SONG = {"title": "This Noise", "artist": "Deadmau5", "bpm": 128, "seconds": 423}
SWATCHES = {"snow": "#7892d8", "red": "#ff1230", "green": "#08f060", "blue": "#1838ff", "white": "#fff4e4"}
KNOBS = {"snow": Knob(1.0, 0, 1.6), "ghosting": Knob(1.0, 0, 2)}
PADS = {"tune in": Pad("hold", "white"), "lose it": Pad("hold", "blue"), "channel": Pad("fire", "green")}
FRAMES = 64


def setup(cube):
    cell, count = np.zeros(cube.n, int), 0
    for run in cube.runs:  # static in blocks of six lights, big enough to read from far away
        size = run.stop - run.start
        cell[run] = count + np.arange(size) // 6
        count += (size + 5) // 6
    return {
        "hero": Hero("lead", 280, 950), "score": Score(), "at": Place(cube),
        "cell": cell, "static": cube.rng.random((FRAMES, count)).astype(np.float32),
        "tears": cube.rng.uniform(-1, 1, (FRAMES, 12)).astype(np.float32),
        "row": np.clip((cube.xyz01[:, 1] * 12).astype(int), 0, 11),
        "clock": 0.0, "roll": 0.0, "walk": 0.0, "lurch": 0.0, "loss": 1.0, "tear": 0.0, "torn": 0,
        "zap": 0, "thump": 0.0,
    }


def something(xyz, channel, walk, off):
    """Metres to the thing that's on this channel. ``off`` is how far out of register it's received."""
    a = walk + off
    if channel == 0:  # it prowls round the outside, ducking and rising
        where = (1.25 * np.cos(a), 0.95 * np.sin(1.7 * walk) + 0.4 * off, 1.25 * np.sin(a))
        return ball(xyz - np.array(where, np.float32), 0.76)
    if channel == 1:  # a sheet that lurches round, so its cut is a broken ring
        return slab(turned(xyz, a, 0.75 + 0.25 * np.sin(0.6 * walk), 0.5 * off, (0, 0.55 * off, 0)), 0.10)
    if channel == 2:  # rabbit ears: two rods out of the floor
        lean = 0.62 + 0.25 * np.sin(1.3 * walk)
        base = (0, -1.3, 0)
        return np.minimum(cone(turned(xyz, 0.6 * a, lean + 0.5 * off, 0, base), 0.18),
                          cone(turned(xyz, 0.6 * a, -lean + 0.5 * off, 0, base), 0.18))
    x = xyz[:, 0] * np.cos(0.4) + xyz[:, 2] * np.sin(0.4) + 0.3 * walk + 0.7 * off  # the card: hard upright bars
    return np.abs((x / 2.3) % 1.0 - 0.5) * 2.3 - 0.15


def render(f, rgb):
    st, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(loss=1.0, tear=0.0, lurch=0.0, thump=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    floating = min(1.0, s.calm / 6)
    st["clock"] += beats * (4 if floating < 0.5 else 1.5)
    st["roll"] += way * beats * (0.16 + 0.14 * s.storm) * (1 - 0.7 * floating)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["lurch"] += 0.42  # it only takes a step when there's a kick
    step = st["lurch"] * (1 - np.exp(-beats / 0.12))
    st["lurch"] -= step
    st["walk"] += way * (step + beats * (0.05 + 0.09 * floating))
    if ear.snap or s.drop:
        st["tear"], st["torn"] = 1.0, (st["torn"] + 1) % FRAMES
    st["tear"] *= np.exp(-beats / 0.35)
    if st["tear"] < 0.02:
        st["tear"] = 0.0
    st["zap"] += f.pad["channel"].pressed

    # --- reception: notes pull it in, then it slips away
    if h.note or f.pad["tune in"].held:
        st["loss"] = 0.0
    slip = 1.0 if not h.on else 0.45
    worst = 1.0
    if s.togo < 32 and floating > 0.5:
        worst = 0.25 + 0.75 * s.togo / 32  # before a drop it very nearly comes in
    st["loss"] += (worst - st["loss"]) * (1 - np.exp(-beats * slip / 0.55))
    if f.pad["lose it"].held:
        st["loss"] = 1.5
    loss, tuned = st["loss"], float(np.clip(1 - 2.2 * st["loss"], 0, 1))

    act = s.opened // 32
    channel = int((s.scene + s.drops + 2 + st["zap"]) % 4) if s.storm > 0.3 else int((st["zap"] + (act // 2 if not s.drops else s.drops)) % 3)
    negative = s.drops >= 2 and s.drops % 2 == 0 and s.storm > 0.4
    seen = cube.xyz
    if st["tear"]:  # torn sideways, line by line
        shove = st["tears"][st["torn"]][st["row"]] * st["tear"] * 0.5 * (0.3 + 0.7 * s.storm)
        seen = seen + np.stack((shove, 0 * shove, shove), 1)

    # --- three ghosts
    apart = 0.52 * loss * k["ghosting"] * (1 + 0.5 * floating)
    ghosts = []
    for off in (-apart, 0.0, apart):
        d = something(seen, channel, st["walk"], off)
        if s.drops >= 3 and channel != 3 and not ghosts:  # something else is in there, on red only
            d = np.minimum(d, something(-seen, channel, st["walk"], -off))
        ghosts.append(inside(d - 0.05 * s.storm * (channel in (0, 2)), 0.018))
    middle = ghosts[1]

    # --- snow, in a band that rolls. The something is a hole in it.
    noise = st["static"][int(st["clock"]) % FRAMES][st["cell"]]
    band = np.abs((g.up - st["roll"]) % 1.0 - 0.5)
    wide = 0.13 + 0.03 * min(act, 2) * (1 - s.storm)
    snow = (band < wide) * (noise > 0.52) * (0.35 + 0.65 * noise)
    specks = (noise > 0.955) * 0.9
    snow = snow * (1 - floating) + specks * max(floating, 0.25 * (1 - s.storm))
    level = (0.55 + 0.35 * st["thump"]) * (1 - 0.75 * tuned) * k["snow"] * alive
    rgb += c["snow"] * (snow * (1 - middle) * level)[:, None]
    # The torn edge of the picture: a hard line leading the band
    rgb += c["snow"] * ((np.abs(band - wide) < 0.012) * (1 - floating) * (0.25 + 0.6 * st["thump"]) * alive)[:, None]

    # --- what the set is showing
    show = 0.0 if act == 0 and not s.drops and s.storm < 0.3 else 0.5 + 0.15 * floating + 0.6 * s.storm
    pulse = 1.0 if floating > 0.5 else 0.6 + 0.4 * st["thump"]
    if negative:  # burnt in: an upright slice of the tube glows and the something is cut out of it
        side = np.cos(st["walk"] * 0.25) * g.x + np.sin(st["walk"] * 0.25) * g.z
        for j, name in enumerate(("red", "green", "blue")):
            plate = inside(np.abs(side - 0.45 * (j - 1) * loss) - 0.30, 0.02)
            rgb += c[name] * (plate * (1 - ghosts[j]) * show * pulse * alive * 0.75)[:, None]
    else:
        for j, name in enumerate(("red", "green", "blue")):
            rgb += c[name] * (ghosts[j] * show * pulse * alive)[:, None]

    # --- the tube switching on
    opening = 1.0
    if s.since < 3:
        span = np.abs(g.x if s.drops % 2 == 0 else g.y)
        front = 1.1 * min(1.0, s.since / 1.5) ** 1.2
        opening = np.clip((front - span) * 25 + 0.5, 0, 1)
        rgb *= opening[:, None]
        line = np.abs(span - front) < 0.13
        rgb += c["white"] * (line * 1.2 * np.clip(2.5 - s.since, 0, 1))[:, None]
    rgb *= s.light

    # --- tuned in: one clean shape on top of everything
    clear = tuned * alive * s.hero_light * (0.55 + 0.45 * max(h.level, s.storm))
    if clear > 0.01:
        rgb *= 1 - 0.6 * tuned * (1 - middle[:, None])
        rgb += c["white"] * (middle * opening * clear * 1.1)[:, None]
    f.light("tune in", c["white"], 0.2 + 0.8 * tuned)
