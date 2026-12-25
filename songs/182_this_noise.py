"""An untuned television with something alive in the snow.

Four ideas. SNOW: a dirty blue band of blocky static rolling through the frame like a lost vertical hold.
SOMETHING: a solid moving in there, received as three ghosts, one red, one green, one blue, that don't
line up. TUNING: every note of the riff snaps the ghosts together into one clean white shape and the snow
drops out; then the signal slips and the colours come apart again. CHANNELS: every eight bars it's another
broadcast: a prowling ball, a tilted ring, rabbit ears feeling for a signal, a torn colour-bar card.

The intro is one thin band of snow with a hole in it where the something is, then only its outline. Before a
drop the snow clears, three outlines creep towards each other, and the tube is switched off: the picture is
squeezed to a line, the line to one dot, then nothing. The first drop is the tube coming back on, a white slab
round the middle that splits up and down. The next slams one side white, then wipes across and leaves the
picture burnt in, in negative: the something is a hard black hole in the phosphor. The third is four corners at
once, white, red, green and blue, growing until they mix. After that there are two of them in there, and
later still the snow comes in from both ways at once.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, box, cone, inside, skin, slab, turned

API = 1
SONG = {"title": "This Noise", "artist": "Deadmau5", "bpm": 128, "seconds": 423}
SWATCHES = {"snow": "#7892d8", "red": "#ff1230", "green": "#08f060", "blue": "#1838ff", "white": "#fff4e4"}
KNOBS = {"snow": Knob(1.0, 0, 1.6), "ghosting": Knob(1.0, 0, 2)}
PADS = {"tune in": Pad("hold", "white"), "lose it": Pad("hold", "blue"), "channel": Pad("fire", "green")}
FRAMES = 64
BALL, RING, EARS, CARD, DOTS, CRATE = range(6)
# What's on in each chorus, eight bars at a time. The last one runs on, so it has the most to show.
CHANNELS = ((CARD, BALL, DOTS, RING, EARS, CRATE), (RING, CRATE, BALL, CARD),
            (RING, DOTS, BALL, CARD, CRATE, EARS, RING, DOTS, BALL))
CORNERS = (("white", (1, 1, 1)), ("red", (-1, -1, 1)), ("green", (1, -1, -1)), ("blue", (-1, 1, -1)))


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
        "zap": 0, "thump": 0.0, "hush": 0.0, "height": 0.0, "was": -1, "change": 9.0, "dots": Walkers(cube, 3),
        "corners": [(name, np.linalg.norm(cube.xyz - 1.3 * np.array(at), axis=1)) for name, at in CORNERS],
    }


def something(xyz, channel, walk, off, height=0.0):
    """Metres to the thing that's on this channel. ``off`` is how far out of register it's received."""
    a = walk + off
    if channel == BALL:  # it prowls round the outside, and jumps to the height of each note
        where = (1.25 * np.cos(a), 0.45 * np.sin(1.7 * walk) + height + 0.4 * off, 1.25 * np.sin(a))
        return ball(xyz - np.array(where, np.float32), 0.76)
    if channel == RING:  # a sheet that lurches round, so its cut is a broken ring
        return slab(turned(xyz, a, 0.75 + 0.25 * np.sin(0.6 * walk), 0.5 * off, (0, 0.55 * off, 0)), 0.12)
    if channel == EARS:  # rabbit ears: two rods out of the floor
        lean = 0.62 + 0.25 * np.sin(1.3 * walk)
        base = (0, -1.3, 0)
        return np.minimum(cone(turned(xyz, 0.6 * a, lean + 0.5 * off, 0, base), 0.27),
                          cone(turned(xyz, 0.6 * a, -lean + 0.5 * off, 0, base), 0.27))
    if channel == CRATE:  # the empty set tumbling: a hollow box, lit where the frame goes through its wall
        return np.abs(box(turned(xyz, 0.7 * a, 0.5 * walk + 0.4 * off, 0.4), 0.95, 0.7, 0.95)) - 0.11
    x = xyz[:, 0] * np.cos(0.4) + xyz[:, 2] * np.sin(0.4) + 0.3 * walk + 0.7 * off  # the card: hard upright bars
    return np.abs((x / 2.3) % 1.0 - 0.5) * 2.3 - 0.15


def render(f, rgb):
    st, k, c, cube = f.state, f.knob, f.colour, f.cube
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(loss=1.0, tear=0.0, lurch=0.0, thump=0.0, hush=0.0, change=9.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    # Quiet before a drop. The deck may know; if not, the riff that never lets go gives it away.
    kind = f.track.phrase.kind if f.track and f.track.phrase else None
    build = s.togo < 32 or (kind != "chorus" and s.drops > 0 if kind else h.held > 0.62 and s.since > 32)
    st["hush"] += ((build and s.since > 3) - st["hush"]) * (1 - np.exp(-beats / 1.2))
    if s.drop:
        st["hush"] = 0.0
    floating = max(min(1.0, s.calm / 6), st["hush"])
    chorus = s.storm > (0.3 if s.drops else 0.5) and floating < 0.5 and (s.drops > 0 or kind in (None, "chorus"))
    st["clock"] += beats * (4 if floating < 0.5 else 1.5)
    st["roll"] += way * beats * (0.16 + 0.14 * s.storm) * (1 - 0.7 * floating)
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    if ear.beat:
        st["lurch"] += 0.42 * (1 - 0.8 * floating)  # it only takes a step when there's a kick
    if h.note:  # and every note throws it somewhere else
        st["lurch"] += 0.22
    st["height"] += (1.6 * (h.pitch - 0.45) * h.shine - st["height"]) * (1 - np.exp(-beats / 0.08))
    step = st["lurch"] * (1 - np.exp(-beats / 0.12))
    st["lurch"] -= step
    st["walk"] += way * (step + beats * (0.05 + 0.09 * floating))
    if ear.snap and floating < 0.5 or s.drop:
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
    if chorus:
        bill = CHANNELS[(max(1, s.drops) - 1) % 3]
        channel = bill[int(s.scene + st["zap"]) % len(bill)]
    else:
        channel = (BALL, CRATE, RING)[int(st["zap"] + (s.drops or (act // 2 if act < 4 else 0))) % 3]
    negative = s.drops % 3 == 2 and chorus
    late = s.drops >= 3 and s.scene >= 4 and chorus
    st["change"] = 0.0 if channel != st["was"] and s.since > 4 else st["change"] + beats
    st["was"] = channel
    st["dots"].move(way * (step * 0.6 + beats * 0.12))
    seen = cube.xyz
    if st["tear"]:  # torn sideways, line by line
        shove = st["tears"][st["torn"]][st["row"]] * st["tear"] * 0.5 * (0.3 + 0.7 * s.storm)
        seen = seen + np.stack((shove, 0 * shove, shove), 1)

    # --- three ghosts. In a chorus they're solid; before that you only get the outline.
    apart = 0.52 * loss * k["ghosting"] * (1 + 0.6 * floating)
    ghosts = []
    if channel == DOTS:  # three packets walking the frame, each with a twin on the far side
        for at in st["dots"].at.astype(np.float32):
            near = np.minimum(np.square(seen - at).sum(1), np.square(seen + at).sum(1))
            ghosts.append(inside(np.sqrt(near) - 0.42 - 0.22 * tuned, 0.018))
        middle = np.maximum(np.maximum(ghosts[0], ghosts[1]), ghosts[2])
    else:
        for off in (-apart, 0.0, apart):
            d = something(seen, channel, st["walk"], off, st["height"])
            if s.drops >= 3 and channel != CARD and chorus and (late or not ghosts):  # something else is in there,
                d = np.minimum(d, something(-seen, channel, st["walk"], -off, st["height"]))  # at first only on red
            ghosts.append(inside(d - 0.2 * (channel == BALL), 0.018) if chorus
                          else skin(d, 0.13) if channel != CRATE else inside(d, 0.018))
        middle = ghosts[1]

    # --- snow, in a band that rolls. The something is a hole in it.
    noise = st["static"][int(st["clock"]) % FRAMES][st["cell"]]
    style = int(s.scene + 1) % 3 if chorus else 0  # gone, slipping round the sides, or rolling
    band = np.abs(((g.around if style == 2 else g.up) - st["roll"]) % 1.0 - 0.5)
    wide = 0.07 + 0.02 * min(act, 3) if not chorus else 0.09
    if style == 1:
        band = band + 9
    if late:  # from both ways at once
        band = np.minimum(np.abs((g.up - st["roll"]) % 1.0 - 0.5), np.abs((g.around + st["roll"]) % 1.0 - 0.5))
        wide = 0.06
    snow = (band < wide) * (noise > 0.55) * (0.35 + 0.65 * noise)
    snow = snow * (1 - floating) + (noise > 0.965) * 0.8 * floating
    level = (0.5 + 0.5 * st["thump"]) * (1 - 0.75 * tuned) * k["snow"] * alive
    rgb += c["snow"] * (snow * (1 - middle) * level)[:, None]
    # The torn edge of the picture: a hard line leading the band
    rgb += c["snow"] * ((np.abs(band - wide) < 0.012) * (1 - floating) * (0.25 + 0.6 * st["thump"]) * alive)[:, None]

    # --- what the set is showing
    show = 0.0 if act < 2 and not s.drops and s.storm < 0.3 else 0.5 + 0.6 * s.storm * chorus
    pulse = 1.0 if floating > 0.5 else 0.6 + 0.4 * st["thump"]
    if negative:  # burnt in: an upright slice of the tube glows and the something is cut out of it
        side = np.cos(st["walk"] * 0.25) * g.x + np.sin(st["walk"] * 0.25) * g.z
        for j, name in enumerate(("red", "green", "blue")):
            plate = inside(np.abs(side - 0.45 * (j - 1) * loss) - 0.30, 0.02)
            rgb += c[name] * (plate * (1 - ghosts[j]) * show * pulse * alive * 0.75)[:, None]
    else:
        for j, name in enumerate(("red", "green", "blue")):
            rgb += c[name] * (ghosts[j] * show * pulse * alive)[:, None]

    # --- changing channel: half a beat of black with one line across it
    opening = 1.0
    if st["change"] < 0.5 and chorus:
        opening = 0.0
        rgb *= 0.0
        rgb += c["white"] * ((np.abs(g.y - 0.8 + 3.2 * st["change"]) < 0.05) * alive)[:, None]
    # --- the tube switching off: the picture is squeezed to a line
    off = s.togo < 6 and s.since > 20
    if off:
        tall = max(0.0, (s.togo - 2) / 4)
        opening = 1.0 * (np.abs(g.y) < tall)
        rgb *= opening[:, None]
        rgb += c["white"] * ((np.abs(np.abs(g.y) - tall) < 0.025) * (s.togo > 2) * 0.7)[:, None]
    # --- and on again
    first = (s.drops - 1) % 3
    if s.since < 3:
        if first < 2:
            span = np.abs(g.y) if first == 0 else (1 - g.x) / 2
            front = (0.52 if first == 0 else 0.10) + 0.75 * max(0.0, s.since - 1)
            opening = 1.0 * (span < front) * (s.since > 1)
            slam = span < front if s.since < 1 else np.abs(span - front) < 0.10
            rgb *= opening[:, None]
            rgb += c["white"] * (slam * 1.15)[:, None]
        elif s.since < 2:
            opening = 0.0
            rgb *= 0.0
            size = 0.95 + 0.6 * min(1.0, s.since) ** 0.5 - 1.4 * max(0.0, s.since - 1)
            for name, gap in st["corners"]:
                rgb += c[name] * ((gap < size) * 1.15)[:, None]
    rgb *= s.light if s.since > 3 else 1.0

    # --- tuned in: one clean shape on top of everything
    clear = tuned * alive * s.hero_light * (0.5 + 0.5 * max(h.level, s.storm)) * (1 - 0.35 * floating)
    if clear > 0.01:
        rgb *= 1 - 0.6 * tuned * (1 - middle[:, None])
        rgb += c["white"] * (middle * opening * clear * 1.1)[:, None]
    if off and 0.4 < s.togo < 2:  # the last of the picture, one dot on one post
        dot = np.hypot(np.hypot(cube.xyz[:, 0] - 1.3, cube.xyz[:, 2] - 1.3), cube.xyz[:, 1]) < 0.12 + 0.2 * s.togo
        rgb += c["white"] * (dot * 0.9)[:, None]
    f.light("tune in", c["white"], 0.2 + 0.8 * tuned)
