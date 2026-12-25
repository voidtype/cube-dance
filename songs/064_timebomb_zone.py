"""The cube is a bomb and somebody is trying to disarm it.

The top square is a green timer: 32 hard cells, one going out with every beat, red for the last
eight. The four posts are coloured wires. Every two bars one is cut in order: it parts at the cut and
the ends spring back to the corners, spitting sparks. The voice is the wire cutter: each syllable is
a pair of white jaws snapping shut on a post, as high as the note, going from post to post.

In the quiet parts it's all dark but the timer, the live wires and an X-ray plane sliding through.
The drop is the wrong wire: a fireball bursts out of the post that was being cut and leaves the frame
charred. The kicks then throw shrapnel from the middle of every edge to its corners, and the timer
spins out of control. Eight bars on it's a short circuit, with whole wires jumping about the frame.
The second drop is a chain reaction: three blasts from three corners, a beat apart, then the short
circuit first. The third has all of that and burns blue-white.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Prodigy - No Tourists - 06 - Timebomb Zone", "artist": "", "bpm": 130, "seconds": 204}
SWATCHES = {"timer": "#18ff4a", "red": "#ff1408", "blue": "#0a50ff", "yellow": "#ffc400", "violet": "#d010ff",
            "fire": "#ff5a08", "jaw": "#fff6e8", "xray": "#3fd0c0"}
KNOBS = {"cutter": Knob(1.0, 0, 1.4), "shrapnel": Knob(1.0, 0, 1.4)}
PADS = {"wrong wire": Pad("fire", "red"), "x-ray": Pad("hold", "xray")}
WIRES = ("red", "blue", "yellow", "violet")
CELLS = 32


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    # Once round the square, 0 to 4, with a post at every whole number
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [z, -x, -z, x]) * 0.5 + 0.5
    walk = (side + np.clip(along, 0, 0.9999)) % 4
    # Which of the twelve edges, and how far out from its middle (0) towards its corners (1)
    out = 1 - np.clip(at.arm, 0, 1)
    post = np.rint(walk).astype(int) % 4
    gap = np.abs((walk - post + 2) % 4 - 2)
    pole = np.flatnonzero(at.post | (gap < 0.05))
    roof = np.flatnonzero((at.up > 0.90) & (~at.post))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "walk": walk,
            "cell": np.minimum((walk[roof] * CELLS / 4).astype(int), CELLS - 1),
            "groove": np.abs((walk[roof] * CELLS / 4) % 1 - 0.5) < 0.36,
            "roof": roof, "rail": np.flatnonzero(~at.post), "round": walk[~at.post].astype(np.float32),
            "bottom": (at.up < 0.10) & (~at.post),
            "wire": post[pole], "pole": pole, "height": at.up[pole], "spit": at.grain[pole] > 0.5, "out": out, "far": out * (0.8 + 0.4 * at.lane),
            "tint": np.array([0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1])[at.edge],
            # state
            "cut": np.full(4, 99.0), "high": np.full(4, 0.5), "next": 0, "count": 0, "jaws": [], "place": 0,
            "blasts": [], "shards": [], "live": np.zeros(12), "scan": 0.0, "spin": 0.0, "last": 0, "boom": 99.0}


def add(rgb, colour, amount):
    """Add one colour, only where there's light to add."""
    on = np.flatnonzero(amount > 0.004)
    rgb[on] += amount[on, None].astype(np.float32) * colour


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, storm = s.ear, float(np.clip((s.storm - 0.6) / 0.3, 0, 1))  # only a chorus is the explosion
    beats = 0.0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["blasts"].clear(), st["shards"].clear(), st["jaws"].clear()
        st["cut"][:], st["count"], st["next"], st["boom"] = 99.0, 0, 0, 99.0
        st["live"][:] = 0
    paint = np.stack([c[w] for w in WIRES])
    third = s.drops >= 3
    pole, up, wire = st["pole"], st["height"], st["wire"]
    pulse = float(np.exp(-3.0 * f.audio.beat)) if alive > 0.1 else 0.0

    # --- the wrong wire -----------------------------------------------------------
    if s.drop or f.pad["wrong wire"].pressed:
        home = [0, 1, 5, 4][st["next"]]  # the post being worked on
        chain = [home] if s.drops < 2 else [home, home ^ 7, home ^ 5]
        st["blasts"] = [[-1.0 * i, corner] for i, corner in enumerate(chain)]
        st["boom"] = 0.0
        st["shards"].clear()
    st["boom"] += beats

    # --- the wires, cut one by one ------------------------------------------------
    st["cut"] += beats
    if ear.beat and alive > 0.1:
        st["count"] += 1
        if st["count"] % 8 == 0:
            n = st["next"]
            st["cut"][n], st["high"][n] = 0.0, 0.25 + 0.5 * h.pitch
            st["next"] = (n + 1) % 4
    gone, high = st["cut"][wire], st["high"][wire]
    # The ends spring back fast, hang there, and a new wire is fed in from the ground two dozen beats on
    room = 0.46 * (1 - np.exp(-gone * 1.6)) * (gone < 24)
    whole = np.abs(up - high) > room
    whole &= (gone < 24) | (up < (gone - 24) / 3)
    next_up = wire == st["next"]  # the one under the cutters is solid and throbs. The rest carry short pulses.
    current = np.maximum(next_up, (up * 1.5 - 0.5 * f.t + wire * 0.25) % 1 < 0.18)
    glow = whole * current * (0.32 + 0.34 * next_up * (0.4 + 0.6 * pulse) + 0.25 * ear.rumble * s.drive)
    ends = np.exp(-np.square((np.abs(up - high) - room) / 0.05)) * np.exp(-gone / 2.5) * (gone < 24)
    calm = 1 - storm
    glow = glow * (0.35 + 0.65 * s.drive)
    if not s.drops and s.opened < 32:  # it opens on the clock and the one wire in question
        glow = glow * (0.08 + 0.92 * next_up)
    rgb[pole] += paint[wire] * (glow * alive * (0.15 + 0.85 * calm))[:, None]
    rgb[pole] += c["yellow"] * (ends * (0.6 + 0.9 * st["spit"]) * alive * calm)[:, None]

    # --- quiet: an X-ray slides through --------------------------------------------
    quiet = max((1 - s.drive) * alive * calm, f.pad["x-ray"].held)
    st["scan"] = (st["scan"] + beats / 16) % 2
    if quiet > 0.02:
        here = 1.25 * (1 - 2 * abs(1 - st["scan"]))
        off = np.abs(g.x * 0.85 + g.z * 0.35 - here)
        add(rgb, c["xray"], quiet * 0.8 * (off < 0.08))

    # --- the beat before the drop: a boot on the floor square and each snare in one corner's lacing ---------
    add(rgb, c["fire"], st["bottom"] * (np.abs(st["walk"] % 1 - 0.5) < 0.5 * ear.thump) * s.drive * calm * alive * 0.7 * (s.opened >= 32 or s.drops > 0))
    add(rgb, c["blue"], g.corner * (g.near == [1, 0, 4, 5][st["count"] % 4]) * (ear.crack * (0.8 * calm + 0.6 * storm) * s.drive * alive))

    # --- after the bang ------------------------------------------------------------
    part = (s.scene + (s.drops >= 2)) % 2
    if storm > 0.03:
        ember = 0.04 + 0.22 * np.abs((g.grain + 0.4 * f.t) % 1 * 2 - 1) + 0.12 * ear.rumble
        coals = (st["out"] > 0.72) & (g.lane < 0.4)  # only the charred corners still glow
        add(rgb, c["blue"] if third else c["red"], ember * coals * storm)
        if part == 0 or third:
            if ear.kick or ear.beat and ear.thump < 0.3:
                st["shards"] = st["shards"][-3:] + [[0.0, st["count"] % 2]]
        if part == 1:
            if ear.beat:  # four of the twelve go live, two of them somewhere new each beat
                st["live"] *= 0.25
                st["live"][f.cube.rng.permutation(12)[:4]] = 1.0
            st["live"] *= np.exp(-beats * 0.45)
            arc = st["live"][g.edge]
            broken = np.sin(6.283 * (st["out"] * 2.5 - 1.5 * f.t + g.edge * 0.3)) > -0.75
            power = arc * broken * storm * (0.85 + 0.4 * ear.thump)
            on = np.flatnonzero(power > 0.01)
            rgb[on] += paint[st["tint"][on]] * power[on, None]
    for shard in st["shards"]:
        shard[0] += beats
        reach = 1.15 * (1 - np.exp(-2.6 * shard[0]))  # flung out hard, slowing down
        lag = reach - st["far"]
        on = np.flatnonzero((lag > 0) & (lag < 0.30))
        lag = lag[on]
        lump = np.clip(lag * 14, 0, 1) * np.clip((0.30 - lag) * 14, 0, 1)
        fade = np.exp(-shard[0] / 0.9) * storm * k["shrapnel"] * (0.5 if part else 1)
        tone = paint[(st["tint"][on] + 2 * shard[1]) % 4]
        rgb[on] += (c["fire"] * 0.55 + tone * 0.75) * (1.5 * lump * fade)[:, None]
    st["shards"] = [q for q in st["shards"] if q[0] < 3]

    # --- the timer --------------------------------------------------------------------
    st["spin"] = (st["spin"] + beats * (6 + 5 * ear.rumble)) % CELLS
    left = min(CELLS, int(np.ceil(s.togo))) if s.togo <= CELLS else CELLS - st["count"] % CELLS
    lit, roof = st["groove"], st["roof"]
    if storm < 0.5:
        if alive < 0.1:
            left = 4  # standing by
        tone = c["red"] if left <= 8 else c["timer"]
        cells = (st["cell"] < left) * (0.55 + 0.25 * pulse) + (st["cell"] == left - 1) * 0.6 * pulse
        clock = tone * (lit * cells * max(0.25, alive))[:, None]
    else:  # out of control: it races both ways at once
        race = ((st["cell"] - st["spin"]) % 16 < 5) | ((st["cell"] + 0.5 * st["spin"]) % 32 < 3)
        clock = c["timer"] * (lit * race * 0.8 * storm)[:, None]
    rgb[roof] = rgb[roof] * 0.2 + clock

    rgb *= (1 - 0.55 * h.shine) * s.light
    if s.light < 0.98:  # the last thing you see before the drop is the clock
        rgb[roof] += clock * (1 - s.light) * s.hero_light

    # --- the fireball, over everything ----------------------------------------------
    if st["blasts"]:
        shown = np.zeros(g.n, bool)
        flame = np.zeros((g.n, 3), np.float32)
        for blast in st["blasts"]:
            blast[0] += beats
            age = blast[0]
            if age < 0:
                continue
            behind = 0.30 + 1.9 * (1 - np.exp(-1.5 * age)) - g.gaps[:, blast[1]] + 0.08 * (g.lane - 0.5)
            inside = behind > 0
            shown |= inside
            add(flame, c["jaw"], inside * np.exp(-behind / 0.16) * (1.5 * np.exp(-age / 2.0)))
            add(flame, c["blue"] if third else c["fire"],
                inside * np.exp(-behind / 0.40) * (1.4 * np.exp(-age / 0.8)) * (0.6 + 0.4 * g.grain))
        rgb *= np.where(shown, min(1.0, 0.1 + 0.4 * st["boom"]), 0.04 if st["boom"] < 2 else 1.0)[:, None]
        rgb += flame
        st["blasts"] = [b for b in st["blasts"] if b[0] < 5]

    # --- the cutters ---------------------------------------------------------------------
    if h.note:
        st["place"] = (st["place"] + 1) % 4
        st["jaws"] = st["jaws"][-3:] + [[0.0, st["place"], 0.18 + 0.64 * h.pitch]]
    for i, jaw in enumerate(st["jaws"]):
        held = h.on and i == len(st["jaws"]) - 1
        jaw[0] += min(beats, max(0.0, 0.45 - jaw[0])) if held else beats
        age = jaw[0]
        open_by = 0.34 * max(0.0, 1 - age / 0.22) ** 1.5  # they snap shut in a quarter of a beat
        blade = np.abs(np.abs(up - jaw[2]) - open_by - 0.06) < 0.07
        posts = (wire == jaw[1]) | (storm > 0.4) & (wire == (jaw[1] + 2) % 4)
        bright = np.exp(-max(0.0, age - 0.45) / 0.14) * k["cutter"] * alive * s.hero_light
        rgb[pole] += c["jaw"] * (posts * blade * 1.5 * bright)[:, None]
        # Shut, the snip runs out along the floor and roof from that post
        if age > 0.15:
            away = np.abs((st["round"] - jaw[1] + 2) % 4 - 2)
            on = np.flatnonzero(np.abs(away - (age - 0.15) * 1.3) < 0.08)
            rgb[st["rail"][on]] += c["jaw"] * (0.9 * np.exp(-age / 0.5) * k["cutter"] * alive * s.hero_light)
    st["jaws"] = [j for j in st["jaws"] if j[0] < 1.8]
    f.light("wrong wire", c["red"], 0.3 + 0.7 * pulse)
