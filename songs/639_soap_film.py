"""A soap film stretched on a wire frame, facing the crowd. Lifted out of the bath it draws itself down the front of
the cube, and all you see of it are bands of bronze and pale green, sinking and crowding together at the bottom while
the top drains to black. The singer's breath is the hero: it bellies the film out, a silver gleam that opens from the
middle of all four front edges towards the corners. Every kick knocks the bands down a notch, the bass pools bronze
along the bottom and the snare spits droplets. Before a drop the film drains until it's nearly gone. The drop pops it:
a silver ring races out of the hole through the whole frame, shedding wet sparks, and the front is dipped and popped
again every four beats while the other sides go one by one. Then come tilting rings of water, bubbles, films pumped by
the kick and a double bubble with one shared wall, rolling. The second drop starts with bubbles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "The Sky", "artist": "Mat Zo/Linnea Schossow", "bpm": 125.0, "seconds": 475}
SWATCHES = {"bronze": "#d9660c", "green": "#7dffb4", "violet": "#c23cff", "silver": "#eefaff"}
KNOBS = {"drain": Knob(1.0, 0.2, 2.5)}
PADS = {"pop": Pad("fire", "silver")}
TURNS = ((0, 0, 1), (1, 0, 0), (0, 0, -1), (-1, 0, 0))  # the four sides, going round


def setup(cube):
    g = Place(cube)
    x, z, up = g.x.astype(np.float32), g.z.astype(np.float32), g.up.astype(np.float32)
    xyz = cube.xyz.astype(np.float32)
    films = []
    for side, (deep, along) in enumerate(((z, x), (x, z), (-z, x), (-x, z))):
        # The front and back own their posts, so two films never fill in each other's gaps
        idx = np.flatnonzero((deep > 0.80) & ((side % 2 == 0) | (np.abs(z) <= 0.80)))
        flat = np.hypot(along[idx], 2 * up[idx] - 1)  # from the middle of the side: 1 half way along an edge, 1.4 in a corner
        films.append((idx, up[idx], (1 - np.square(along[idx])).clip(0, 1), flat))
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": g, "xyz": xyz, "up": up, "films": films,
            "square": np.square(xyz).sum(axis=1), "grain": g.grain, "lane": g.lane.astype(np.float32),
            "clock": 0.0, "sink": 0.0, "notch": 0.0, "breath": 0.0, "formed": 0.0, "black": 0.0,
            "pops": [], "next": 0, "ripples": [], "turn": 0.0}


def away(st, place):
    """Metres from every light to a place."""
    place = np.asarray(place, np.float32)
    return np.sqrt(np.maximum(st["square"] - 2 * (st["xyz"] @ place) + float(place @ place), 0))


def bands(phase, c, thin=1.0):
    """Two hard bands in every fringe, bronze and pale green, with nothing between them."""
    v = phase % 1.0
    warm = np.clip((0.155 * thin - np.abs(v - 0.2)) * 40, 0, 1)
    cool = np.clip((0.115 * thin - np.abs(v - 0.62)) * 40, 0, 1)
    return c["bronze"] * warm[:, None] + c["green"] * cool[:, None]


def film(rgb, st, c, side, power, breath, formed=1.0, hole=-1.0, turn=0.0, thin=1.0):
    idx, up, middle, flat = st["films"][side]
    thick = np.clip(1 - up, 0, 1) ** 1.35 + 0.75 * breath * middle  # it hangs heavy at the bottom, and swells in the middle
    light = np.clip((thick - 0.17 * st["black"] * (1 - breath)) * 14, 0, 1)  # so thin at the top that it goes black
    light *= np.clip((up - (1 - 1.1 * formed)) * 25, 0, 1)
    if hole > 0:
        light = light * (flat * 1.3 > hole)
    rgb[idx] += bands(2.2 * thick + 0.7 * middle - st["sink"] + turn, c, thin) * (light * power)[:, None]
    if formed < 0.98:  # the edge still coming out of the bath
        line = np.clip(1 - np.abs(up - (1 - 1.1 * formed)) * 14, 0, 1)
        rgb[idx] += c["silver"] * (line * 0.9 * power)[:, None]


def bubble(rgb, st, c, d, r, shift, power):
    """A sphere's skin where the frame cuts it, with its own fringes."""
    off = np.abs(d - r)
    idx = np.flatnonzero(off < 0.24)
    off = off[idx]
    tone = np.where(((st["up"][idx] * 5 + shift) % 1.0 < 0.5)[:, None], c["bronze"], c["green"])
    rgb[idx] += tone * (np.clip((0.24 - off) * 20, 0, 1) * 0.95 * power)[:, None]
    rgb[idx] += c["silver"] * (np.clip((0.06 - off) * 40, 0, 1) * 0.6 * power)[:, None]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g, up = st["hero"], st["at"], st["up"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["pops"].clear(), st["ripples"].clear()
        st.update(formed=0.0, black=0.0, next=0, breath=0.0)
    alive = min(1.0, 3 * f.energy)
    way = -1 if f.reverse else 1
    storm = s.storm > 0.5
    scene = (s.scene + (s.drops > 1)) % 4 if storm else -1
    st["clock"] += beats
    st["turn"] += way * beats / 32
    st["breath"] += (h.level * h.shine - st["breath"]) * (1 - np.exp(-beats / (0.7 if h.on else 2.2)))
    breath = st["breath"]

    # The bands sink by themselves, and each kick knocks them down a notch
    if ear.beat and s.drive > 0.4:
        st["notch"] += 0.25 if scene == 2 else 0.125
    step = st["notch"] * (1 - np.exp(-beats / 0.16))
    st["notch"] -= step
    st["sink"] += way * (step + beats * 0.045 * f.knob["drain"])
    st["black"] += ((0.0 if storm else 1.0) - st["black"]) * (1 - np.exp(-beats / 24))
    if not storm:
        st["formed"] = min(1.0, st["formed"] + beats / 14)

    # --- pops ----------------------------------------------------------------------------
    fresh = s.since < 16
    drain = 1.0 if s.storm > 0.9 and s.togo > 90 else float(np.clip(s.togo / 8, 0.25, 1))  # nearly gone before a drop
    if s.drop:
        st["pops"], st["next"], st["formed"], st["black"] = [[0.0, 0]], 1, 0.0, 0.0
    elif f.pad["pop"].pressed:
        st["pops"].append([0.0, int(f.cube.rng.integers(4))])
    elif fresh and st["next"] < 4 and s.since >= 4 * st["next"] and ear.beat:
        st["pops"].append([0.0, st["next"]])
        st["next"] += 1
    popped = {side: age for age, side in st["pops"]}

    glow = alive * (0.6 + 0.4 * ear.thump * s.drive) * (0.4 + 0.6 * drain)
    if fresh:  # all four sides hold a film, until each one goes
        age = s.since % 4  # the front bursts, is dipped again and bursts again
        if age < 1:
            film(rgb, st, c, 0, 0.9 * alive, breath, hole=0.3 + 1.5 * age)
        else:
            film(rgb, st, c, 0, alive, breath, min(1.0, (age - 1) / 1.5))
        for side in (1, 2, 3):
            if side >= st["next"]:
                film(rgb, st, c, side, 0.8 * alive, 0.0, turn=0.25 * side)
            elif popped.get(side, 9) < 1:
                film(rgb, st, c, side, 0.8 * alive, 0.0, hole=0.3 + 1.5 * popped[side], turn=0.25 * side)
    elif scene == -1:
        film(rgb, st, c, 0, glow, breath, st["formed"], thin=0.4 + 0.6 * drain)
        if s.opened >= 32 and s.drive > 0.5:  # once the beat is in, the sides are dipped too
            for side in (1, 3):
                film(rgb, st, c, side, 0.7 * glow, 0.0, min(1.0, (s.opened - 32) / 16), turn=0.5, thin=0.4 + 0.6 * drain)
    elif scene == 0:  # a ring of water, tilting, with its drips behind it
        a, tip = st["turn"] * TAU, 0.55 + 0.25 * np.sin(st["clock"] * TAU / 32)
        axis = np.array([np.sin(tip) * np.cos(a), np.cos(tip), np.sin(tip) * np.sin(a)], np.float32)
        d = st["xyz"] @ axis - 0.55 * np.sin(st["clock"] * TAU / 16)
        width = 0.17 + 0.16 * ear.thump
        ring = np.clip((width - np.abs(d)) * 25, 0, 1)
        rgb += c["silver"] * (ring * 0.9 * alive)[:, None]
        wet = np.clip((width + 0.22 - np.abs(d + 0.35)) * 25, 0, 1) * (st["grain"] > 0.4)
        rgb += (c["bronze"] * 0.7 + c["green"] * 0.3) * (wet * (1 - ring) * alive)[:, None]
    elif scene == 1:  # a bubble blown on the front, one every eight beats, and two loose ones drifting up behind
        blow = st["clock"] / 8 % 1.0
        r = 0.95 + 1.0 * blow + 0.08 * ear.thump
        bubble(rgb, st, c, away(st, (0.0, 0.0, 1.2)), r, st["sink"], alive)
        for i in range(2):
            a = st["turn"] * TAU * (1, -1.5)[i] + 2.1 * i
            lift = (st["clock"] / (24, 32)[i] + 0.37 * i) % 1.0
            place = (1.15 * np.cos(a), -2.1 + 4.2 * lift, 1.15 * np.sin(a))
            r = (0.8, 0.65)[i] * (1 + 0.15 * ear.thump + 0.12 * breath)
            bubble(rgb, st, c, away(st, place), r, st["sink"] + 0.3 * i, alive)
    elif scene == 2:  # the front is pumped, and the back answers it, then the sides, every eight beats
        film(rgb, st, c, 0, alive * (0.7 + 0.3 * ear.thump), breath)
        for side in ((2,), (1, 3))[ear.beats // 8 % 2]:
            film(rgb, st, c, side, 0.8 * alive, 0.0, turn=0.5)
    else:  # a double bubble: two skins and the flat wall they share
        a = st["turn"] * TAU * 2
        axis = np.array([np.cos(a), 0.6 * np.sin(a * 0.5), np.sin(a)], np.float32)
        axis /= np.linalg.norm(axis)
        r = 1.42 + 0.10 * ear.thump + 0.10 * breath
        wall = st["xyz"] @ axis
        one, two = away(st, axis * 0.8), away(st, -axis * 0.8)
        d = np.where(wall > 0, one, two)
        bubble(rgb, st, c, d, r, st["sink"], alive)
        rgb += c["violet"] * (np.clip((0.16 - np.abs(wall)) * 25, 0, 1) * (0.6 + 0.5 * ear.thump) * alive)[:, None]

    # Bass pools bronze along the bottom of the front, and the snare spits droplets off its frame
    if s.drive > 0.4:
        front = st["films"][0][0]
        pool = np.clip((0.04 + 0.22 * ear.rumble - up[front]) * 30, 0, 1)
        rgb[front] += c["bronze"] * (pool * 0.7 * s.drive * drain * alive)[:, None]
        spit = ((st["grain"][front] * 7 + ear.beats * 0.37) % 1.0 < 0.4)
        rgb[front] += c["green"] * (spit * ear.crack * 0.8 * s.drive * drain * alive)[:, None]

    # The ring that runs out from each hole, and the wet sparks it sheds
    for pop in st["pops"]:
        age = pop[0]
        pop[0] += beats
        n = TURNS[pop[1]]
        d = away(st, (1.2 * n[0], 0.0, 1.2 * n[2]))
        r = 0.9 + 1.0 * age
        behind = r - d
        rim = np.flatnonzero(np.abs(behind) < 0.17)
        edge = np.clip((0.17 - np.abs(behind[rim])) * 25, 0, 1)
        rgb[rim] += c["silver"] * (edge * 1.3 * max(0.0, 1.1 - age / 4))[:, None]
        wet = np.flatnonzero((behind > 0) & (behind < 2.2))
        grain = st["grain"][wet]
        fall = (grain * 5 + up[wet] * 3 + st["clock"] * (0.7 + st["lane"][wet])) % 1.0
        spray = (1 - behind[wet] / 2.2) * (fall < 0.42)
        tone = np.where((grain > 0.5)[:, None], c["bronze"], c["green"])
        rgb[wet] += tone * (spray * 1.1 * max(0.0, 1 - age / 5))[:, None]
    st["pops"] = [p for p in st["pops"] if p[0] < 4.5]
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- the singer ---------------------------------------------------------------------------
    # Her breath bows the film, and the gleam on it opens from the middle of each edge to the corners
    if h.note:
        st["ripples"] = st["ripples"][-2:] + [[0.0, h.pitch]]
    idx, y, middle, flat = st["films"][0]
    if breath > 0.03:
        r = 1.0 + 0.34 * breath
        gleam = np.clip((r - flat) * 30, 0, 1) * np.clip(1.3 - (r - flat) / 0.10, 0, 1)
        rgb[idx] += c["silver"] * (gleam * min(1.0, 3 * breath) * 1.2 * alive * s.hero_light)[:, None]
    for ripple in st["ripples"]:  # each syllable is a green ripple at its own height, running apart
        ripple[0] += beats
        far = np.abs(np.abs(y - (0.2 + 0.6 * ripple[1])) - 0.28 * ripple[0])
        fade = max(0.0, 1 - ripple[0] / 1.6)
        rgb[idx] += c["green"] * (np.clip((0.06 - far) * 50, 0, 1) * fade * 1.1 * alive * s.hero_light)[:, None]
    st["ripples"] = [q for q in st["ripples"] if q[0] < 1.6]
    f.light("pop", c["silver"], 0.3 + 0.7 * breath)
