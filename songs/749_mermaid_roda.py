"""A capoeira ring on wet sand in Bahia, and the sea it backs on to. Gold dots clap round the floor while two
sea-green players wheel round the frame, each a long tapering crescent. When one sweeps low along the floor the
other is high along the top, they swap on the posts and just miss. The sung line is the mermaid's tail: a silver
fluke that flicks open at a corner on each note, two arms spreading from a point. In the breakdown everybody has gone and a
moonlit waterline breathes up and down the posts. At the drop the ring of dots breaks into surf and she is
thrown up out of it, a scaled body leaping up a post, over the top and down again, splashing where she dives.
The second time there are two of them, crossing, and the sea has turned to a coral dusk.
It all faces the crowd: the clapping climbs the front posts, the players swap levels on the front, the surf
piles up there on every beat and she always leaps across the front.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Mermaid of Bahia", "artist": "Basement Jaxx", "bpm": 126.0, "seconds": 213}
SWATCHES = {"sea": "#00d99a", "deep": "#0048c8", "silver": "#dcf6ff", "sand": "#ffac38", "coral": "#ff4a5c"}
KNOBS = {"tide": Knob(1.0, 0.4, 1.6), "wheel": Knob(1.0, 0.3, 2.0)}
PADS = {"leap": Pad("fire", "silver"), "clap": Pad("fire", "sand")}
RING = 12


def setup(cube):
    g = Place(cube)
    for name, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            setattr(g, name, v.astype(np.float32))
    # How far along the square each light is, so dots are evenly spaced on straight sides
    big = np.maximum(np.abs(g.x), np.abs(g.z)) + 1e-6
    a, b = g.x / big, g.z / big
    lap = np.where(np.abs(b) >= np.abs(a), np.where(b > 0, 1 - a, 5 + a), np.where(a > 0, 7 + b, 3 - b)) / 8 % 1.0
    # Twice round for one lap, so one pair of players is always on the front
    fold = (2 * lap) % 1.0
    near = np.clip(g.z * 4 - 2.6, 0, 1)
    pole = (g.z > 0.7) & (np.abs(g.x) > 0.7) & (np.abs(g.y) < 0.86)
    spot = np.where(pole, (g.y + 1) * 3.5 + (g.x > 0), lap * RING)
    return {"fold": fold.astype(np.float32), "near": near.astype(np.float32), "pole": pole, "spot": spot.astype(np.float32),
            "hero": Hero("voice", 380, 1400), "score": Score(), "at": g, "lap": lap.astype(np.float32),
            "turn": 0.0, "wave": 0.0, "clap": np.zeros(2), "flicks": [], "place": 0, "side": 0, "leaps": [], "splash": [],
            "sway": 0.0, "last": -99.0, "clock": 0.0}


def crescent(g, lap, head, flip, tilt, thick):
    """A leg swung round the frame: low for half a lap, high for the other. Sharp in front, tapering behind."""
    behind = (head - lap) % 1.0
    high = 0.95 * np.tanh(4.5 * np.sin(TAU * (lap + tilt))) * flip
    taper = np.clip(1 - behind / 0.40, 0, 1)
    return np.clip(1.3 - np.abs(g.y - high) / (0.05 + thick * taper), 0, 1) * taper ** 0.7 * (behind < 0.40), behind


def leap(cube, start, side):
    """Up a post, over the top and down the next one."""
    a = start
    legs = []
    for turn in (2, side, 2):
        legs.append(cube.route(a, a ^ turn))
        a ^= turn
    return legs, a


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h, g, lap = st["hero"], st["at"], st["lap"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flicks"], st["leaps"], st["splash"], st["last"] = [], [], [], -99.0
    alive = 0.25 + 0.75 * min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["clock"] += beats
    st["turn"] += way * beats * k["wheel"] / 8 * (0.25 + 0.75 * s.drive + 0.35 * s.storm)
    st["sway"] += way * beats / 32
    st["wave"] += way * beats * (0.10 + 0.25 * s.storm)
    st["clap"] *= np.exp(-beats / 0.28)
    if ear.beat:
        st["clap"][ear.beats % 2] = 1.0
    if ear.snap or f.pad["clap"].pressed:
        st["clap"][:] = 1.0
    raging = s.storm > 0.5 and s.since < 900
    dusk = min(1.0, max(0, s.drops - 1)) * s.storm
    scene = s.scene % 4 if raging else 0
    sea = c["sea"] * (1 - 0.35 * dusk)
    quiet = float(np.clip(1.6 - 2.4 * s.drive, 0, 1)) * (s.calm > 3)

    # --- the roda: a ring of people clapping, every other one in turn
    ring = (1 - s.storm) * (1 - quiet)
    if ring > 0.02:
        spot, near = st["spot"], st["near"]
        who = np.floor(spot).astype(int) % 2
        hop = st["clap"][who]
        size = 0.07 + 0.13 * hop + near * (0.05 + 0.08 * hop)
        dots = np.clip(1.5 - np.abs(spot % 1 - 0.5) / size, 0, 1) * ((g.y < -0.86) | st["pole"])
        rgb += c["sand"] * (dots * (0.22 + 0.9 * hop) * ring * alive)[:, None]

    # --- the two players, always on opposite levels
    play = alive * (1 - 0.92 * quiet) * (1.05 + 0.15 * (scene in (1, 3)) - 0.25 * raging * (scene in (0, 2)))
    if play > 0.03:
        lunge = 0.03 * st["clap"].max()
        fold, sway = st["fold"], 0.13 * np.sin(TAU * st["sway"])
        one, _ = crescent(g, fold, 1.5 * st["turn"] + lunge, 1, sway, 0.21)
        rgb += sea * (one * play)[:, None]
        if s.opened >= 16 or s.drops or raging or s.calm > 4:
            two, _ = crescent(g, (-fold) % 1.0, 1.5 * st["turn"] + 0.30 + lunge, 1, -sway, 0.21)
            other = c["deep"] * 0.8 + sea * 0.35 + (c["coral"] - c["deep"] * 0.8 - sea * 0.35) * dusk
            rgb += other * (two * play)[:, None]

    # --- the sea: only its surface shows, as a line that rolls round the frame
    if quiet > 0.02:
        level = -0.25 + 0.55 * np.sin(TAU * st["clock"] / 16) + 0.10 * np.sin(TAU * (lap * 2 + st["clock"] / 8))
        line = np.clip(1.5 - np.abs(g.y - level) / (0.045 + 0.035 * st["near"]), 0, 1)
        glow = np.clip(1 - (level - g.y) / 0.5, 0, 1) * (g.y < level) * (g.lane < 0.45)
        rgb += c["silver"] * (line * 0.65 * quiet * alive)[:, None]
        rgb += c["deep"] * (glow * 0.40 * quiet * alive)[:, None]
        moon = np.clip(1.5 - np.abs((lap - st["clock"] / 64) % 1.0 - 0.5) / 0.05, 0, 1) * (g.y > 0.88)
        rgb += c["silver"] * (moon * 0.4 * quiet * alive)[:, None]
    if raging:
        w = st["wave"]
        swell = 0.30 * np.sin(TAU * (lap - w)) + 0.17 * np.sin(TAU * (3 * lap + 1.7 * w)) + 0.20 * st["clap"].max()
        level = (-0.72 if scene != 2 else -0.05) + k["tide"] * swell * (0.75 if scene != 2 else 1.7)
        level = level + st["near"] * (0.26 + 0.42 * st["clap"].max()) * min(1.0, 0.3 + s.drive)  # it breaks on the crowd's side
        crash = np.exp(-s.since / 2.5) if s.drops else 0.0  # the drop: a wave stands up the whole front, then falls back
        level = level + st["near"] * 2.1 * crash
        depth = level - g.y
        foam = np.clip(1.4 - np.abs(depth) / (0.06 + 0.06 * st["near"]), 0, 1) * (0.55 + 0.45 * (g.grain > 0.4))
        # Under it, slanting bands of green, so the water has dark in it
        band = ((g.y * 3.0 + 6 * lap + 2 * w) % 1.0 < 0.38 + 0.20 * st["near"]) * (depth > 0.06) * np.clip(1.1 - depth * (1 - 0.65 * st["near"]), 0.2, 1)
        body = c["deep"] + (sea - c["deep"]) * np.clip(1.2 - depth * (1.5 - 1.1 * st["near"]), 0, 1)[:, None]
        body = body + (c["coral"] - body) * (0.75 * dusk * (depth < 0.45))[:, None]
        rgb += body * (band * (0.95 + st["near"] * (0.35 + 0.5 * st["clap"].max())) * s.storm * alive)[:, None]
        rgb += c["silver"] * (foam * (0.62 + 0.35 * ear.thump) * s.storm * alive)[:, None]

    # --- she leaps: on the drop, then every four beats, always across the front
    often = 4
    if s.drop or f.pad["leap"].pressed or raging and ear.beat and st["clock"] - st["last"] > often - 0.5:
        st["last"] = st["clock"]
        at = (1, 5)[st["side"]]  # a front corner on the floor
        st["side"] ^= 1
        legs, end = leap(cube, at, 4)
        st["leaps"] = st["leaps"][-3:] + [[0.0, legs, end]]
        if s.drops >= 2 or scene == 3:
            legs, end2 = leap(cube, at ^ 4, 4)
            st["leaps"].append([0.0, legs, end2])
        st["splash"] = st["splash"][-3:] + [[0.0, at]]
        st["place"] += 1
    keep = 1 - 0.40 * bool(st["leaps"]) * (1 - 0.6 * st["near"])[:, None] if st["leaps"] else None
    for one in st["splash"]:
        one[0] += beats
        ringed = np.abs(g.gaps[:, one[1]] - 0.62 * one[0] ** 0.6)
        rgb += c["silver"] * (np.clip(1.4 - ringed / 0.05, 0, 1) * (g.grain > 0.25) * np.exp(-one[0] / 0.7) * 0.9)[:, None]
    st["splash"] = [x for x in st["splash"] if x[0] < 2.5]
    if keep is not None:
        rgb *= keep
    for one in list(st["leaps"]):
        one[0] += beats
        t = one[0] / 4.0
        head = 4.6 * (t + 0.10 * np.sin(TAU * t))  # quick out, hanging at the top, quick back in
        for i, (idx, along) in enumerate(one[1]):
            behind = head - i - along
            on = (behind > 0) & (behind < 1.35)
            if not on.any():
                continue
            scale = 0.30 + 0.70 * (np.abs((behind * 8 + 0.35 * np.sin(20 * along)) % 1.0 - 0.5) * 2 < 0.62)
            fluke = np.clip((behind - 1.05) / 0.1, 0, 1)
            skin = c["coral"] * 0.9 + (c["sea"] - c["coral"] * 0.9) * np.clip((behind - 0.25) / 0.25, 0, 1)[:, None]
            skin = skin + (c["silver"] - skin) * np.maximum(fluke, behind < 0.10)[:, None]
            rgb[idx] = np.maximum(rgb[idx], skin * (on * np.maximum(scale, fluke) * 1.15 * alive)[:, None])
        if one[0] > 3.4 and len(one) == 3:
            one.append(True)
            st["splash"] = st["splash"][-3:] + [[0.0, one[2]]]
    st["leaps"] = [x for x in st["leaps"] if x[0] < 5.2]
    rgb *= s.light

    # --- the hero: a silver tail that flicks open at a corner on each sung note
    if h.note:
        st["place"] += 1
        step = (1, 5)[st["place"] % 2]
        st["flicks"] = st["flicks"][-2:] + [[0.0, step + 2 * (h.pitch > 0.45)]]
    rgb *= 1 - 0.45 * h.shine * (1 - 0.5 * s.storm)
    for i, one in enumerate(st["flicks"]):
        held = h.on and i == len(st["flicks"]) - 1
        one[0] += beats * (0.35 if held else 1.0)
        fade = np.exp(-one[0] / 0.55)
        if fade < 0.03:
            continue
        reach = 0.62 * (1 - np.exp(-one[0] / 0.10)) * (1 + 0.25 * np.sin(9 * one[0]) * fade)
        gap = g.gaps[:, one[1]]
        flat = np.abs(g.y - (1 if one[1] & 2 else -1)) < 0.16  # two arms, no post: a fluke
        arm = flat * np.clip((reach - gap) / 0.03, 0, 1)
        tip = 0.40 + 0.60 * np.clip(1 - (reach - gap) / 0.18, 0, 1)
        shine = c["silver"] * 0.8 + c["sea"] * 0.2
        rgb += shine * (arm * tip * fade * 1.45 * alive * s.hero_light)[:, None]
    st["flicks"] = [x for x in st["flicks"] if x[0] < 3]
    f.light("clap", c["sand"], 0.2 + 0.8 * float(st["clap"].max()))
    f.light("leap", c["silver"], 0.25 + 0.75 * s.storm)
