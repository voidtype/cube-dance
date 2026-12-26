"""Hand-pulled noodles. One thick floury rope is stretched from post to post, whipped down and slapped on
a floor edge with a crack of white dust, and folded: one is two, two are four, four are eight, each slap
finer and pulled the other way. The drop carries the count past seeing: a trembling curtain of cream
threads with a hand moving through it, then the rope swung like a skipping rope, a whirl of strands, and
a slap on every beat. In a breakdown it's all black broth, one noodle, and rings of chilli oil.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Slap", "artist": "Umek", "bpm": 127.0, "seconds": 440}
SWATCHES = {"dough": "#ffc878", "flour": "#fff6e8", "oil": "#ff6a00", "chilli": "#ff1500"}
KNOBS = {"pull": Knob(1.0, 0.3, 1.5), "dust": Knob(1.0, 0.0, 1.5)}
PADS = {"slap": Pad("fire", "flour"), "broth": Pad("hold", "oil")}
SCENES = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1))  # curtain, skipping rope, whirl, a slap a beat
SIDES = ((2, 1), (0, 1), (2, -1), (0, -1))  # which floor edge is slapped


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    level = ~at.post & ~at.corner
    along = np.where(np.abs(x) < np.abs(z), x, z)
    floor = (y < -0.85) & (np.maximum(np.abs(x), np.abs(z)) > 0.8)
    ends = np.where(np.arange(2)[:, None] == 0, x, z)
    return {"hero": Hero("stab", 260, 2000), "score": Score(), "at": at, "x": x, "y": y, "z": z, "level": level,
            "along": along, "floor": np.flatnonzero(floor), "lap": at.around[floor].astype(np.float32), "ends": ends,
            "edges": [np.flatnonzero(floor & ((x if a == 0 else z) * way > 0.86)) for a, way in SIDES],
            "since": 2.0, "fold": 0, "slaps": 0, "dust": 0.0, "side": 0, "wave": 0.0, "pluck": 0.0,
            "swing": 0.125, "whirl": 0.0, "hand": 0.0, "rings": [], "spot": 0.0, "breath": 0.0}


def _threads(v, count, spread=1.0):
    """Hard-sided noodles stacked round v = 0. Twice as many are thinner and closer."""
    gap = min(0.55, 1.75 / count) * spread
    half = max(0.026, 0.19 / count ** 0.62) * (0.4 + 0.6 * spread)
    cell = v / gap + (count - 1) / 2
    n = np.clip(np.round(cell), 0, count - 1)
    return np.clip(1.4 - np.abs(cell - n) * gap / half * 1.0, 0, 1) ** 0.5


def render(f, rgb):
    st, c, k, cube = f.state, f.colour, f.knob, f.cube
    h, at, x, y, z = st["hero"], st["at"], st["x"], st["y"], st["z"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(since=2.0, fold=0, rings=[], dust=0.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    scene = SCENES[(max(1, s.drops) - 1) % 3][s.scene % 4] if storm > 0.45 else -1
    broth = float(np.clip((s.calm - 1) / 3, 0, 1)) if s.drops or s.opened > 8 else 0.0
    broth = max(broth, float(f.pad["broth"].held))
    work = 1 - broth

    # --- the slap: heard, about once a bar, or on every beat ---
    st["since"] += beats
    quick = scene == 3
    due = st["since"] > (0.8 if quick else 3.4) and ear.snap or st["since"] > (0.9 if quick else 3.9) and ear.beat
    slap = s.drop or f.pad["slap"].pressed or due and s.drive > 0.4
    if slap:
        st["since"], st["dust"] = 0.0, 1.0
        st["slaps"] += 1
        st["side"] = (st["side"] + 1) % 4
        if quick or st["slaps"] % 2 == 0:
            st["fold"] = (st["fold"] + 1) % (4 if quick else 6)
        if s.drop:
            st["fold"], st["hand"] = 0, 0.0
    st["dust"] *= np.exp(-beats / 0.55)
    st["pluck"] = 1.0 if h.note else st["pluck"] * np.exp(-beats / 0.30)
    st["wave"] += way * beats * (0.5 + 0.5 * h.level)
    q = st["since"]
    shake = 0.030 * st["pluck"] * np.sin(TAU * 3 * st["wave"])

    # --- pulling: lifted off the floor, stretched, whipped down again ---
    light = np.zeros(cube.n, np.float32)
    if scene in (-1, 3) and work > 0.01:
        length = 1.0 if quick else 4.0
        up = np.clip((q / length - 0.10) / 0.35, 0, 1)
        up = up * up * (3 - 2 * up) * (1 - np.clip((q / length - 0.86) / 0.14, 0, 1) ** 2)
        a, b = (x, z) if st["side"] % 2 else (z, x)  # pulled along a, and it hangs askew along b
        sag = 0.55 * np.sin(TAU * (0.5 * q if not quick else q)) * k["pull"]
        height = -0.98 + 1.03 * up
        v = y - height + up * (0.32 * b * (1 if st["side"] < 2 else -1) + sag * (1 - a * a)) + shake * (1 + a)
        light = _threads(v, 2 ** st["fold"], 0.10 + 0.90 * up) * (0.65 + 0.35 * st["pluck"]) * work
    elif scene == 0:  # the curtain: too many to count, and a hand going through it
        st["hand"] += way * beats / 16
        turn = np.abs((at.around - st["hand"]) % 1 - 0.5) * 2  # 1 at the hand
        fall = min(1.0, 0.25 + s.since / 0.7) if s.scene == 0 else 1.0
        # The kick tugs the bundle down and the clap separates its strands.
        fall *= 0.68 + 0.32 * ear.thump
        hem = 1.05 - 2.1 * fall * (0.55 + 0.45 * np.sin(TAU * (2 * at.around + 0.25 * st["wave"])) ** 2) * (0.75 + 0.25 * at.lane)
        comb = ((st["along"] + 0.05 * np.sin(5 * st["along"] + TAU * st["wave"]) + 2 * shake) * 11) % 1 < 0.55
        hang = np.where(at.post | at.corner & (y > 0), 1.0, np.where(st["level"], comb, 0.0))
        parted = np.clip((0.85 - 0.31 * ear.crack - turn) * 12, 0, 1)
        light = hang * (y > hem) * parted * (0.80 + 0.08 * st["pluck"])
        tip = at.post & (np.abs(y - hem) < 0.05)
        light = np.maximum(light, tip * parted)
    elif scene == 1:  # swung round like a skipping rope, a rail on every beat
        goal = np.floor(st["swing"] * 4)
        st["swing"] += way * beats / 4
        if ear.beat:  # keep it landing on the beat
            st["swing"] += 0.35 * (np.round(st["swing"] * 4 - 0.5) + 0.5 - st["swing"] * 4) / 4
        a, b = (x, z) if s.scene // 4 % 2 == 0 else (z, x)
        round_ = np.arctan2(y, b) / TAU
        for one in range(2):
            off = (round_ - st["swing"] * (1 if one == 0 else -1) + 0.5 * one + 0.03 * a * np.sin(TAU * st["wave"]) + 0.5) % 1 - 0.5
            strand = _threads(off * 5, 3 if goal % 8 < 4 else 5, 0.45)
            light = np.maximum(light, strand * (0.7 + 0.3 * st["pluck"]) * (1.0 if one == 0 else 0.55))
    elif scene == 2:  # a whirl of strands, twisting tighter with every bar
        st["whirl"] += way * beats * (0.045 + 0.09 * ear.thump)
        w = TAU * st["whirl"]
        flat = x * np.cos(w) + z * np.sin(w)
        v = y * np.cos(0.7 * w) + flat * np.sin(0.7 * w) + 0.16 * np.sin(2.5 * flat + TAU * st["wave"] / 2) + shake
        count = (6, 9, 14, 20)[int(s.since // 8) % 4]
        light = _threads(v, count) * (0.75 + 0.15 * st["pluck"])
    gain = alive * (0.75 + 0.25 * s.drive) * (1.0 if scene >= 0 else 0.55)
    light = light * gain
    hot = np.clip(st["pluck"] * (0.8 if scene < 0 else 0.35) + (scene >= 0) * 0.25, 0, 1)
    rgb += (c["dough"] * (1 - hot) + c["flour"] * hot) * light[:, None]

    # --- black broth: one noodle, and oil that opens in rings on every note ---
    if broth > 0.01:
        st["breath"] += way * beats / 16
        turn = TAU * st["breath"]
        v = y + 0.55 * np.sin(turn) + 0.45 * x * np.cos(0.7 * turn) + 0.45 * z * np.sin(0.7 * turn)
        one = np.clip(1.6 - np.abs(v) / 0.05, 0, 1) * (y > -0.85)
        rgb += c["dough"] * (one * broth * alive * (0.45 + 0.55 * h.level))[:, None]
        if h.note or ear.kick:
            st["spot"] = (st["spot"] + 0.382) % 1
            st["rings"] = st["rings"][-5:] + [[0.0, st["spot"], h.note]]
    st["rings"] = [r for r in st["rings"] if r[0] < 6]
    for ring in st["rings"]:
        ring[0] += beats
        off = np.abs((st["lap"] - ring[1] + 0.5) % 1 - 0.5)
        lit = (np.abs(off - 0.022 * ring[0]) < 0.007) * (1 - ring[0] / 6) * alive * broth
        rgb[st["floor"]] += (c["oil"] if ring[2] else c["chilli"]) * lit[:, None]

    # Chilli oil knocked loose by the pull. It rolls from the centre out,
    # then inward on the next eight. The hats split it into fine droplets.
    if work * s.drive > 0.05:
        edge = st["edges"][0]
        u = abs(x[edge])
        if int(ear.beats // 8) % 2:
            u = 1 - u
        width = 0.08 + 0.17 * ear.rumble
        spill = abs(u - (1 - ear.thump)) < width
        drops = ((u * 7 - st["wave"]) % 1 < 0.43) & (u < ear.rumble)
        rgb[edge] += np.outer(spill * work * s.drive * (0.38 + 0.52 * ear.thump), c["chilli"])
        rgb[edge] += np.outer(drops * work * s.drive * ear.air, c["oil"])

    rgb *= s.light
    # --- the crack: a floor edge goes white, and the dust climbs off it ---
    if st["dust"] > 0.02:
        dust = st["dust"] * alive * s.hero_light * min(1.2, k["dust"])
        edges = st["edges"] if s.drop or s.since < 3 or quick and st["fold"] == 0 else [st["edges"][st["side"]]]
        for idx in edges:
            rgb[idx] = np.maximum(rgb[idx], c["flour"] * dust)
        axis, sign = SIDES[st["side"]]
        close = st["ends"][axis // 2] * sign > 0.8
        rise = -1 + (1.5 if s.since < 4 else 1.0) * (1 - st["dust"] ** 1.5)
        cloud = close & (y < rise) & (at.grain < 0.38 * st["dust"])
        rgb[cloud] += c["flour"] * (0.8 * st["dust"] ** 0.5 * dust ** 0.5)
    f.light("slap", c["flour"], 0.2 + 0.8 * st["dust"])
