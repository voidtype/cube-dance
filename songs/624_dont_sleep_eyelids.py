"""An eye fighting to stay open. Two heavy charcoal lids sink towards each other and leave a narrowing
slit of sore yellow, and every snare jerks them back open. In the breakdown they shut, and slow violet
and green phosphenes swim behind them. The drop pins them wide: a bare white pupil in a yellow iris darts
round the frame on the drums, throwing a thin startled ring off each snare, unable to rest. Every eight
bars the head tips over so the lids close from another side. By the second drop it's bloodshot and
seeing double, two pupils that split and snap back together.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Don't Sleep", "artist": "Dimension/Culture Shock", "bpm": 174, "seconds": 223}
SWATCHES = {"sore": "#ffc400", "lid": "#3a3650", "lip": "#ff4a12", "pupil": "#ffffff", "vein": "#ff1020",
            "phos": "#6a2bff", "phos2": "#19c987"}


def setup(cube):
    at, rng = Place(cube), cube.rng
    xyz = cube.xyz.astype(np.float32)
    # Lashes: short hard ticks along every strip, and folds in the skin of the lid
    along = np.abs(xyz).argsort(axis=1)[:, 0]
    s = np.take_along_axis(xyz, along[:, None], 1)[:, 0]
    return {
        "hero": Hero("voice", 350, 1100), "score": Score(), "at": at, "xyz": xyz, "s": s,
        "lash": (np.abs((s * 4.2) % 1 - 0.5) < 0.13).astype(np.float32),
        "vein": (np.sin(s * 23 + 5 * at.lane * 6) + np.sin(s * 9.7 + at.lane * 40) > 0.95).astype(np.float32),
        "spots": xyz[rng.permutation(cube.n)[:512]], "k": 0,
        "open": 0.5, "jerk": 0.0, "eye": np.array([[1.3, 0.2, 1.3], [1.3, 0.2, 1.3]], np.float32),
        "goal": np.array([[1.3, 0.2, 1.3], [1.3, 0.2, 1.3]], np.float32), "rings": [], "wide": 0.0,
        "tip": np.array([0.0, 1.0, 0.0]), "clock": 0.0, "dilate": 0.0, "shut": 0.0, "act": -1, "since": 9.0,
    }


def look(st, i, far=1.1):
    """Pick somewhere new to stare, never close to where we are."""
    for _ in range(12):
        st["k"] = (st["k"] + 1) % 512
        p = st["spots"][st["k"]]
        if np.linalg.norm(p - st["goal"][i]) > far:
            break
    st["goal"][i] = p


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"].clear()
    st["clock"] += beats
    st["since"] += beats
    wide = s.storm > 0.5
    asleep = s.calm > 6 and not wide
    alive = min(1.0, 3 * f.energy)

    # The head tips over: the direction the lids close along
    act = int(s.scene) if s.drops else int(s.opened // 32)
    way = np.array([[0, 1, 0], [0.55, 0.8, 0.25], [0.95, 0.15, 0.3], [-0.45, 0.85, 0.3]][act % 4], float)
    if asleep:
        way = np.array([0.12 * np.sin(st["clock"] * 0.1), 1, 0])
    st["tip"] += (way - st["tip"]) * (1 - np.exp(-beats / 1.5))
    up = (st["tip"] / np.linalg.norm(st["tip"])).astype(np.float32)
    d = xyz @ up

    # The lids. They always sink; a snare jerks them back
    if s.drop:
        st["open"], st["wide"] = 1.45, 1.0
        st["shut"] = 0.0
        look(st, 0), look(st, 1)
        st["rings"].append([st["goal"][0].copy(), 0.0, 1.0])
    startled = ear.snap and st["since"] > 0.8 or ear.beat and st["since"] > 3.5 and not asleep
    if startled:
        st["since"] = 0.0
        if not asleep:
            st["open"] = max(st["open"], 1.0 if wide else 0.72)
    low = 0.0 if asleep else 0.62 if wide else 0.07
    st["open"] += (low - st["open"]) * (1 - np.exp(-beats / (3.0 if wide else 1.3)))
    gap = np.abs(d) - st["open"]
    lid = gap > 0
    fold = np.exp(-np.maximum(gap, 0) * 2.2) * lid
    skin_ = (0.10 + 0.35 * st["lash"] * (0.3 + fold)) * lid
    rgb += (skin_ * alive)[:, None] * c["lid"]
    lip = np.clip(1.4 - np.abs(gap) / (0.075 if wide else 0.035), 0, 1)
    rgb += (lip * (0.35 if asleep else 0.75) * alive)[:, None] * c["lip"]
    red = float(np.clip((s.drops - 1) * 0.8, 0, 1)) * s.storm
    slit = 1.0 - lid
    if not wide:
        sore = slit * (0.45 + 0.55 * np.exp(-st["since"] * 1.2))
        rgb += (sore * alive * (0.15 if asleep else 0.7))[:, None] * c["sore"]
    if red > 0.02:  # bloodshot: broken red threads in the white of the eye
        rgb += (slit * st["vein"] * red * (0.35 + 0.35 * ear.thump))[:, None] * c["vein"]

    # Behind shut lids: phosphenes, soft rings that drift and swell with the voice
    st["shut"] += (float(asleep) - st["shut"]) * (1 - np.exp(-beats / 3))
    if st["shut"] > 0.02:
        for i, name in enumerate(("phos", "phos2")):
            q = st["clock"] * (0.075 + 0.02 * i) + 2.6 * i
            at = np.array([1.2 * np.sin(q), 0.9 * np.sin(q * 1.7 + 1), 1.2 * np.cos(q * 1.13)], np.float32)
            r = np.sqrt(np.square(xyz - at).sum(axis=1))
            size = 0.95 + 0.35 * np.sin(q * 2.3) + 0.25 * h.level
            ring = np.exp(-np.square((r - size) / 0.16))
            rgb += (ring * st["shut"] * alive * (0.35 + 0.5 * h.level))[:, None] * c[name]
    rgb *= s.light

    # The pupil. It can't settle: it darts on every kick and snare, and shivers between
    if wide:
        if ear.kick or startled:
            look(st, 0, 0.9 if ear.kick else 1.7)
            twin = red > 0.3 and (int(st["clock"]) // 8) % 4 != 3
            if twin:
                look(st, 1, 0.9)
            else:
                st["goal"][1] = st["goal"][0]
            if startled:
                st["rings"].append([st["goal"][0].copy(), 0.0, 0.8])
        st["eye"] += (st["goal"] - st["eye"]) * (1 - np.exp(-beats / 0.09))
        st["dilate"] += (h.level - st["dilate"]) * (1 - np.exp(-beats / 0.2))
        shiver = 0.025 * np.sin(st["clock"] * np.array([19.0, 23.0, 29.0]))
        both = np.linalg.norm(st["eye"][0] - st["eye"][1]) > 0.1
        for i in range(2 if both else 1):
            r = np.sqrt(np.square(xyz - (st["eye"][i] + shiver).astype(np.float32)).sum(axis=1))
            core = 0.27 + 0.12 * st["dilate"]
            iris = 0.98 + 0.16 * ear.thump
            clear = r < iris + 0.12  # a dark rim, so the eye stands off everything else
            rgb[clear] *= 0.06
            stripes = np.where(r > iris - 0.2, 1.0, 0.72)
            band = (r > core + 0.11) & (r < iris)
            rgb += (band * stripes * (0.62 + 0.38 * r / iris) * s.hero_light)[:, None] * c["sore"]
            rgb += (np.clip((core - r) / 0.03, 0, 1) * s.hero_light)[:, None] * c["pupil"]
    keep = []
    for ring in st["rings"][-3:]:
        ring[1] += 1.5 * beats
        ring[2] *= np.exp(-beats / 1.1)
        if ring[2] > 0.05 and ring[1] < 3.6:
            r = np.sqrt(np.square(xyz - ring[0]).sum(axis=1))
            line = np.clip(1.4 - np.abs(r - 0.7 - ring[1]) / 0.10, 0, 1)
            rgb += (line * ring[2] * s.hero_light)[:, None] * c["sore"]
            keep.append(ring)
    st["rings"] = keep
    np.clip(rgb, 0, 1, out=rgb)
