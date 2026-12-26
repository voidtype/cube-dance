"""Two vapour trails on a hot blue evening. One bright white tip climbs from a front corner and circles the front
of the cube, the other comes over from the back, and each leaves a line that swells into peach fluff, reddens and
thins away into the dusk. The singer makes the tips flare and puffs out the cloud, the bass sets the horizon
glowing along the front, and the snare is a glint of sun in the upper corners. Whenever the trails nearly touch
there's a small gold kiss. The drop is the big one: a gold shell bursts from the middle of the top front edge,
and the fluff blows right across the frame from left to right. The second drop blows both ways at once.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Spiller - Groovejet", "artist": "", "bpm": 123.0, "seconds": 378}
SWATCHES = {"dusk": "#0a2a9c", "vapour": "#f4f6ff", "peach": "#ff9568", "blush": "#d43a78", "sun": "#ffb21a"}
PATHS = ((1, 3, 7, 5), (4, 6, 7, 3, 1, 5))  # corners each plane goes round; both spend most of it at the front


def _cloud(rng, wide, tall):
    """Soft fluff that wraps both ways, every level equally common."""
    noise = np.fft.rfft2(rng.standard_normal((48, 256)))
    fy, fx = np.fft.fftfreq(48)[:, None] * 48, np.fft.rfftfreq(256)[None] * 256
    soft = np.exp(-np.square(fx / wide) - np.square(fy / tall)) + 0.02 * np.exp(-np.square(fx / 50) - np.square(fy / 16))
    v = np.fft.irfft2(noise * soft)
    return (np.argsort(np.argsort(v.ravel())).reshape(v.shape) / v.size).astype(np.float32)


def _gap(st, there):
    """Metres from every light to a point."""
    there = np.asarray(there, np.float32)
    return np.sqrt(np.maximum(st["far2"] - 2 * (st["xyz"] @ there) + there @ there, 0))


def setup(cube):
    g = Place(cube)
    legs = []
    for path in PATHS:
        legs.append([cube.route(a, b) for a, b in zip(path, path[1:] + path[:1])])
    ends = [[(cube.corner_xyz[a], cube.corner_xyz[b]) for a, b in zip(p, p[1:] + p[:1])] for p in PATHS]
    kiss = np.array([0.0, 1.3, 1.3], np.float32)
    xyz = np.array(cube.xyz, np.float32)
    return {"xyz": xyz, "far2": np.square(xyz).sum(axis=1), "way": np.where(g.up > 0.5, 1, -1).astype(np.float32),
            "x": g.x.astype(np.float32), "lane": (11 * g.lane).astype(np.float32), "hero": Hero("voice", 280, 1300), "score": Score(), "at": g, "legs": legs, "ends": ends,
            "age": np.full((2, cube.n), 99.0, np.float32), "at_": np.array([0.0, 0.6]), "touch": 9.0,
            "touched": np.zeros(3, np.float32), "cloud": _cloud(cube.rng, 9, 5), "blow": 0.0, "puff": 0.0,
            "row": ((g.up * 0.5 + 0.18 * (g.z + 1)) * 47).astype(int) % 48, "col": ((g.x + 1) * 52).astype(np.float32),
            "from_kiss": np.linalg.norm(cube.xyz - kiss, axis=1).astype(np.float32),
            "corners": [((g.near == k) & g.corner).astype(np.float32) for k in (3, 7)], "glint": np.zeros(2), "side": 0,
            "low": ((g.up < 0.14) & (g.z > -0.9)).astype(np.float32), "wide": np.abs(g.x).astype(np.float32),
            "sky": (0.35 + 0.65 * g.up).astype(np.float32),
            "near": (0.62 + 0.38 * np.clip(2 * g.z + 0.6, 0, 1)).astype(np.float32)}


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["age"][:], st["touch"] = 99.0, 9.0
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    pinch = float(np.clip(s.togo / 6, 0.12, 1)) if s.togo < 6 else 1.0
    st["puff"] = max(st["puff"] * np.exp(-beats / 0.8), h.level if h.on else 0.0)

    # Fly on. The tips reset the age of every light they pass.
    st["age"] += beats * (1 + 2.5 * (1 - pinch))
    pace = (0.22 + 0.33 * s.drive + 0.30 * storm) * min(1.0, 3 * alive)
    tips = []
    for i in (0, 1):
        old = st["at_"][i]
        new = old + beats * pace * (1.0 if i == 0 else 1.13)
        many = len(st["legs"][i])
        for leg in range(int(old), int(new) + 1):
            idx, along = st["legs"][i][leg % many]
            a, b = np.searchsorted(along, (max(0.0, old - leg), new - leg if new - leg < 1 else 2.0))
            st["age"][i][idx[a:b]] = 0.0
        st["at_"][i] = new % many
        a, b = st["ends"][i][int(st["at_"][i]) % many]
        tips.append(a + (b - a) * (st["at_"][i] % 1.0))

    # Blue dusk, only just there, and a horizon that spreads out from the middle with the bass
    rgb += c["dusk"] * (st["sky"] * 0.16 * alive * pinch)[:, None]
    reach = 0.12 + 0.95 * max(ear.thump, 0.55 * ear.rumble) * s.drive
    sun = st["low"] * np.clip((reach - st["wide"]) * 14, 0, 1)
    rgb += c["sun"] * (sun * alive * pinch * (0.30 + 0.45 * ear.thump) * s.drive)[:, None]
    if ear.snap:
        st["side"] ^= 1
        st["glint"][st["side"]] = 1.0
    st["glint"] *= np.exp(-beats / 0.3)
    for k in (0, 1):
        rgb += c["sun"] * (st["corners"][k] * (st["glint"][k] * alive * s.drive * pinch * 0.9))[:, None]

    # Fluff blown across the whole frame, from the drop on
    st["blow"] += beats * (4.0 + 5.0 * storm)
    if storm > 0.01:
        way = st["way"] if s.drops >= 2 else 1.0  # the second time, the top and the bottom blow opposite ways
        drift = st["cloud"][st["row"], (st["col"] - np.float32(st["blow"]) * way).astype(np.int32) & 255]
        thick = np.clip((drift - 0.76 + 0.07 * ear.thump) * 9, 0, 1) * storm
        blown = np.clip(s.since * 1.2 - (st["x"] + 1), 0, 1) if s.since < 4 else 1.0
        rosy = np.clip((drift - 0.76) * 5, 0, 1)[:, None]
        rgb += (c["blush"] * (1 - rosy) + c["peach"] * rosy) * (thick * blown * alive * 0.62 * st["near"])[:, None]

    # The trails: a clean white line, then peach, then rose, breaking up into fluff as it ages
    life = 2.2 + 1.3 * s.drive - 0.5 * storm
    for i in (0, 1):
        on = np.flatnonzero(st["age"][i] < life)
        old = st["age"][i][on] / life
        speck = st["cloud"][(st["row"][on] * 3) % 48, (st["col"][on] * 1.7 + st["lane"][on] - 0.25 * st["blow"]).astype(np.int32) & 255]
        white = np.clip(1 - old * 3.5, 0, 1)
        red = np.clip(old * 2.2 - 0.9, 0, 1)[:, None]
        whole = np.clip((1.12 - 0.95 * old + 0.25 * st["puff"] - speck) * 6, 0, 1)
        bright = whole * (1 - old) ** 0.6 * (0.62 + 0.38 * white) * alive * st["near"][on] * (0.70 + 0.30 * st["puff"])
        tone = c["peach"] * (1 - red) + c["blush"] * red
        tone += (c["vapour"] - tone) * white[:, None]
        rgb[on] = rgb[on] * (1 - 0.8 * np.clip(bright * 1.5, 0, 1))[:, None] + tone * (bright * (0.4 + 0.6 * pinch) * s.hero_light)[:, None]
        gap = _gap(st, tips[i])
        close = np.flatnonzero(gap < 0.5)
        tip = np.clip(1.6 - gap[close] / (0.13 + 0.15 * st["puff"]), 0, 1) * min(1.0, 2 * alive)
        rgb[close] += c["vapour"] * (tip * 1.1 * s.hero_light)[:, None]

    # Kisses: small where they brush past each other, enormous on the drop
    st["touch"] += beats
    if np.linalg.norm(tips[0] - tips[1]) < 0.40 and st["touch"] > 3:
        st["touch"], st["touched"] = 0.0, (tips[0] + tips[1]) / 2
    if st["touch"] < 2:
        gap = _gap(st, st["touched"])
        ring = np.clip(1.5 - np.abs(gap - 0.9 * st["touch"]) / 0.16, 0, 1)
        rgb += c["sun"] * (ring * (1 - st["touch"] / 2) * alive)[:, None]
    rgb *= s.light
    if s.since < 5:
        for late in (0.0, 1.0, 2.0):
            u = s.since - late
            if 0 <= u < 3:
                shell = np.clip(1.6 - np.abs(st["from_kiss"] - 0.2 - 1.35 * u) / 0.30, 0, 1)
                rgb *= (1 - 0.7 * shell)[:, None]
                rgb += c["sun"] * (shell * (1 - u / 3) ** 0.5 * alive * 1.1)[:, None]
