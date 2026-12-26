"""A big low moon over the Magdalena. A bone-white ball of light climbs the near post from the waterline, with black reeds
cutting through it. When it reaches the top it opens along all three beams that meet there. Below, its broken reflection
wriggles over the floor edges in dark river green. The voice is the moon: every syllable makes it swell and flare.
On the drop a drum hits the water, the river leaps up all four posts and closes over the moon. After that each kick throws
a splash up from a different corner while the moon crosses the sky from corner to corner, and the reeds sway.
Later scenes give it a shadow that eats it to a crescent and back, and the second drop brings a second, red moon that
comes round the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "La Luna", "artist": "Jude & Frank/Totó La Momposina", "bpm": 125, "seconds": 143}
SWATCHES = {"bone": "#ffeccb", "river": "#00a050", "deep": "#003a3c", "ember": "#ff3a10", "halo": "#d8a040"}
KNOBS = {"moon": Knob(1.0, 0.4, 1.5), "river": Knob(1.0, 0, 1.5)}
PADS = {"drum": Pad("fire", "river")}
SKY = (7, 3, 2, 6)  # round the top, starting over the near post
TAU = 2 * np.pi


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    x, y, z = (xyz / 1.3).T
    low = np.flatnonzero(y < -0.72)
    posts = [np.flatnonzero(((x > 0) == bool(a >> 2 & 1)) & ((z > 0) == bool(a & 1)) & (np.abs(x) > 0.72) & (np.abs(z) > 0.72))
             for a in (5, 1, 0, 4)]
    fire = Walkers(cube, 5)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "xyz": xyz, "x": x, "y": y, "z": z, "low": low, "posts": posts,
            "wide": np.where(np.abs(x) > np.abs(z), z, x)[low], "side": ((np.abs(x) > np.abs(z)) * 2 + (x + z > 0))[low],
            "rise": 0.0, "flow": 0.0, "sway": 0.0, "arc": 0.0, "goal": 0.0, "splash": np.zeros(4), "n": 0, "swell": 0.0,
            "leap": 0.0, "shade": 9.0, "ring": 9.0, "from": 0, "flies": fire, "flash": 0.0}


def sky(arc, height):
    """Where a moon is: over the corners in turn, sliding along the beams between them."""
    i = int(np.floor(arc))
    t = arc - i
    a, b = SKY[i % 4], SKY[(i + 1) % 4]
    ends = [np.array([1.22 if v >> 2 & 1 else -1.22, 0, 1.22 if v & 1 else -1.22]) for v in (a, b)]
    at = ends[0] * (1 - t) + ends[1] * t
    at[1] = height
    return at.astype(np.float32)


def disc(xyz, at, r, edge=0.02):
    d = xyz - at
    return np.clip((r - np.sqrt(np.einsum("ij,ij->i", d, d))) / edge + 0.5, 0, 1)


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, xyz, y = s.ear, st["xyz"], st["y"]
    alive, tick = min(1.0, 3 * f.energy), 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["splash"][:] = 0
        st.update(rise=0.0, leap=0.0, ring=9.0, arc=0.0, goal=0.0)
    storm = s.storm * (s.drops > 0)
    scene = int(s.scene) % 3 if storm > 0.4 else -1
    twin = s.drops >= 2 and scene >= 0
    if s.drop:
        st.update(leap=1.0, ring=0.0, rise=1.0, n=0, goal=round(st["arc"]))
        st["from"] = int(st["goal"]) % 4
    if f.pad["drum"].pressed:
        st.update(leap=1.0, ring=0.0)
    st["leap"] *= np.exp(-tick / 1.1)
    st["ring"] += tick
    st["splash"] *= np.exp(-tick / 0.9)
    if ear.beat:
        st["n"] += 1
        if scene >= 0 and s.since > 2:
            one = (st["n"] * (1 if s.drops % 2 else 3) + 2 * (st["n"] // 4 % 2)) % 4
            st["splash"][one] = 1.0
            if st["n"] % 4 == 0 or twin:  # and its opposite answers
                st["splash"][(one + 2) % 4] = 0.7
            if st["n"] % 8 == 0:
                st["goal"] += 1
        elif s.drive > 0.4:
            st["splash"][(0, 2, 1, 3)[st["n"] % 4]] = 0.45
    if h.note:
        st["flash"] = 1.0
    st["flash"] *= np.exp(-tick / 0.35)
    st["swell"] += (h.level * h.shine - st["swell"]) * (1 - np.exp(-tick / 0.14))
    st["flow"] += tick * (0.10 + 0.12 * storm + 0.05 * ear.rumble)
    st["sway"] += tick * (0.20 + 0.25 * storm)
    # up out of the river in thirty-two beats, and down again when the drop has passed
    if scene < 0:
        st["rise"] += (tick / 30) * (1 if s.since > 40 else -1)
        st["rise"] = float(np.clip(st["rise"], 0.12, 1.0))
        st["goal"] = round(st["goal"])
    else:
        st["rise"] = min(1.0, st["rise"] + tick / 4)
    st["arc"] += (st["goal"] - st["arc"]) * (1 - np.exp(-tick / 1.6))

    # --- the moon, worked out first because the river needs to know where it is -----------------------
    height = -1.45 + 2.62 * st["rise"] ** 0.9
    at = sky(st["arc"], height)
    r = (0.62 + 0.16 * st["swell"] + 0.30 * storm + 0.07 * ear.thump * storm) * k["moon"]
    moon = disc(xyz, at, r)
    halo = disc(xyz, at, r + 0.22 + 0.10 * st["flash"]) - moon
    reeds = np.abs((2.6 * y + 0.9 * (st["x"] - st["z"]) + 0.35 * np.sin(TAU * st["sway"] / 4 + 2.0 * y)) % 1.0 - 0.5)
    stalks = np.clip(1 - (0.10 - reeds) / 0.02 * (1 - 0.85 * storm), 0, 1) if storm < 0.9 else 1.0
    moon = moon * stalks
    if scene == 1:  # the shadow crosses it and leaves a crescent
        st["shade"] = np.cos(TAU * s.since / 32) * 1.25
        moon = moon * (1 - disc(xyz, at + np.array([0.5, 0.75, -0.5], np.float32) * st["shade"], r * 0.92))
    other = None
    if twin:
        there = sky(-st["arc"] + 2, 1.17)
        other = disc(xyz, there, r * 0.82)

    # --- the river -----------------------------------------------------------------------------------------
    low, wide, flow = st["low"], st["wide"], st["flow"]
    # broken bars, brightest under the moon, that slide against each other
    under = np.hypot(st["x"][low] - at[0] / 1.3, st["z"][low] - at[2] / 1.3)
    wave = np.sin(TAU * (1.9 * wide + flow + 0.31 * st["side"])) + 0.8 * np.sin(TAU * (3.1 * wide - 1.6 * flow))
    level = 0.45 + 0.25 * storm + 0.5 * np.exp(-under / 0.8) + 0.35 * ear.thump * s.drive
    glint = np.clip((wave - 0.55 + 0.25 * st["swell"]) / 0.15, 0, 1)
    wet = k["river"] * (0.55 + 0.45 * st["rise"]) * (1 - 0.6 * st["leap"])
    rgb[low] += c["river"] * (glint * level * wet * 0.75)[:, None]
    rgb[low] += c["deep"] * (0.35 * wet)
    # pieces of the reflection near the moon's foot are bone, not green
    rgb[low] += c["bone"] * (glint * np.clip(1.1 - under / 0.55, 0, 1) * 0.5 * wet * st["rise"])[:, None]
    if st["ring"] < 4:  # the drum: one hard ring running out over the water
        rgb[low] += c["bone"] * (np.clip(1.4 - np.abs(under - 0.95 * st["ring"]) / 0.05, 0, 1) * np.clip(1.3 - st["ring"] / 3, 0, 1))[:, None]

    # splashes: broken pieces of river thrown up the posts
    for i, idx in enumerate(st["posts"]):
        up = (y[idx] + 1) / 2
        throw = max(0.92 * st["splash"][i], 1.12 * float(np.sin(np.pi * np.clip(st["ring"] / 2.2, 0, 1))) if st["ring"] < 2.2 else 0)
        if throw < 0.03:
            continue
        bits = np.clip((np.sin(TAU * (4.5 * up - 1.5 * throw + 0.3 * i)) + 0.45) / 0.15, 0, 1)
        body = np.clip((throw - up) / 0.015, 0, 1)
        lip = np.clip(1.4 - np.abs(up - throw) / 0.03, 0, 1)
        rgb[idx] += c["river"] * (body * bits * 1.0 * min(1, 2 * throw) * k["river"])[:, None] + c["bone"] * (lip * 0.7 * min(1, 2 * throw))[:, None]
    if scene == 2:  # fireflies over the bank
        st["flies"].move(tick * 0.22)
        rgb += c["halo"] * (st["flies"].light(0.10).max(axis=1) * (0.5 + 0.5 * ear.crack))[:, None]
    if other is not None:
        rgb *= (1 - other)[:, None]
        rgb += c["ember"] * (other * (0.65 + 0.35 * ear.thump))[:, None]
    rgb *= alive * s.light

    # --- the moon itself, last -------------------------------------------------------------------------------
    shine = alive * s.hero_light
    rgb *= (1 - moon)[:, None]
    rgb += c["halo"] * (halo * (0.10 + 0.55 * st["flash"]) * shine)[:, None]
    rgb += c["bone"] * (moon * (0.42 + 0.60 * st["swell"] + 0.15 * storm) * shine)[:, None]
    f.light("drum", c["river"], 0.2 + 0.8 * st["leap"])
