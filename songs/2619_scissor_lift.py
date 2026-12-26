"""A scissor lift with no top stop. Crossed struts in safety orange lie folded on the floor.

Each growl of the bass jacks them up a notch: flat crosses squeeze into tall thin diamonds up all
four posts, the feet slide in along the bottom rails and a little white deck sways on top with a
beacon going round it. At the drop it shoots straight through the roof, new crosses pouring up from
below, until a hose bursts and the whole thing slams shut in a ring of oily sparks. Then it goes
wrong in new ways: two legs against the other two with the deck see-sawing, then hung upside down
from the roof. The second drop starts with the see-saw, and has blue hydraulic oil in it.
"""
import numpy as np
from cube_dance.program import Pad
from cube_dance.songkit import TAU, Hero, Score

API = 1
SONG = {"title": "Elevate", "artist": "The Bloody Beetroots, Teddy Killerz", "bpm": 175.0, "seconds": 207}
SWATCHES = {"orange": "#ff5200", "deck": "#f4f1ff", "spark": "#ffb52e", "oil": "#1f6bff", "bolt": "#ffd9a0"}
PADS = {"up": Pad("fire", "orange"), "slam": Pad("fire", "spark")}
CROSSES = 5
TALL = 2.45


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    x, y, z = xyz.T
    post = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95))
    # the four tubes of a post take turns, so the light zigzags round it like crossed struts
    odd = (np.abs(x) > 1.15) ^ (np.abs(z) > 1.15)
    leg = ((x > 0) * 2 + (z > 0)).astype(int)
    side = np.where(np.abs(z) > np.abs(x), np.where(z > 0, 0, 2), np.where(x > 0, 1, 3))
    step = np.choose(side, [x, -z, -x, z])
    loop = (side + np.clip(step / 2.6 + 0.5, 0, 1)) % 4
    rails = {}
    for name, there in (("floor", y < -0.95), ("roof", y > 0.95)):
        i = np.flatnonzero(there)
        rails[name] = (i, np.abs(step[i]), loop[i].astype(np.float32), odd_rail(xyz[i], side[i]))
    n = 16
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "rng": cube.rng, "x": x / 1.3, "y": y, "z": z / 1.3,
        "post": post, "odd": odd[post] * 0.5, "leg": leg[post], "rails": rails,
        "around": (np.arctan2(z, x) / TAU % 1.0).astype(np.float32),
        "high": np.full(4, 0.15), "speed": np.zeros(4), "goal": np.full(4, 0.15), "scroll": 0.0,
        "shot": 99.0, "slam": 9.0, "scene": 0, "act": 0, "notes": 0, "quiet": 0.0, "flip": 1.0,
        "sway": 0.0, "roof": 0.0, "beat": 0, "hose": 0, "down": 0.0,
        "from": np.zeros(n), "rush": cube.rng.uniform(0.5, 1.5, n) * np.where(np.arange(n) % 2, 1, -1),
        "leap": cube.rng.uniform(0.5, 1.7, (4, 3)), "lane": lanes(cube)[post],
    }


def lanes(cube):
    lane = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.random()
    return lane


def odd_rail(p, side):
    out = np.where(side % 2 == 0, np.abs(p[:, 2]), np.abs(p[:, 0])) > 1.15
    return ((np.abs(p[:, 1]) > 1.15) ^ out) * 0.5


def slam(st):
    st["slam"], st["goal"][:], st["speed"][:] = 0.0, 0.15, -9.0
    st["from"] = (st["rng"].integers(0, 4) + np.arange(16) // 2 * 0.5 + 0.5) % 4


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    if f.discontinuity:
        st["shot"], st["slam"], st["down"], st["roof"] = 99.0, 9.0, 0.0, 0.0
        st["high"][:] = st["goal"][:] = 0.15
        st["speed"][:] = 0
        st["flip"] = 1.0
    storm = s.storm > 0.6
    late = s.drops > 0 and s.drops % 2 == 0
    kind = (s.scene + late) % 3 if storm else 0
    changed, st["scene"] = s.scene != st["scene"], s.scene
    if s.drop or storm and changed and s.drive > 0.5 and s.since > 24 or f.pad["up"].pressed:
        st["shot"], st["down"] = 0.0, 0.0
        st["flip"] = -1.0 if kind == 2 else 1.0
        st["speed"][:] = 4.0
    if not storm:
        st["flip"] = 1.0
    before = st["shot"]
    st["shot"] = min(99.0, before + beats)
    st["slam"] = min(99.0, st["slam"] + beats)
    shooting = st["shot"] < 7.0
    if before < 5.6 <= st["shot"]:
        st["hose"] = int(st["rng"].integers(0, 4))
    if before < 7.0 <= st["shot"] or f.pad["slam"].pressed:
        slam(st)

    # --- the jack: a notch for each growl ---
    goal = st["goal"]
    st["quiet"] += beats
    act = s.opened // 32
    if s.ear.beat:
        st["beat"] += 1
        if storm and not shooting and kind != 1 and st["beat"] % 16 == 0 and goal.max() > 1.5:
            slam(st)
    if not storm and act != st["act"] and goal.min() > 1.6:
        st["down"] = 5.0  # let the air out and start again
    st["act"] = act
    notch = h.note or st["quiet"] > 3.8 and (s.ear.beat or s.ear.snap)
    if notch and not shooting and st["slam"] > 0.7 and st["down"] <= 0:
        st["quiet"] = 0.0
        st["notes"] += 1
        if storm and kind == 1:  # two legs up, two legs down
            up = (np.arange(4) % 3 == 0) == (st["notes"] // 2 % 2 == 0)
            goal[:] = np.where(up, 2.1, 0.45)
        else:
            goal[:] = np.minimum(TALL - 0.15, goal.mean() + (0.34 if storm else 0.2))
    if st["down"] > 0:
        st["down"] -= beats
        goal -= beats * 0.6
    if s.ear.lift > 0:
        goal[:] = np.maximum(goal, 2.2 * s.ear.lift)
    np.clip(goal, 0.15, TALL, out=goal)
    small = min(beats, 0.08)
    if shooting:  # nothing stops it
        st["high"] += 6.5 * beats * (1 + st["shot"])
        st["high"] = np.minimum(st["high"], 6.0)
        st["scroll"] += beats * (0.9 + 0.35 * st["shot"]) * 0.8
        st["speed"][:] = 0
    else:
        stiff, drag = (260, 26) if st["slam"] < 1.5 else (150, 15)
        if st["slam"] < 0.3:
            st["high"] = np.minimum(st["high"], TALL)
        st["speed"] += ((goal - st["high"]) * stiff - st["speed"] * drag) * small
        st["high"] = np.clip(st["high"] + st["speed"] * small, 0.12, TALL + 0.2)
        st["scroll"] = 0.0
    high = st["high"]
    if before < 0.5 <= st["shot"]:
        st["roof"] = 1.0
    st["roof"] *= np.exp(-beats / 0.6)

    # --- the struts ---
    post, leg, flip = st["post"], st["leg"], st["flip"]
    base = st["y"][post] * flip + 1.33
    tall = high[leg]
    if shooting:
        each = 0.50 - 0.03 * st["shot"]
    else:
        each = np.maximum(tall / CROSSES, 0.05)
    phase = (base - st["scroll"]) / each + st["odd"]
    fold = np.abs(phase % 1.0 - 0.5)
    steep = np.clip(high.mean() / TALL, 0, 1)
    strut = np.clip((0.27 - fold) / 0.035 + 0.5, 0, 1) * (base < tall)
    pivot = np.clip(1 - np.abs(fold - 0.25) / 0.05, 0, 1) * (base < tall)
    jolt = np.exp(-h.since * 4) * (0.35 + 0.65 * storm)
    power = 0.42 + 0.22 * s.drive + 0.36 * max(jolt, float(shooting))
    legs = (strut * power)[:, None] * c["orange"]
    legs += (pivot * (0.12 + 0.6 * jolt) * (tall > 0.7))[:, None] * c["bolt"]
    rgb[post] += legs

    # --- the feet slide in along the rails as it goes up; folded flat they fill them ---
    for name, sign in (("floor", 1.0), ("roof", -1.0)):
        i, far, loop, odd = st["rails"][name]
        if sign == flip and not shooting:
            foot = 1.12 * np.sqrt(max(0.0, 1 - (0.94 * steep) ** 2))
            flat = np.clip((0.27 - np.abs((far / 0.62 + odd) % 1.0 - 0.5)) / 0.03 + 0.5, 0, 1) * (far < foot)
            shoe = np.clip((0.09 - np.abs(far - foot)) / 0.02 + 0.5, 0, 1)
            rgb[i] += (flat * power * max(0.0, 1 - 1.5 * steep) + 0.8 * shoe * power)[:, None] * c["orange"]
        if sign == -flip and st["roof"] > 0.03:  # it went clean through here
            torn = np.clip((far - 1.35 * (1 - st["roof"])) / 0.03 + 0.5, 0, 1)
            rgb[i] += (torn * st["roof"])[:, None] * c["deck"]

    # --- the deck, swaying on top with its beacon ---
    st["sway"] = (st["sway"] + beats / 8) % 64
    if not shooting or st["shot"] < 1.5:
        rock = 0.07 * steep * (1 + 1.5 * (s.drive < 0.4))
        a = high.mean() - 1.33 + 0.05
        tx = (high[2] + high[3] - high[0] - high[1]) / 4 + rock * np.sin(st["sway"] * TAU)
        tz = (high[1] + high[3] - high[0] - high[2]) / 4 + rock * np.cos(st["sway"] * TAU * 0.7)
        tw = (high[0] + high[3] - high[1] - high[2]) / 4
        level = a + tx * st["x"] + tz * st["z"] + tw * st["x"] * st["z"]
        near = np.flatnonzero(np.abs(st["y"] * flip - level) < 0.09)
        thin = np.clip((0.055 - np.abs(st["y"][near] * flip - level[near])) / 0.015 + 0.5, 0, 1)
        turn = np.abs((st["around"][near] - st["sway"] * 2 + 0.5) % 1.0 - 0.5)
        beacon = np.clip(1.5 - turn / 0.07, 0, 1)
        plain = 0.75 if s.drive > 0.4 or storm else 0.16
        rgb[near] *= (1 - 0.9 * thin)[:, None]
        rgb[near] += (thin * plain)[:, None] * c["deck"] + (thin * beacon)[:, None] * c["spark"]
    rgb *= s.light

    # --- the hose goes, then the slam ---
    oil = c["oil"] if late else c["spark"]
    if 5.6 < st["shot"] < 7.0:
        there = leg == st["hose"]
        spray = ((base * 1.6 + st["shot"] * 4 + st["lane"] * 7) % 1.0 < 0.22) & there
        rgb[post[there]] *= 0.25
        rgb[post] += (spray * 0.95)[:, None] * (0.35 * c["deck"] + 0.65 * oil)
    if st["slam"] < 4:
        t = st["slam"]
        i, far, loop, odd = st["rails"]["floor" if flip > 0 else "roof"]
        run = 0.75 * (1 - np.exp(-t / 0.7))
        spots = (st["from"] + st["rush"] * run) % 4
        gap = np.abs((loop[:, None] - spots.astype(np.float32) + 2) % 4 - 2)
        size = 0.022 + 0.05 * np.exp(-t / 0.4)
        spark = np.clip(1.5 - 1.5 * gap / size, 0, 1).max(axis=1) * np.exp(-t / 1.1)
        rgb[i] += spark[:, None] * oil + (0.5 * spark * np.exp(-t / 0.4))[:, None] * c["deck"]
        rise = st["leap"] * 1.5 * t - 0.62 * t * t  # a few bounce up the posts
        hop = np.abs(base[:, None] - rise[leg]) < 0.05
        rgb[post] += (hop.any(axis=1) * (base > 0.3) * np.exp(-t / 1.2))[:, None] * oil
