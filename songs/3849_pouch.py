"""A pelican fishing in the dark. A long pale-yellow beak hangs from one top corner over ink-blue water where small
silver fish flick about. It tips, plunges down the post and swings back up along the roof with its pouch of pink skin
sagging lower, the catch still wriggling as silver bumps inside; the skin bulges with the bass, and every fourth
catch is swallowed.

Breakdown: the beak rests, the water is nearly black and only the fish show. Drop: the beak opens to a full right
angle and scoops up the water itself: the blue floor is lifted out whole, rocking, and drains off in four long
streams, one down each post. Second drop: a second pelican in the opposite corner; they fish in turn, and the water
between them is tugged from side to side like a sheet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Pelican", "artist": "Rohaan", "bpm": 140.0, "seconds": 154}
SWATCHES = {"beak": "#ffe45e", "skin": "#ff3f78", "ink": "#0a2cff", "foam": "#8fd0ff", "fish": "#e6f2ff"}
FISH = 9


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    birds = []
    for sx, sz in ((-1, 1), (1, -1)):
        out = 1 - x * sx
        birds.append({"out": out, "down": 1 - y, "off": np.abs(z - sz), "back": 1 - z * sz,
                      "lid": 0.0, "jaw": 0.0, "sag": 0.0, "dive": 99.0, "catch": 0, "gulp": 99.0, "home": (sx, sz)})
    return {"hero": Hero("stab", 330, 1100), "score": Score(), "at": at, "x": x, "y": y, "z": z, "birds": birds,
            "round": at.around.astype(np.float32), "floor": np.flatnonzero(y < -0.7), "post": (np.abs(x) > 0.7) & (np.abs(z) > 0.7),
            "lane": at.lane.astype(np.float32), "rng": cube.rng, "swim": np.arange(FISH) / FISH, "goal": np.arange(FISH) / FISH, "fright": 0.0,
            "scoop": 99.0, "flow": 0.0, "beat": 0, "turn": 0, "rock": 0.0, "bumps": np.array([0.2, 0.5, 0.8]),
            "nudge": np.array([0.2, 0.5, 0.8]), "splash": np.full(2, 99.0)}


def bill(b, angle, length=2.0):
    """How much of each light is covered by a tapering bill hanging at this angle: 0 along the roof, 1 straight down."""
    a = angle * np.pi / 2
    ca, sa = np.cos(a), np.sin(a)
    along = b["out"] * ca + b["down"] * sa
    aside = np.maximum(np.abs(b["down"] * ca - b["out"] * sa), b["off"])
    return np.clip((0.37 - 0.12 * along - aside) / 0.02, 0, 1) * (along < length) * (along > -0.2)


def render(f, rgb):
    st, c = f.state, f.colour
    x, y, z = st["x"], st["y"], st["z"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["scoop"] = 99.0
        st["splash"][:] = 99.0
        for b in st["birds"]:
            b.update(sag=0.0, dive=99.0, gulp=99.0, catch=0)
    alive = min(1.0, 3 * f.energy)
    far = (f.track.progress if f.track else None) or 0
    two = s.drops >= 2 or s.drops > 0 and far > 0.4
    full = s.storm > 0.4
    flock = st["birds"][:2 if two else 1]

    # --- when it fishes
    if s.drop:
        st["scoop"], st["beat"] = 0.0, 0
        for b in flock:
            b.update(sag=0.0, dive=99.0, gulp=99.0, catch=0)
    st["scoop"] += beats
    scooping = st["scoop"] < 10
    if ear.beat:
        st["beat"] += 1
        n = st["beat"]
        if full and n % 32 == 0 and s.since > 20:
            st["scoop"], scooping = 0.0, True
        if not scooping and alive > 0.3 and (s.drive > 0.4 or n % 16 == 0):
            every = 2 if two else 4 if full or s.opened >= 32 else 8
            if n % every == 0:
                st["turn"] += 1
                b = flock[st["turn"] % len(flock)]
                b["dive"] = 0.0
                b["catch"] += 1
    if h.note:
        st["fright"] = 1.0
        st["goal"] = st["goal"] + st["rng"].uniform(-0.13, 0.13, FISH)
        st["nudge"] = st["rng"].random(3)
    st["fright"] *= np.exp(-beats / 0.5)
    st["swim"] += (st["goal"] - st["swim"]) * (1 - np.exp(-beats / 0.15))
    st["goal"] = st["goal"] + beats * 0.004 * np.where(np.arange(FISH) % 2, 1, -1)
    st["bumps"] += (st["nudge"] - st["bumps"]) * (1 - np.exp(-beats / 0.12))
    st["flow"] = (st["flow"] + beats * 0.5) % 1.0
    st["rock"] += beats / (4 if two else 8)

    # --- the water: ink, with a few crests sliding round it, and the hole where the beak went in
    go = st["floor"]
    a = st["round"][go]
    here = np.clip(st["scoop"] / 6 - 0.7, 0, 1) if scooping else 1.0  # none left just after a scoop
    crest = np.sin(TAU * (5 * a + st["rock"] * 0.5)) + 0.7 * np.sin(TAU * (3 * a - st["rock"] * 0.35))
    sea = 0.08 + 0.55 * (crest > 1.3) * (0.4 + 0.6 * s.drive)
    rgb[go] += (sea * here)[:, None] * c["ink"] * alive
    st["splash"] += beats
    for k, b in enumerate(st["birds"]):
        q = st["splash"][k]
        if q < 2:
            sx, sz = b["home"]
            reach = np.abs(x - sx) + np.abs(z - sz)
            ring = (np.abs(reach - 0.3 - 1.5 * q) < 0.10) & (y < -0.7)
            spray = (np.maximum(np.abs(x - sx), np.abs(z - sz)) < 0.3) & (np.abs(y + 1 - 1.1 * np.sin(np.pi * min(1, q / 1.2))) < 0.07) & (q < 1.2)
            rgb += ((ring + spray) * (1 - q / 2))[:, None] * c["foam"] * alive

    # --- the scoop: the floor comes up whole and drains down the posts
    if scooping:
        q = st["scoop"]
        up = min(1.0, q / 2.5)
        high = -0.95 + 1.55 * up * up * (3 - 2 * up)
        swing = (0.45 if two else 0.16) * np.sin(np.pi * q * (0.5 if two else 0.25)) * min(1, q)
        top = high + swing * x + 0.4 * swing * z
        thick = 0.62 * np.clip(1 - (q - 2) / 7, 0, 1)
        sheet = (y < top) & (y > top - thick)
        lip = sheet & (y > top - 0.07)
        rgb += (sheet * (0.62 + 0.25 * ear.rumble))[:, None] * c["ink"] * alive + (lip * 0.8)[:, None] * c["foam"] * alive
        if q > 0.8:
            stream = st["post"] & (y < top - thick) & (((y + 1) * 1.6 + 2 * st["flow"] + st["lane"] * 0.6) % 1.0 < 0.42)
            rgb += (stream * 0.8 * np.clip((10 - q) / 3, 0, 1))[:, None] * (0.6 * c["ink"] + 0.4 * c["foam"]) * alive

    # --- the pelicans
    skin = np.zeros(len(y), np.float32)
    shell = np.zeros(len(y), np.float32)
    bump = np.zeros(len(y), np.float32)
    for k, b in enumerate(flock):
        was = b["dive"]
        b["dive"] += beats
        b["gulp"] += beats
        q = b["dive"]
        if scooping:
            lid, jaw, sag = 0.0, 1.0 if st["scoop"] < 4 else max(0.0, 1 - (st["scoop"] - 4) / 1.5), 0.0
            if st["scoop"] > 6:
                sag = 1.25
        elif q < 1.0:  # in it goes, and stays under for most of a beat
            lid = jaw = 1.0
            sag = 0.0
            if was < 0.12 <= q:
                st["splash"][k] = 0.0
        else:
            lid = jaw = 0.0
            if b["catch"] >= 4 and q > 2.0:  # swallowed
                b["catch"], b["gulp"] = 0, 0.0
            sag = 0.30 + 0.36 * b["catch"]
        quick = 1 - np.exp(-beats / 0.10)
        b["lid"] += (lid - b["lid"]) * quick
        b["jaw"] += (jaw - b["jaw"]) * quick
        b["sag"] += (sag - b["sag"]) * (1 - np.exp(-beats / (0.35 if sag > b["sag"] else 0.12)))
        shell = np.maximum(shell, bill(b, b["lid"]))
        if b["jaw"] - b["lid"] > 0.03:
            shell = np.maximum(shell, bill(b, b["jaw"]))
        if b["lid"] < 0.2 and b["sag"] > 0.05:
            low = b["sag"] * (1 + 0.22 * ear.rumble + 0.04 * np.sin(TAU * s.since))
            shape = np.clip(1 - 0.22 * b["out"] ** 2, 0.12, 1) * np.clip(1 - b["back"] / 1.3, 0, 1) ** 0.5
            depth = b["down"] / np.maximum(low * shape, 1e-3)
            bag = (depth < 1) & (b["back"] < 1.3)
            hem = bag & (depth > 0.86)
            skin = np.maximum(skin, bag * (0.10 + 0.24 * st["post"]) + hem * 0.6)
            for p in st["bumps"][:max(1, min(3, b["catch"]))]:
                bump = np.maximum(bump, bag * st["post"] * (np.abs(b["down"] - np.maximum(0.4, low * (0.3 + 0.6 * p))) < 0.06))
        if b["gulp"] < 1.2:  # a lump runs back along the beak
            shell = shell * (1 - 0.85 * (np.abs(b["out"] - 1.8 * (1 - b["gulp"] / 1.2)) < 0.18) * (b["off"] < 0.25))
    skin = skin * (1 - shell) * (1 - bump)
    rgb *= (1 - np.maximum(shell, (skin > 0) * 0.85))[:, None]
    rgb += skin[:, None] * c["skin"] * (0.9 * alive)
    rgb += (shell * (0.62 + 0.38 * min(1.0, ear.thump + 0.3 * s.drive)))[:, None] * c["beak"] * alive
    rgb *= s.light

    # --- the hero: silver fish, in the water and in the bag
    glare = (0.35 + 0.65 * st["fright"]) * s.hero_light * alive
    rgb += (bump * glare)[:, None] * c["fish"]
    if here > 0.3:
        gap = np.abs((a[:, None] - st["swim"][None].astype(np.float32) + 0.5) % 1.0 - 0.5).min(axis=1)
        rgb[go] += ((gap < 0.007 + 0.006 * st["fright"]) * glare * here)[:, None] * c["fish"]
        if st["fright"] > 0.3 and not scooping:  # one leaps clear of it, up a post
            q = 1 - st["fright"]
            px, pz = ((1, 1), (1, -1), (-1, -1), (1, 1))[int(st["nudge"][0] * 4) % 4]
            jump = (np.maximum(np.abs(x - px), np.abs(z - pz)) < 0.25) & (np.abs(y + 0.9 - 0.9 * np.sin(np.pi * q / 0.7)) < 0.06)
            rgb += (jump * glare)[:, None] * c["fish"]
    np.minimum(rgb, 1.0, out=rgb)
