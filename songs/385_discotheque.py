"""The cloakroom of a disco. Dark coats hang from the top rail on white hooks, and all you see of the
party is the magenta light leaking between them: thin slits that lean and slide as the coats sway.
Kicks from next door push the slits wider, a snare shoves the whole row, and when the voice comes in
one coat falls open and shows its gold lining.

When the record drops the coats jump off the rail and dance in couples with nobody inside: long
magenta and violet coats with bright collars and hems, dark cloth and white buttons. Partners change
places on the snare, leap on the kick and flash their lining with the voice, over a floor of lit
tiles. Every eight bars there's another dance. When the weight goes they hang themselves up again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Discotheque", "artist": "Culture Shock", "bpm": 174, "seconds": 269}
SWATCHES = {"party": "#ff0f7b", "violet": "#5a2cff", "lining": "#ffb810", "hook": "#fff0e6"}
COATS = 5
PITCH = 2.7 / COATS


def loop(a, y):
    """Once round a face, 0 to 8, two for each side: up the left, along the top, down, and back."""
    u, v = (a + 1.35) / 1.35, (y + 1.35) / 1.35
    post = np.abs(a) > np.abs(y)
    return np.where(post, np.where(a < 0, v, 6 - v), np.where(y > 0, 2 + u, 8 - u)).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 0.95
    row = np.where(front | (z < -0.95), x, z)  # along the clothes rail
    dim = np.where(front, 1.0, np.where(z < -0.95, 0.0, 0.4)).astype(np.float32)
    fi, si = np.flatnonzero(front), np.flatnonzero(~front & (z > -0.95))
    # The sides show one couple each, over their rails
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "y": y, "row": row, "dim": dim, "front": front,
            "fi": fi, "si": si, "fp": loop(x[fi], y[fi]), "sp": loop(-z[si], y[si]),
            "hook": front & (y > 1.2), "tile": np.flatnonzero(front & (y < -0.95)), "tx": x[front & (y < -0.95)],
            "ty": y[front & (y < -0.95)], "far": (1.3 - y) / 2.6,
            "sway": np.zeros(COATS), "push": np.zeros(COATS), "slow": 0.0, "open": 2, "party": 0.0, "shove": 1,
            "level": 0.0, "peak": 0.62, "dance": False, "danced": 999.0, "out": 0.0, "turn": 0.0, "turn_to": 0.0,
            "walk": 0.0, "walk_to": 0.0, "leap": 0.0, "clap": 0.0, "gap": 1.0, "step": 0, "who": 1}


def coat(p, middle, long, leap, lining, flap):
    """One empty coat, laid along the loop: (rim, cloth, lining, buttons), each 0 or 1."""
    q = (p - middle + 4) % 8 - 4
    a = np.abs(q)
    rim = (a > long - 0.13) & (a < long) | (np.abs(a - long - 0.20 - 0.14 * flap) < 0.05)  # collar, hem and cuffs
    cloth = a <= long - 0.13
    gold = cloth & (a < (long - 0.13) * lining)
    button = cloth & ((q * 4.0) % 1.0 < 0.24)
    return rim, cloth, gold, button


def render(f, rgb):
    st, c = f.state, f.colour
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear = s.ear
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(level=0.0, dance=False, danced=999.0, out=0.0)
        st["sway"][:] = st["push"][:] = 0
    alive = min(1.0, 3 * f.energy)

    # --- on the rail or on the floor? The loud half of the song is the dance ----------------
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.6 * f.energy
    st["level"] += (loud - st["level"]) * (1 - np.exp(-beats / 2.0))
    st["peak"] = max(0.62, st["level"], st["peak"] * np.exp(-beats / 900))
    st["danced"] += beats
    was = st["dance"]
    if s.drop or not was and st["level"] > 0.80 * st["peak"] and ear.rumble > 0.4:
        st["dance"] = True
    elif was and st["danced"] > 16 and st["level"] < 0.66 * st["peak"] and s.storm < 0.6:
        st["dance"] = False
    if s.drop or st["dance"] and not was:
        st.update(danced=0.0, step=0, leap=1.0, clap=1.0)
    st["out"] += (st["dance"] - st["out"]) * (1 - np.exp(-beats / (0.12 if st["dance"] else 1.5)))
    out = st["out"] if st["out"] > 0.02 else 0.0
    dance = int(st["danced"] // 32) % 4

    # --- what the drums do ---------------------------------------------------------------
    if hero.note:
        st["open"] = 1 + st["open"] % 3
        st["who"] = -st["who"]  # and whose lining shows in the dance
    if ear.kick:
        st["party"] = st["leap"] = 1.0
        st["push"] += 0.35 * st["shove"] * np.where(np.arange(COATS) % 2, 1, -1)
    if ear.snap:
        st["clap"] = 1.0
        st["shove"] = -st["shove"]
        st["push"] += 1.5 * st["shove"]
        st["step"] += 1
        st["turn_to"] += 1.0  # partners change places
        if dance != 2:
            st["walk_to"] += (1.0, -1.0, 0.0, 2.0)[dance] * (1 if dance != 0 or st["step"] % 4 < 2 else -1)
    if ear.beat and dance == 1:
        st["turn_to"] += 1.0
    for name, slow in (("party", 0.5), ("leap", 0.55), ("clap", 0.7)):
        st[name] *= np.exp(-beats / slow)
    st["slow"] += beats / 8
    step = min(beats, 0.25)
    st["push"] += (-1.6 * st["sway"] - 0.35 * st["push"]) * step
    st["sway"] += st["push"] * step
    glide = 1 - np.exp(-beats / 0.22)
    st["turn"] += (st["turn_to"] - st["turn"]) * glide
    st["walk"] += (st["walk_to"] - st["walk"]) * glide
    st["gap"] += ((1.0, 1.0, 2.0, 1.35)[dance] - st["gap"]) * (1 - np.exp(-beats / 1.0))

    # --- the cloakroom ---------------------------------------------------------------------
    if out < 0.98:
        y, row, far = st["y"], st["row"], st["far"]
        which = np.clip(((row + 1.35) / PITCH).astype(int), 0, COATS - 1)
        idle = 0.10 * np.sin(2 * np.pi * st["slow"] + 1.9 * np.arange(COATS))
        lean = np.clip(idle + 0.22 * st["sway"], -0.36, 0.36).astype(np.float32)
        # A slit is what's left between the edges of two neighbours, each leaning its own way
        edges = np.arange(COATS + 1) * PITCH - 1.35
        left = np.concatenate(([lean[0]], lean))
        right = np.concatenate((lean, [lean[-1]]))
        wide = 0.075 + 0.11 * st["party"] * s.drive + 0.04 * ear.voice
        slit = np.zeros(len(y), bool)
        for e, l, r in zip(edges, left, right):
            lo, hi = np.minimum(l, r) * far, np.maximum(l, r) * far
            slit |= (row > e + lo - wide) & (row < e + hi + wide)
        glow = slit * st["dim"] * (0.5 + 0.5 * max(st["party"], 0.6 * st["clap"])) * (0.55 + 0.45 * np.clip(y + 0.6, 0, 1))
        shut = 1 - out
        rgb += c["party"][None] * (glow * shut)[:, None]
        # The voice opens a coat, hanging at its own angle
        mid = (st["open"] + 0.5) * PITCH - 1.35 + lean[st["open"]] * far
        shown = (np.abs(row - mid) < 0.17) & st["front"] & (hero.shine > 0.05)
        rgb += c["lining"][None] * (shown * hero.shine * (0.55 + 0.45 * hero.level) * shut * s.hero_light)[:, None]
        hook = st["hook"] & (np.abs((row + 1.35) / PITCH - which - 0.5) < 0.10)
        rgb += c["hook"][None] * (hook * 0.85 * shut)[:, None]

    # --- the dance ---------------------------------------------------------------------------
    if out:
        lining = float(np.clip(1.15 * hero.shine * (0.4 + 0.6 * hero.level), 0, 0.8))
        long = 0.56 + 0.20 * st["leap"]
        flap = max(st["clap"], 0.5 * st["leap"])
        swing = np.cos(np.pi * st["turn"]) * st["gap"]
        cloth_glow = 0.26 + 0.30 * st["leap"]
        for idx, p, homes, dim in ((st["fi"], st["fp"], (1.0, 5.0), 1.0), (st["si"], st["sp"], (3.0,), 0.36)):
            light = np.zeros((len(idx), 3), np.float32)
            seen = np.zeros(len(idx), np.float32)
            for k, home in enumerate(homes):
                for who, tone in ((1, c["party"]), (-1, c["violet"])):
                    middle = home + st["walk"] + who * swing * (1 if k == 0 else -1)
                    rim, cloth, gold, button = coat(p, middle, long, st["leap"], lining * (who == st["who"]), flap)
                    light += tone[None] * (cloth * cloth_glow + rim)[:, None]
                    if dim == 1.0:
                        light += c["hook"][None] * ((button & ~gold) * 0.75 + rim * 0.22)[:, None]
                        light[gold] *= 0.2
                        light += c["lining"][None] * (gold * (0.35 + 0.65 * lining) * s.hero_light)[:, None]
                    seen += cloth
            light[seen > 1] *= 1.5  # where two coats brush past each other
            rgb[idx] += light * (dim * out)
        # Lit tiles under them, the other half on each beat
        odd = (((st["tx"] + 1.35) / 0.45).astype(int) + (st["ty"] > -1.14) + ear.beats) % 2 == 0
        tile = st["tile"]
        free = 1 - np.clip(rgb[tile].max(axis=1) * 3, 0, 1)
        rgb[tile] += c["violet"][None] * (odd * free * (0.35 + 0.35 * st["party"]) * out)[:, None]
        # The rail they left, swinging and empty, with the whole party behind it
        bare = np.exp(-st["danced"] / 3.0) * out
        if bare > 0.02:
            rgb += c["party"][None] * ((st["y"] > 0.95) * st["dim"] * bare)[:, None]
    rgb *= alive * s.light
