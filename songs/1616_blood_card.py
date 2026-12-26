"""A blood group card. Eight discs of dark red sit in the eight corners, between cold white strips of card. On each
beat a clear bead runs in from three sides and lands in the next disc. Smooth, smooth, smooth, then one curdles: it
breaks into clots that crawl apart, and a steel line strikes it out. The further the testing goes, the more of them turn.

The drop flips the card to its opposite. White goes black, red goes cyan, and the clots seethe out of the corners along
the frame: each kick bursts the ones that react this time and clenches the others, the growling bass swells every clot,
and the strike is now blood red, slashing across the whole card at a new angle on each snare. Every eight bars a new
card is dealt and it never matches the last: corners in two camps, clots streaming from side to side, or a black disc
pressed into a curdled frame. In a breakdown the white card comes back and tests one drop at a time.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "02. Black Sun Empire - B'Negative (Phace & Misanthrop Remix)", "artist": "", "bpm": 170.0, "seconds": 279}
SWATCHES = {"blood": "#b00018", "card": "#c4dcff", "bead": "#ffffff", "steel": "#7f9cc8",
            "anti": "#00e0ff", "deep": "#0070b8", "slash": "#ff1030"}
ROW = (3, 7, 1, 5, 2, 6, 0, 4)  # the order they're tested in: the four in front first, like reading a card


def _clots(rng):
    """For each of the 24 half edges, blobs along its length: 0 to 1, every level equally common."""
    noise = np.fft.rfft(rng.standard_normal((24, 256)), axis=1)
    tex = np.fft.irfft(noise * np.exp(-np.square(np.arange(129) / 15.0)), axis=1)
    return (np.argsort(np.argsort(tex, axis=1), axis=1) / 256).astype(np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    r = at.gaps.min(axis=1) * 2.6  # metres from the middle of the nearest disc
    outer = (np.abs(cube.xyz) > 1.24).sum(axis=1) >= 2
    seat = np.argsort(np.array(ROW))[at.near]  # which place in the row each light belongs to
    half = at.edge * 2 + (cube.xyz[np.arange(cube.n), np.abs(cube.xyz).argmin(axis=1)] > 0)
    return {"hero": Hero("bass", 45, 240), "score": Score(), "r": r.astype(np.float32), "seat": seat, "half": half,
            "back": np.where(z > 0.85, 0.0, 0.24).astype(np.float32),
            "strip": outer & ~at.corner & (r > 0.62), "tex": _clots(cube.rng), "rough": (at.lane * 9).astype(np.float32),
            "front": np.where(z > 0.85, 1.0, 0.62).astype(np.float32), "xyz": cube.xyz.astype(np.float32),
            "rng": cube.rng, "camp": np.array([1, 0, 0, 1, 0, 1, 1, 0]), "bad": np.zeros(8), "bead": 9.0, "who": 0,
            "count": 0, "neg": 0.0, "act": 0, "bar": -1, "burst": 0.0, "clench": 0.0, "crawl": 0.0, "cut": 9.0,
            "angle": 0.5, "shift": 0.0, "struck": np.full(8, 9.0), "hole": np.array([-1.1, 1.1]), "to": 0, "flip": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, r, seat = st["hero"], st["r"], st["seat"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(neg=0.0, count=0, bad=np.zeros(8), bead=9.0, cut=9.0, bar=-1, flip=0)

    # --- which side of the card is up ---
    here = f.track.phrase if f.track else None
    past = s.opened > 72 or s.opened > 12 and here and here.kind in ("verse", "bridge", "chorus")  # mixed in late
    turned_over = (s.drops > 0 or past) and (s.drive > 0.5 or s.since < 16) and alive > 0.2
    if s.drop or turned_over and st["neg"] < 0.05 and st["flip"] == 0:
        st["flip"], st["bar"], st["neg"], st["burst"] = 1, ear.beats, 1.0, 1.4
    if not turned_over and st["neg"] < 0.05:
        if st["flip"]:
            st["count"], st["bad"] = 0, np.zeros(8)
        st["flip"] = 0
    st["neg"] += ((1.0 if turned_over else 0.0) - st["neg"]) * (1 - np.exp(-beats / (0.1 if turned_over else 1.2)))
    neg = st["neg"]

    st["bead"] += beats
    st["cut"] += beats
    st["struck"] += beats
    st["burst"] *= np.exp(-beats / 0.75)
    st["clench"] *= np.exp(-beats / 0.6)

    if neg < 0.98:  # ---------------------------------------------------- the card
        pos = 1 - neg
        hold = float(np.clip(s.togo / 10, 0.12, 1))  # the light is taken away before the flip
        pace = 1 if s.drive > 0.5 else 2
        if ear.beat and ear.beats % pace == 0:
            st["who"], st["bead"] = st["count"] % 8, 0.0
            st["count"] += 1
            if st["who"] == 0 and st["count"] > 8:
                st["bad"][:] = 0
            wrong = (3, 6) if st["count"] <= 16 else (1, 3, 4, 6) if st["count"] <= 32 else (0, 1, 3, 4, 6, 7)
            if st["who"] in wrong:
                st["bad"][st["who"]] = 0.02
                st["struck"][st["who"]] = -0.9
        st["bad"] = np.where(st["bad"] > 0, np.minimum(1, st["bad"] + beats / 5), 0)
        bad = st["bad"][seat]
        apart = 1 + 1.35 * bad
        curd = st["tex"][st["half"], ((r / apart * 88 + st["rough"]).astype(int)) % 256]
        disc = r < (0.50 - st["back"]) * apart
        disc &= (bad < 0.05) | (curd > 0.32 + 0.22 * bad)
        fresh = np.exp(-max(0.0, st["bead"] - 0.9) / 1.0) * (seat == st["who"]) * (st["bead"] > 0.9)
        rgb += c["blood"] * (disc * (0.42 + 0.58 * fresh + 0.30 * h.level) * pos * alive * (0.35 + 0.65 * hold))[:, None]
        card = st["strip"] & (r > 0.62 + 0.75 * (1 - hold)) & (~disc)
        rgb += c["card"] * (card * st["front"] * (0.24 + 0.22 * ear.thump * s.drive) * pos * alive * hold)[:, None]
        run = 1.32 * (1 - min(1.0, st["bead"] / 0.9))
        if st["bead"] < 1.0:
            drop = np.clip(1.6 - np.abs(r - run) / 0.11, 0, 1) * (seat == st["who"])
            rgb += c["bead"] * (drop * pos * alive * s.hero_light)[:, None]
        now = st["struck"][seat]  # the steel line, ruled straight through the bad one
        level = np.abs(st["xyz"][:, 1])
        ruled = (bad > 0) & (np.abs(level - 1.12 + 0.35 * (np.abs(st["xyz"][:, 0]) - 1.15)) < 0.055) & (now > 0)
        rgb[ruled] = c["steel"] * (pos * alive * hold * (0.8 + 0.2 * np.exp(-now[ruled])))[:, None]

    if neg > 0.02:  # ---------------------------------------------------- its opposite
        part = (ear.beats - st["bar"]) // 32
        if part != st["act"]:
            st["act"] = part
            old = st["camp"]
            while abs(int((st["camp"] == old).sum()) - 4) > 1:  # no two cards match, and the front never agrees
                st["camp"] = st["rng"].permutation([0, 1, 0, 1, 0, 1, 0, 1])
                if st["camp"][:4].sum() != 2:
                    st["camp"] = old
        kind = part % 3
        if ear.kick:
            st["burst"] = 1.0
        if ear.beat:
            st["clench"] = 1.0
            st["to"] = (st["to"] + (1 if ear.beats % 4 else 2)) % 4
        if ear.snap and st["cut"] > 0.8:
            st["cut"], st["angle"] = 0.0, st["rng"].uniform(0.35, 1.0) * (-1 if st["angle"] > 0 else 1)
            st["shift"] = st["rng"].uniform(-0.45, 0.45)
        st["crawl"] += beats * (0.10 + 0.55 * h.level)
        size = 0.73 - 0.24 * h.level + st["back"]  # thinner behind, so the front reads
        burst = st["burst"]
        if kind == 1:  # streaming from side to side
            p = st["xyz"][:, 0] * (1 if part % 2 else -1)
            line = p * 60 + st["rough"] - 46 * st["crawl"]
            curd = st["tex"][st["seat"] // 2 * 5, line.astype(int) % 256]
            band = np.abs((p + 1.35) / 2.7 - (ear.beats % 4 + min(1.0, f.audio.beat * 3)) / 4) < 0.24
            lit = curd > size + 0.18 - 0.30 * band
            tone = np.where(band, 1.0, 0.42)
        else:
            react = st["camp"][seat] == 1
            apart = np.where(react, 1.0 + 1.0 * burst + 0.35 * h.level, 1.0)
            curd = st["tex"][st["half"], ((r / apart * 88 + st["rough"] - 12 * st["crawl"]).astype(int)) % 256]
            if kind == 0:  # two camps: half burst, half clench smooth
                smooth = r < 0.30 + 0.30 * (1 - st["clench"]) - 0.5 * st["back"]
                lit = np.where(react, (r < 0.62 * apart) & (curd > size - 0.14), smooth)
                tone = np.where(react, 0.62 + 0.38 * burst, 0.45 + 0.4 * st["clench"])
            else:  # a black disc pressed into a curdled frame, hopping round the front
                goal = np.array([(-1.1, 1.1), (1.1, 1.1), (1.1, -1.1), (-1.1, -1.1)][st["to"]])
                st["hole"] = st["hole"] + (goal - st["hole"]) * (1 - np.exp(-beats / 0.14))
                gap = np.hypot(st["xyz"][:, 0] - st["hole"][0], st["xyz"][:, 1] - st["hole"][1])
                wide = 0.95 + 0.35 * burst
                rim = np.abs(gap - wide) < 0.10
                lit = rim | (gap > wide) & (curd > size - 0.02)
                tone = np.where(rim, 1.0, 0.45 + 0.35 * burst)
        k = np.flatnonzero(lit)
        hot = np.clip(tone[k] * (0.55 + 0.6 * h.level), 0, 1)[:, None]
        tint = c["deep"] * (1 - hot) + c["anti"] * hot
        rgb[k] += tint * (tone[k] * st["front"][k] * neg * alive * (0.75 + 0.25 * h.level))[:, None]
        if st["cut"] < 1.1:  # the strike, drawn across in a quarter of a beat, then gone
            q = turned(st["xyz"], roll=st["angle"], at=(0.0, st["shift"], 0.0))
            drawn = q[:, 0] < -1.9 + 3.8 * min(1.0, st["cut"] / 0.25)
            rule = (np.abs(q[:, 1]) < 0.17) & drawn
            fade = np.clip(1.6 - 1.5 * st["cut"], 0, 1)
            rgb[rule] = rgb[rule] * (1 - fade * neg) + c["slash"] * (fade * neg * alive)
    rgb *= s.light
