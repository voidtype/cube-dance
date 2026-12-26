"""Perth's boat with the secret under its skirt, the summer of 1983. A white hull hangs along the top of
the front, and a long dull green cloth hangs down the posts below it. While it's hidden only the hem
stirs: each kick lifts it on a sliver of gold, and a rival's cobalt mark stays one length ahead of the
gold one along the bottom. The drop lets the cloth fall, and a great blue keel with two spread wings
swings down from the hull like a pendulum, across the bottom rail and up the front posts. Then the boat
heels with the sea slopping up one side, and the wings beat open. With each drop gold gains on the rival."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "159678_1983_Eric_Prydz_Remix", "artist": "", "bpm": 126, "seconds": 720}
SWATCHES = {"hull": "#f2f0e6", "keel": "#1457ff", "cloth": "#4a8a2c", "gold": "#ffb400", "rival": "#3a22e0"}


def setup(cube):
    at = Place(cube)
    front = at.z > 0.6
    low = np.flatnonzero(front & (at.y < -0.74))
    return {"hero": Hero("lead"), "score": Score(), "at": at, "front": front,
            "swing": np.arctan2(at.x, 1.05 - at.y).astype(np.float32),   # angle seen from the middle of the hull
            "side": np.flatnonzero(at.post | (at.corner & (at.y < 0))),
            "top": np.flatnonzero(at.y > 0.74), "low": low,
            "cell": (np.floor((at.y + 1) * 14) + 29 * at.quarter).astype(int) % 128,
            "depth": np.where(front, 1.0, 0.5).astype(np.float32),
            "slow": 0.0, "full": 0.225, "hits": 0.0, "quiet": 0.0, "since": 999.0, "launch": 0,
            "clock": 0.0, "phase": 0.0, "race": 0.0, "cover": 1.0, "splash": np.zeros(128, np.float32),
            "heel": 0.0, "way": 1,
            "mid": 0.0, "base": 0.0, "alive": 0.0, "out": False, "big": 0.0, "due": 0.0, "pulse": 0.0}


def weight(st, f):
    """How much of the song's full low end is there now, 0 to 1. Not levelled, so a verse reads lower."""
    wave = f.audio.wave
    now = 0.0
    if wave is not None and len(wave) >= 32:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        now = float(np.sqrt(np.square((total[12:] - total[:-12]) / 12).mean()))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-f.dt / 0.5))
    st["mid"] += (now - st["mid"]) * (1 - np.exp(-f.dt / 2.5))
    st["base"] += (now - st["base"]) * (1 - np.exp(-f.dt / 6))
    st["full"] = max(st["slow"], st["full"] * np.exp(-f.dt / 600), 0.225)
    return st["slow"] / st["full"]


def over(rgb, amount, tint, which=None):
    k = np.flatnonzero(amount > 0.01)
    a = np.clip(amount[k], 0, 1)[:, None]
    k = k if which is None else which[k]
    rgb[k] = rgb[k] * (1 - a) + a * tint


def render(f, rgb):
    st = f.state
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    hull, keel, cloth, gold, rival = (f.colour[k] for k in ("hull", "keel", "cloth", "gold", "rival"))
    if f.discontinuity:
        st.update(slow=0.0, hits=0.0, quiet=0.0, since=999.0, cover=1.0, mid=0.0, base=0.0, alive=0.0, out=False, big=0.0)
        st["splash"][:] = 0
    w = weight(st, f)
    st["alive"] += beats
    jump = w > 0.80 and st["slow"] > 1.45 * st["base"] and st["alive"] > 16   # the weight all came at once
    st["big"] += (float(st["out"]) - st["big"]) * (1 - np.exp(-beats / 0.8))
    big = st["big"]
    st["hits"] = st["hits"] * np.exp(-beats / 4) + 0.6 * ear.kick + 0.6 * ear.snap
    busy = max(big, 0.8 * float(np.clip(st["hits"] / 2.0 - 0.25, 0, 1)))
    st["since"] = min(999.0, st["since"] + beats)
    hit = ear.beat or ear.kick
    st["pulse"] = 1.0 if hit else st["pulse"] * np.exp(-beats / 0.34)
    st["due"] = st["due"] + beats if jump else 0.0      # lands on a beat, or after one if none is heard
    if (jump and (hit or st["due"] > 1) or s.drop and w > 0.7) and not st["out"] and st["since"] > 16:
        st["since"], st["quiet"], st["launch"] = 0.0, 0.0, st["launch"] + 1
        st["phase"], st["out"] = 0.0, True
    elif st["out"] and st["since"] > 14 and st["mid"] < 0.60 * st["full"]:
        st["out"] = False
    elif st["alive"] > 16 and st["mid"] > 0.80 * st["full"]:
        st["out"] = True                # joined in the middle of it
        st["launch"] = max(1, st["launch"])
    st["quiet"] = st["quiet"] + beats if w < 0.62 else st["quiet"] * np.exp(-beats / 6)
    since = st["since"]
    bare = st["out"]
    st["clock"] += beats * (0.25 + 0.75 * busy)
    thump = st["pulse"] * busy
    calm = float(np.clip(st["quiet"] / 80, 0, 1)) * (1 - busy)     # a long hush sinks towards the dark

    # The cloth: gone in two beats, hauled back up over eight
    st["cover"] = max(0.0, 1 - (since / 2) ** 2) if bare else min(1.0, st["cover"] + beats / 8)
    if st["cover"] > 0.02:
        k = st["side"]
        y = at.y[k]
        upper = -1.15 + 2.15 * st["cover"]
        fold = np.sin(at.around[k] * TAU * 3 + st["clock"] * TAU / 8)
        hem = min(-0.42, upper - 0.1) + 0.24 * fold + 0.36 * thump
        body = (y < upper) & (y > hem)
        weave = 0.42 + 0.33 * np.sin(y * 11 + 2.5 * fold + st["clock"] * 1.6)
        over(rgb, body * weave * st["depth"][k] * (0.55 + 0.45 * busy) * (1 - 0.6 * calm), cloth, k)
        sliver = np.clip((hem - y) * 40, 0, 1) * np.clip((y - hem + 0.13 + 0.22 * thump) * 40, 0, 1)
        over(rgb, sliver * (0.45 + 0.55 * max(thump, h.level)) * st["depth"][k], gold, k)

    if not bare:
        # The race along the bottom: the rival one length ahead, a bit less after every drop
        st["race"] = (st["race"] + beats * (0.10 + 0.22 * busy)) % 2.9
        lead = 0.95 - 0.28 * st["launch"]
        x = at.x[st["low"]]
        for place, tint in ((st["race"] - 1.6 + lead, rival), (st["race"] - 1.6, gold)):
            gap = (place - x) % 2.9
            over(rgb, np.clip((0.62 - gap) * 30, 0, 1) * (1 - gap) * (0.7 + 0.3 * busy), tint, st["low"])
    else:
        act = 0 if since < 32 else (int(since // 32) + st["launch"] - 1) % 3
        st["phase"] += beats
        if act == 0:                   # the winged keel swings: a white fin, a gap, a wing each side
            aim = (0.82 + 0.6 * np.exp(-min(since, 20) / 0.8)) * np.cos(st["phase"] * TAU / 8)
            for way, back in ((1, False), (-1, True)):
                a = np.abs(st["swing"] - way * aim)
                a = np.where((st["front"] != back) & (at.y < 0.80), a, 9.0)
                dim = 0.5 if back else 1.0
                wing = np.clip((0.50 + 0.14 * thump - a) * 40, 0, 1) * np.clip((a - 0.13) * 40, 0, 1)
                over(rgb, wing * dim * (0.75 + 0.25 * thump), keel)
                tip = np.clip((0.05 - np.abs(a - 0.47 - 0.14 * thump)) * 40, 0, 1)
                over(rgb, np.maximum(np.clip((0.08 - a) * 40, 0, 1), tip) * dim, hull)
        elif act == 1:                 # heeling hard over, the sea up one side, thrown across each bar
            if ear.beat and int(st["phase"]) % 4 == 0:
                st["way"] = -st["way"]
            st["heel"] += (st["way"] * 0.62 - st["heel"]) * (1 - np.exp(-beats / 0.7))
            line = at.y - st["heel"] * at.x + 0.38 - 0.16 * thump
            swell = (np.sin(line * 24 + st["phase"] * TAU / 2) > -0.1) * (line < 0)
            over(rgb, swell * st["depth"] * (0.55 + 0.45 * thump), keel)
            over(rgb, np.clip((0.09 - np.abs(line)) * 30, 0, 1) * st["depth"], hull)
        else:                          # the wings beat: open from the keel on each kick, up both posts
            spread = 0.35 + 1.0 * (1 - np.exp(-(st["phase"] % 2) * 2.2))
            a = np.where(at.y < 0.80, np.abs(st["swing"]), 9.0)
            rib = (a * 9 - st["phase"] * 0.5) % 1 < 0.62
            over(rgb, (a < spread) * rib * st["depth"] * (0.5 + 0.5 * thump), keel)
            over(rgb, np.clip((0.08 - np.abs(a - spread)) * 40, 0, 1) * st["depth"], hull)
            over(rgb, np.clip((0.07 - a) * 40, 0, 1) * st["depth"], gold)

    # Spray off the snare
    if ear.snap and busy > 0.4:
        st["splash"][f.cube.rng.integers(0, 128, 12)] = 1.0
    st["splash"] *= np.exp(-beats / 0.4)
    over(rgb, st["splash"][st["cell"]] * at.post * (0.4 + 0.5 * big), hull)

    # The hull in its slings: a white line along the top that sings with the lead
    k = st["top"]
    glow = 0.14 + 0.06 * busy + 0.26 * h.level + 0.14 * thump + 0.4 * big
    long = 1.1 if busy > 0.3 else 1.1 - 0.45 * calm
    shape = np.clip((long - np.abs(at.x[k])) * 20, 0, 1) * (at.z[k] > 0.6)
    over(rgb, shape * glow * (1 - 0.45 * calm), hull, k)
