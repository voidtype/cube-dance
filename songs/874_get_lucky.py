"""A phoenix, raised by a good night. A nest of embers smoulders on the floor, blown open by the bass and
licking up the posts on each kick. A folded wing hangs down each front post: every guitar chop lays one more
bronze feather on it, and in the groove the feathers lift by turns as the wings ruffle on the beat. At the chorus one bird
throws its wings across two whole faces, each feather a hard bar of light cutting the frame, and struts from
post to post across the front, dipping on the beat. A scarlet tail grows behind it, there from the start on
the second drop, where two birds dance back to back. In a breakdown it sleeps and sparks climb off the nest."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Get Lucky (feat. Pharrell Williams and Nile Rodgers)", "artist": "Daft Punk, Pharrell Williams, Nile Rodgers",
        "bpm": 116.05, "seconds": 369}
SWATCHES = {"gold": "#ffb020", "bronze": "#c24a08", "ember": "#8c1200", "white": "#fff0c4", "scarlet": "#ff1a10"}
KNOBS = {"strut": Knob(1.0, 0.0, 2.0)}
PADS = {"open": Pad("hold", "gold"), "chop": Pad("fire", "white")}
N = 7  # feathers in a wing


def setup(cube):
    g, p = Place(cube), cube.xyz
    # Once round the frame in metres, so a wing lies flat on the side it crosses
    x, z = p[:, 0], p[:, 2]
    big = np.maximum(np.maximum(np.abs(x), np.abs(z)), 1e-3)
    side = np.where(np.abs(x) >= np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, (z, -x, -z, x)) / big
    coals = np.flatnonzero((p[:, 1] < -0.98) & (g.grain > 0.55))
    turn = ((side + 0.5 + along / 2) % 4).astype(np.float32)
    # How far round the nearer front post is, for the pair of folded wings
    a, b = (turn - 1 + 2) % 4 - 2, (turn - 2 + 2) % 4 - 2
    low = np.flatnonzero((p[:, 1] < 0.55) & (g.grain > 0.45) & (np.minimum(np.abs(x), np.abs(z)) > 0.95))
    rail = np.flatnonzero((p[:, 1] < -0.98) & (g.grain <= 0.55))
    return {"low": low, "low_h": (p[low, 1] + 1.3) / 2.6, "low_g": 0.55 + 0.9 * g.lane[low], "rail": rail,
            "rail_m": np.minimum(np.abs(x), np.abs(z))[rail] / 1.3, "pair_off": np.where(np.abs(a) < np.abs(b), a, b).astype(np.float32),
            "two": True, "way": 1.0, "was_up": False, "coals": coals, "coal_g": g.grain[coals], "coal_l": g.lane[coals].astype(np.float32), 
            "hero": Hero("stab", 520, 2100), "score": Score(), "at": g, "round": turn,
            "y": p[:, 1].astype(np.float32), "flare": np.zeros(N), "have": 0, "next": 0, "open": 0.0, "speed": 0.0,
            "face": 1.0, "goal": 1.0, "dip": 0.0, "rise": 0.0, "sway": 0.0, "burst": 0.0, "tail": 0.0}


def wing(st, y, off, spread, shoulder, lift):
    """Which feather each light is in (0 at the bottom), how far along it, and whether it's in one."""
    out = np.abs(off) * np.float32(2.6)
    fold = (1.15 - y + 0.9 * out) / 2.3                     # hanging: slanted bars down the corner
    fan = np.arctan2(out + 0.02, -(y - shoulder)) / np.pi   # open: rays from the shoulder
    fan = 1 - (fan - 0.10) / (0.80 + lift)
    q = spread * spread * (3 - 2 * spread)
    v = ((1 - q) * fold + q * fan) * N
    reach = 0.34 + 2.5 * q
    k = np.floor(v).astype(np.int32)
    good = (v >= 0) & (v < N) & (v - k < 0.72) & (out < reach)
    return np.clip(k, 0, N - 1), out / reach, good


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, y = st["hero"], st["at"], st["y"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, s.drive
    if f.discontinuity:
        st["flare"][:], st["have"], st["open"], st["speed"] = 0.0, 0, 0.0, 0.0
        st["two"], st["was_up"] = True, False
    alive = min(1.0, 3 * f.energy)

    # --- the bird's body language ----------------------------------------------------------
    if s.drop:
        st["burst"], st["have"], st["speed"] = 1.0, N, 6.0
        st["flare"][:] = 1.0
    up = s.storm > 0.7 and s.drops > 0 or f.pad["open"].held
    if up and not st["was_up"]:  # a chorus with no silence before it opens the wings too
        st["burst"], st["have"], st["two"], st["speed"] = max(st["burst"], 0.7), N, False, 6.0
        st["face"] = st["goal"] = 1.0 if st["way"] > 0 else 2.0
    elif not up and ear.beat and not st["two"] and st["open"] < 0.7:
        st["two"], st["have"] = True, 3
    st["was_up"] = up
    groove = drive > 0.4
    if ear.beat:
        st["dip"] = 1.0
        if up:  # a strut from one front post to the other and back, so a wing is always over the crowd
            st["goal"] += 0.25 * f.knob["strut"] * st["way"] * (-1 if f.reverse else 1)
            if not 1.0 < st["goal"] < 2.0:
                st["way"], st["goal"] = -st["way"], float(np.clip(st["goal"], 1.0, 2.0))
        if groove:
            st["sway"] = -st["sway"] if st["sway"] else 1.0
        if not up and ear.beats % 32 == 0 and st["have"] >= N:
            st["have"] = 2  # it moults, and the guitar dresses it again
    want = 1.0 if up else (0.12 + 0.36 * st["dip"]) * drive
    st["speed"] += ((want - st["open"]) * 14 - st["speed"] * 5.2) * min(beats, 0.1)
    st["open"] = float(np.clip(st["open"] + st["speed"] * min(beats, 0.1), 0, 1))
    st["face"] += (st["goal"] + 0.05 * st["sway"] - st["face"]) * (1 - np.exp(-beats / 0.28))
    st["dip"] *= np.exp(-beats / 0.45)
    st["burst"] *= np.exp(-beats / 1.6)
    st["rise"] += beats * 0.22

    # --- the chop ----------------------------------------------------------------------------
    st["flare"] *= np.exp(-beats / 0.42)
    if (h.note or ear.snap or f.pad["chop"].pressed) and alive > 0.1:
        if st["have"] < N:
            st["next"], st["have"] = st["have"], st["have"] + 1
        else:
            st["next"] = (st["next"] + (2 if s.scene % 2 else 1)) % N
        st["flare"][st["next"]] = 1.0

    # --- the nest: sparse coals on the floor, breathing with the bass -------------------------------
    own = st["coal_g"]
    glow = 0.55 + 0.45 * np.sin(TAU * (own * 9 + st["rise"] * (0.5 + st["coal_l"])))
    warm = np.where((own > 0.88)[:, None], c["gold"], c["ember"] * 1.7)
    rgb[st["coals"]] += warm * (glow * (0.62 + 0.5 * ear.rumble) * alive * (1 - 0.45 * st["open"]))[:, None]
    # The bass blows the nest open from the middle of each rail, the kick sends flames up the posts
    wide = np.clip((ear.rumble * 0.9 - 0.05 - st["rail_m"]) * 8, 0, 1)
    rgb[st["rail"]] += (c["ember"] * 0.9 + c["bronze"] * 0.35) * (wide * alive * (1 - 0.5 * st["open"]))[:, None]
    tall = (0.04 + 0.50 * ear.thump) * st["low_g"]
    lick = (st["low_h"] < tall) * alive * drive * (0.75 - 0.35 * (up and 1.0))
    tip = (st["low_h"] > tall - 0.07)[:, None]
    rgb[st["low"]] += np.where(tip, c["gold"], c["ember"] * 1.5) * lick[:, None]
    # Sparks off the nest while it sleeps
    calm = (1 - min(1.0, 1.3 * drive)) * alive
    if calm > 0.02:
        spark = (g.up - st["rise"] * (0.8 + 0.8 * g.lane) + g.lane * 5) % 1.0
        rgb += c["gold"] * ((spark < 0.035) * (g.lane < 0.30) * calm * (1.15 - g.up))[:, None]

    # --- the wings --------------------------------------------------------------------------------
    pair = s.drops >= 2 and s.scene % 3 == 2 and up
    turn = (st["round"] - np.float32(st["face"])) % 4
    off = turn - 4 * (turn > 2)                 # sides away from the body, -2 to 2
    if pair:                                    # two birds back to back, a wing each side
        off = (turn + 1) % 2 - 1
    if st["two"]:
        off = st["pair_off"]
    # The tail, on the two sides behind: long scarlet plumes that trail the turn
    st["tail"] += ((1.0 if up and (s.drops >= 2 or s.scene) and not pair else 0.0) - st["tail"]) * (1 - np.exp(-beats / 2))
    if st["tail"] > 0.02 and not st["two"]:
        i = np.flatnonzero(np.abs(off) > 1.18)
        o, h_ = off[i], y[i]
        plume = (o * 6 + 0.55 * np.sin(2.2 * h_ + st["rise"] * 5)) % 1.0
        spots = np.abs(h_ - 0.75 - 0.2 * np.sin(o * 9)) < 0.15
        rgb[i] += c["scarlet"] * ((plume < 0.34) * (h_ < 0.75) * 0.55 * st["tail"])[:, None]
        rgb[i] += c["gold"] * (spots * (plume < 0.5) * st["tail"] * (0.5 + 0.5 * st["dip"]))[:, None]
    rgb *= (1 - 0.30 * h.shine) * s.light

    near = np.flatnonzero(np.abs(off) < 0.19 + 0.97 * st["open"] ** 2 * (3 - 2 * st["open"]))
    off, y = off[near], y[near]
    lift = 0.10 - 0.16 * st["dip"] * st["open"]
    k, far, good = wing(st, y, off, st["open"], 0.15 + 0.10 * st["dip"], lift)
    good = good & (k < st["have"])
    lit = st["flare"].astype(np.float32)[k]
    rest = 0.42 + 0.20 * (st["burst"] + 0.5 * st["dip"] * st["open"])
    if st["two"] and groove:  # folded, every other feather lifts, and they swap on the beat
        rest = np.where((k + ear.beats) % 2 == 0, 1.25 * rest, 0.0)
    if s.scene % 2 == 1 and up:  # a shimmer strolls outward through the plumage
        rest = rest * (0.45 + 0.9 * ((far * 2 - st["rise"] * 2.2) % 1.0 < 0.5))
    tone = c["bronze"] + (c["gold"] - c["bronze"]) * np.clip((far - 0.25) * 1.5, 0, 1)[:, None]
    if s.drops >= 2:
        tone = np.where((k % 3 == 2)[:, None], c["scarlet"], tone)
    bird = tone * (good * rest * alive * (0.85 + 0.45 * st["open"]))[:, None]
    # The body: a bright spine with a nodding head
    out = np.abs(off) * 2.6
    bird += c["gold"] * ((out < 0.13) * (y < 0.75) * (y > -0.55) * 0.75 * st["open"])[:, None]
    bird *= (1 - 0.30 * h.shine) * s.light
    head = np.clip(1.5 - np.hypot(out, y - 1.05 + 0.22 * st["dip"]) / 0.17, 0, 1)
    bird += c["white"] * (head * (0.35 + 0.65 * st["open"]) * alive * s.hero_light)[:, None]
    # --- the feather being played, white gold, on top of everything
    shine = np.clip(lit * 1.3, 0, 1) * good * s.hero_light * alive
    # and the leading edge as the wings are thrown open
    rim = good * (far > 0.80) * st["burst"] * 0.9
    bird += c["white"] * (shine * (0.75 + 0.45 * lit) + rim)[:, None]
    rgb[near] += bird.astype(np.float32)
    f.light("open", c["gold"], 0.2 + 0.8 * st["open"])
