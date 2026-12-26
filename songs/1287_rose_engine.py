"""A rose engine cutting a watch dial. A bright cutter runs round the front of the frame and leaves a
hair-fine silver line that loops in and out on a wobbling chuck. Each pass is turned a few degrees, so
petals build up in perfect fours, with blued steel showing in the quiet parts.

The lead cuts facets: every note flares four matching blocks of the dial at once, pitch choosing where.
Before a drop the dial is wiped back to one thin line. The drop changes the cam and cuts a second rosette
in ruby against the first. The kick throws the ruby petals open, the snare clicks the chuck round a
notch, the bass widens the cut, and where the two patterns cross it burns white. From the second drop
the ruby is cut as solid petals.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Mandala", "artist": "Camo & Krooked/Mefjus", "bpm": 174.52, "seconds": 263}
SWATCHES = {"silver": "#c9d8ea", "white": "#fff8f0", "ruby": "#ff0626", "steel": "#1437d8"}
CAMS = ((8, 12), (4, 12), (12, 8), (4, 8))  # petals on the silver cam and on the ruby one
PASSES = 3


def setup(cube):
    at = Place(cube)
    turn = np.arctan2(at.y, at.x)
    r = np.hypot(at.x, at.y) - 0.24 * (1 - at.z**2)  # so the rails going back are cut too
    lobes = {k: np.stack((np.cos(k * turn + 1.4 * (1 - at.z)), -np.sin(k * turn + 1.4 * (1 - at.z))), 1).astype(np.float32)
             for k in (4, 8, 12)}
    return {"hero": Hero("lead", 290, 900), "score": Score(), "r": (r - 1.18).astype(np.float32),
            "turn": (turn / TAU % 1).astype(np.float32), "cos": np.cos(turn).astype(np.float32),
            "sin": np.sin(turn).astype(np.float32), "front": (0.45 + 0.55 * np.clip(at.z + 0.6, 0, 1)).astype(np.float32),
            "lobes": lobes, "cut": 0.0, "passes": 1.0, "spin": 0.0, "notch": 0.0, "click": 0.0, "wide": 0.0,
            "busy": 0.0, "ruby": 0.0, "wobble": 0.0, "open": 0.0, "notes": [], "count": 0}


def rosette(s, r, k, depth, phases, width):
    """How brightly each light is cut by each pass, and the first pass's own shape."""
    way = np.stack((np.cos(phases), np.sin(phases))).astype(np.float32)
    gap = r[:, None] - depth * (s["lobes"][k] @ way)
    return np.clip(1.5 - np.abs(gap) * (1.5 / width), 0, 1), gap[:, 0]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["notes"].clear()
        st.update(passes=1.0, ruby=0.0, click=0.0, open=0.0)
    alive = float(min(1.0, 3 * f.energy))
    cutting = s.drops > 0 or s.storm > 0.5  # the ruby waits for the first drop

    def ease(name, to, up, down):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down))))

    # the last two bars wipe the dial back to one line
    wipe = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 8.5 else 1.0
    if s.drop:
        st["passes"], st["ruby"], st["open"], st["busy"] = float(PASSES), 1.0, 1.0, 1.0
    ease("busy", s.drive, 1.5, 4)
    busy = st["busy"]
    ease("ruby", busy * cutting * (busy > 0.4), 4, 4)
    ease("wide", ear.rumble * busy, 0.15, 0.6)
    st["open"] = float(st["open"] * np.exp(-beats / 0.7))
    if ear.kick:
        st["open"] = 1.0
    if ear.snap and busy > 0.4:
        st["notch"] += TAU / 8
    st["click"] += (st["notch"] - st["click"]) * (1 - np.exp(-beats / 0.12))
    st["spin"] += beats * (0.05 + 0.20 * busy)
    st["wobble"] += beats * TAU / 8
    most = 1 + (PASSES - 1) * wipe * (1.0 if cutting else min(1.0, s.opened / 128))  # a new petal set every eight bars
    st["passes"] += beats / 8
    st["passes"] = min(st["passes"], most)

    # the cutter: once round in two bars when it's quiet, once a bar at full speed
    st["cut"] = (st["cut"] + beats * (0.125 + 0.125 * busy)) % 1.0
    behind = (st["cut"] - st["turn"]) % 1.0

    scene = (s.scene + max(0, s.drops - 1)) % len(CAMS)
    k1, k2 = CAMS[scene]
    lean = 0.03 + 0.07 * st["open"] * busy
    r = st["r"] - float(lean * np.cos(st["wobble"])) * st["cos"] - float(lean * np.sin(st["wobble"])) * st["sin"]

    # the silver rosette, each pass turned a little from the last, the newest following the cutter
    n = np.arange(PASSES)
    width = 0.024 + 0.012 * st["wide"]
    there = np.clip(st["passes"] - n, 0, 1).astype(np.float32)
    line, one = rosette(st, r, k1, 0.23, st["spin"] + n * TAU / 5, width)
    silver = (line[:, 1:] * there[1:]).max(axis=1)
    red = st["ruby"] * wipe
    fresh = line[:, 0] * (0.09 + 0.91 * np.clip(1 - behind * 1.3, 0, 1))
    old = 0.09 + 0.75 * np.exp(-behind * 3.5)
    tone = c["steel"] * (1 - busy) + c["silver"] * busy
    keep = 1 - 0.55 * red  # the silver steps back for the ruby
    rgb += tone * (keep * silver * old * alive * (0.3 + 0.7 * wipe))[:, None]
    rgb += c["silver"] * (keep * fresh * alive)[:, None]

    # the ruby one, cut against it the other way
    if red > 0.02:
        deep = 0.12 + 0.18 * st["open"]
        ahead = (st["turn"] + 1.0 * st["cut"]) % 1.0  # a second cutter runs the other way
        blaze = 0.26 + 0.50 * st["open"] ** 2 + 0.8 * np.exp(-ahead * 4)
        phases = -1.6 * st["spin"] - st["click"] + np.arange(2) * TAU / 4
        rline, other = rosette(st, r, k2, deep, phases, width * 2.5)
        cut = rline.max(axis=1)
        if s.drops >= 2:  # solid petals where one pattern is inside the other
            cut = np.clip(0.5 - one * other * 160, 0, 1) * 0.85
        rgb *= (1 - 0.9 * np.clip(cut * blaze * red, 0, 1))[:, None]
        rgb += c["ruby"] * (cut * blaze * red * alive * 1.2)[:, None]
        rgb += c["white"] * (cut * silver * fresh * red * alive * 0.8)[:, None]

    # the cutter's head
    head = np.clip(1.5 - np.minimum(behind, 1 - behind) * (75 - 25 * busy), 0, 1)
    trail = np.exp(-behind * 14)
    rgb += c["white"] * ((head + 0.25 * trail * busy) * st["front"] * alive * (0.5 + 0.5 * wipe))[:, None]
    rgb *= float((1 - 0.40 * h.shine) * s.light)

    # the lead: four matching facets a note
    if h.note:
        st["count"] += 1
        place = (int(h.pitch * 3.99) + 2 * (st["count"] % 2)) % 4
        st["notes"] = st["notes"][-3:] + [[0.0, (place + 0.5) / 16]]
    for note in st["notes"]:
        note[0] += 0.0 if h.on and note is st["notes"][-1] else beats
        glow = float(np.exp(-note[0] / 0.40))
        if glow < 0.03:
            continue
        gap = 0.5 - np.abs((st["turn"] - note[1]) * 4 % 1.0 - 0.5)  # four of them round the dial
        facet = np.clip((0.11 - gap) * 40, 0, 1)
        hot = glow**2
        rgb += (c["white"] * hot + c["steel"] * (0.9 * glow * (1 - hot))) * (
            facet * st["front"] * float(alive * s.hero_light * (0.75 + 0.25 * h.level)))[:, None]
