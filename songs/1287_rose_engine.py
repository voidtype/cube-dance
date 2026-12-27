"""A rose engine cutting a watch dial. A bright cutter runs round the front of the frame and leaves a
hair-fine silver line that loops in and out on a wobbling chuck. Each pass is turned a few degrees, so
petals build up in perfect fours, with blued steel showing in the quiet parts.

The lead cuts facets: every note flares four matching blocks of the dial at once, pitch choosing where.
Before a drop the dial is wiped back to one thin line. The drop changes the cam and cuts a second rosette
in ruby against the first. The kick throws the ruby petals open, the snare clicks the chuck round a
notch, the bass widens the cut, and where the two patterns cross it burns white.

From the second drop the ruby isn't a line any more but a stone: broad petals, and one whole side of the
front face inlaid solid red, which the snare clicks round to the next side. In every other scene its
opposite is set too, and the pair turns together.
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
            "side": np.where(at.z > 0.8, np.floor((turn / TAU % 1) * 4 + 0.5) % 4, 9).astype(np.int8),
            "corners": (at.corner & (at.z > 0.5)).astype(np.float32), "face": (at.z > 0.8).astype(np.float32),
            "hit": 99.0, "due": 0.0, "chorus": True, "loud": 0.0, "set": 1, "turned": 0.0, "lobes": lobes, "cut": 0.0, "passes": 1.0, "spin": 0.0, "notch": 0.0, "click": 0.0, "wide": 0.0,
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
        st.update(passes=1.0, ruby=0.0, click=0.0, open=0.0, hit=99.0, due=0.0, chorus=True)
    alive = float(min(1.0, 3 * f.energy))
    cutting = s.drops > 0 or s.storm > 0.5  # the ruby waits for the first drop

    def ease(name, to, up, down):
        st[name] = float(st[name] + (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down))))

    # the last two bars wipe the dial back to one line
    wipe = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 8.5 else 1.0
    # The first sound of a chorus throws it open, even when it isn't a clean kick
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    st["due"] = 1.5 if chorus and not st["chorus"] and st["hit"] > 20 else max(0.0, st["due"] - beats)
    st["chorus"] = chorus
    now = float(np.sqrt(np.square(f.audio.wave).mean())) if f.audio.wave is not None and len(f.audio.wave) else 0.0
    st["hit"] = min(99.0, st["hit"] + beats)
    drop = s.drop and st["hit"] > 3 or st["due"] > 0 and now > 0.1 and now > 1.5 * st["loud"]
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.12))
    if drop:
        st["due"] = st["hit"] = 0.0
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
    st["turned"] += beats
    if (ear.snap and st["turned"] > 0.75 or st["turned"] > 4) and busy > 0.4 and st["hit"] > 1.5:
        st["set"], st["turned"] = (st["set"] + 1) % 4, 0.0  # the stone clicks round a side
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
    width = 0.038 + 0.014 * st["wide"]
    there = np.clip(st["passes"] - n, 0, 1).astype(np.float32)
    line, one = rosette(st, r, k1, 0.23, st["spin"] + n * TAU / 5, width)
    silver = (line[:, 1:] * there[1:]).max(axis=1)
    red = st["ruby"] * wipe
    fresh = line[:, 0] * (0.20 + 0.80 * np.clip(1 - behind * 1.3, 0, 1))
    old = 0.20 + 0.66 * np.exp(-behind * 3.5)
    tone = c["steel"] * (1 - busy) + c["silver"] * busy
    keep = 1 - 0.55 * red  # the silver steps back for the ruby
    rgb += tone * (keep * silver * old * alive * (0.3 + 0.7 * wipe))[:, None]
    rgb += c["silver"] * (keep * fresh * alive)[:, None]

    # the ruby one, cut against it the other way
    if red > 0.02:
        deep = 0.12 + 0.18 * st["open"]
        ahead = (st["turn"] + 1.0 * st["cut"]) % 1.0  # a second cutter runs the other way
        later = s.drops >= 2
        blaze = (0.50 if later else 0.32) + 0.50 * st["open"] ** 2 + 0.8 * np.exp(-ahead * 4)
        phases = -1.6 * st["spin"] - st["click"] + np.arange(2) * TAU / 4
        rline, other = rosette(st, r, k2, deep, phases, width * 1.9)
        cut = rline.max(axis=1)
        if later:  # broad petals where one pattern is inside the other, and a whole side set solid
            cut = np.clip(0.75 - one * other * 160, 0, 1) * 0.80
            stone = st["side"] == st["set"]
            if s.scene % 2:
                stone = stone | (st["side"] == (st["set"] + 2) % 4)
            cut = np.maximum(cut, stone)
            blaze = np.maximum(blaze, stone * (0.75 + 0.25 * st["open"]))
        if st["hit"] < 1.5:  # the drop: the front thrown open, red from corner to corner
            first = st["face"] * float(min(1.0, (1.5 - st["hit"]) * 2))
            cut, blaze = np.maximum(cut, first), np.maximum(blaze, first)
        rgb *= (1 - 0.9 * np.clip(cut * blaze * red, 0, 1))[:, None]
        rgb += c["ruby"] * (cut * blaze * red * alive * 1.2)[:, None]
        rgb += c["white"] * (cut * silver * fresh * red * alive * 0.8)[:, None]

    # the cutter's head
    head = np.clip(1.5 - np.minimum(behind, 1 - behind) * (75 - 25 * busy), 0, 1)
    trail = np.exp(-behind * 14)
    rgb += c["white"] * ((head + 0.25 * trail * busy) * st["front"] * alive * (0.5 + 0.5 * wipe))[:, None]
    rgb *= float((1 - 0.40 * h.shine) * (s.light if st["hit"] > 1.2 else 1.0))
    if st["hit"] < 1.5:  # and its four corners white
        rgb += c["white"] * (st["corners"] * float(alive * min(1.0, (1.5 - st["hit"]) * 1.5)))[:, None]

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
