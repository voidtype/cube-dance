"""A cyanotype. Paper brushed with dull greeny yellow lies in the sun: a slab of white sunlight leans across the
front, and whatever is laid on the paper (a fern, a feather, a key, an open hand) stays dark inside it while the
light crawls a notch further on every kick. The sun draws in to a sliver, then the drop is the wash: Prussian blue
everywhere at once, water sheeting down the faces on the kicks, and only the shape of the thing itself left white.
The hand comes first and it waves. Every note of the lead lights one finger, leaf or tooth. In a breakdown the
blue drains and a fresh sheet is coated. The second drop has a second hand waving at the back and the water runs both ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "All Blue", "artist": "Sigma", "bpm": 175.0, "seconds": 391}
SWATCHES = {"paper": "#8a9420", "teal": "#1f7a5c", "sun": "#fff2cc", "prussian": "#0b34e0", "wave": "#38a8ff",
            "white": "#eef6ff"}
FERN, FEATHER, KEY, HAND = range(4)
FINGERS = np.radians([-36.0, -16.5, -1.0, 14.5, 33.0])   # thumb to little finger, fanned from below the front
THICK = np.radians([6.5, 4.2, 4.6, 4.2, 6.0])


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    face = np.abs(z) > 0.7                       # the front and the back carry the pictures
    parts = np.full((3, cube.n), -1)             # which leaf, barb or tooth a light belongs to
    way = np.zeros((3, cube.n))                  # and how far along the thing it is, 0 to 1
    post = np.abs(x) > 0.7
    # A frond climbs each post and curls in along the top. Its leaves slant.
    q = np.where(post, 0.62 * (y + 1) / 2, 0.62 + 0.38 * (1 - np.abs(x)))
    q = np.where(~post & (y < 0), 2.0, q)
    leaf = q * 13 + 1.6 * np.where(post, np.abs(x) - 0.87, y - 0.87)
    on = face & (q < 1.5) & (leaf % 1.0 < 0.6)
    parts[FERN, on], way[FERN] = (leaf[on].astype(int)) % 5, np.minimum(q, 1)
    # A feather from low left to high right, barbs either side of a bare quill
    along, off = (x + y) / 2, np.abs(x - y)
    barb = (along + 0.35 * off) * 5.5
    on = face & (off < 1.35 - 0.3 * along) & (barb % 1.0 < 0.58)
    parts[FEATHER, on], way[FEATHER] = np.floor(barb[on]).astype(int) % 5, (along + 1) / 2
    # A key: its ring round the top left corner, the shank along the top, teeth down the right post
    bow = np.hypot(x + 0.8, y - 0.8)
    on = face & (bow < 0.85) & (bow > 0.27)
    parts[KEY, on] = 0
    on = face & (y > 0.86) & (x > -0.2)
    parts[KEY, on] = 1
    for k, (lo, hi) in enumerate(((0.2, 0.55), (-0.32, 0.0), (-0.95, -0.55))):
        parts[KEY, face & (x > 0.7) & (y > lo) & (y < hi)] = 2 + k
    way[KEY] = np.where(x > 0.7, 0.6 + 0.4 * (1 - y) / 2, 0.6 * (x + 1) / 2)
    return {"score": Score(), "hero": Hero("lead", 300, 1300), "at": g, "parts": parts, "way": way, "face": face,
            "front": z > 0.7, "side": ~face, "turn": np.arctan2(x, y + 1.62),
            "slant": x * 0.86 + y * 0.42 + 0.3 * (1 - z), "tick": np.floor((y + 1) * 9) % 2,
            "blue": 0.0, "sheets": [], "glow": np.zeros(5), "next": 0, "sun": -0.8, "goal": -0.8, "grow": 1.0,
            "kind": HAND, "wag": 0.0, "wave": 0.0, "kick": 0.0, "snap": 0.0, "flow": 0.0, "scene": -1}


def hand(st, sway, more=0.0):
    """Which finger covers each light, or -1. The fingers lean together and each lags the last a little."""
    part = np.full(len(st["turn"]), -1)
    for k in range(5):
        lean = FINGERS[k] + sway * np.sin(st["wag"] - 0.35 * k)
        part[(np.abs(st["turn"] - lean) < THICK[k] + more)] = k
    part[st["at"].y < -0.7] = -1
    part[(st["at"].y < -0.7) & (np.abs(st["at"].x) < 0.30 + more)] = 2     # the heel of the palm
    part[st["side"]] = -1
    return part


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    y = g.y
    if f.discontinuity:
        st["sheets"], st["blue"], st["scene"] = [], 0.0, -1
    alive = min(1.0, 3 * f.energy)
    power = max(s.storm, 0.9 * s.drive)

    # --- the sheet of paper: yellow until the wash, coated afresh in a long breakdown
    if s.drop:
        st["blue"], st["sheets"] = 1.0, []
    elif s.storm > 0.75:
        st["blue"] += (1 - st["blue"]) * (1 - np.exp(-beats / 2))
    elif s.calm > 12:
        st["blue"] += (0 - st["blue"]) * (1 - np.exp(-beats / 9))
    blue = st["blue"]
    # The last four bars before a wash: the sun draws in and the paper dims
    hold = float(np.clip((s.togo - 11) / 6, 0, 1)) if s.togo < 90 else 1.0
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.45)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.4)
    kick, snap = st["kick"], st["snap"]

    # --- what's laid on it, changed every eight bars
    scene = (s.scene, s.drops) if s.drops else (s.opened // 32, 0)
    if s.drop or scene != st["scene"]:
        st["scene"], st["grow"] = scene, 0.0 if not s.drop else 1.0
        st["kind"] = (HAND, FERN, KEY, FEATHER)[scene[0] % 4] if s.drops else (FERN, FEATHER, KEY, HAND)[scene[0] % 4]
    st["grow"] = min(1.0, st["grow"] + beats / 6)
    st["wag"] = (st["wag"] + np.pi * beats / (2 if power > 0.5 else 4)) % (2 * np.pi)
    if st["kind"] == HAND:
        sway = 0.09 + 0.06 * power
        part, around = hand(st, sway), hand(st, sway, 0.03) >= 0
    else:
        part = np.where(st["way"][st["kind"]] <= st["grow"], st["parts"][st["kind"]], -1)
        around = st["front"] & (part >= 0)
    thing = part >= 0
    if h.note:
        st["glow"][st["next"] % 5] = 1.0
        st["next"] += 1
    st["glow"] *= np.exp(-beats / 0.9)
    lit = np.where(thing, st["glow"][part], 0.0)
    near = np.where(st["front"], 1.0, 0.16 if s.drops < 2 else 0.6)

    # --- yellow: brushed-on coat, and the slab of sun with the thing's shadow in it
    if blue < 0.99:
        dry = (1 - blue) * alive
        turned = min(1.0, s.opened / 220)
        tone = c["paper"] + (c["teal"] - c["paper"]) * turned
        coat = (g.lane < 0.10 + 0.06 * power) * (0.20 + 0.40 * g.lane) * (1 + 0.5 * kick * s.drive)
        coat = coat * np.where(st["front"], 1.35, 0.8) * (0.35 + 0.65 * hold) * ~thing
        rgb += tone * (coat * dry)[:, None]
        if ear.beat:
            st["goal"] += 0.25 if power > 0.5 else 0.06
            if st["goal"] > 1.35:
                st["goal"] = st["sun"] = -1.25
        st["sun"] += (st["goal"] - st["sun"]) * (1 - np.exp(-beats / 0.12))
        wide = (0.18 + 0.20 * power) * (0.16 + 0.84 * hold)
        slab = np.abs(st["slant"] - st["sun"]) < wide
        rgb += c["sun"] * (slab * ~thing * near * dry * (0.42 + 0.25 * kick * power))[:, None]
        # The backbeat scorches the edges of the paper: the side rails and the bottom
        rgb += c["paper"] * ((st["side"] | (y < -0.7)) * snap * s.drive * dry * hold * 0.8)[:, None]
        # Left faintly pale where the sun hasn't got to it, so there's always a thing to look at
        rgb += c["sun"] * (thing * ~slab * near * dry * (0.20 + 0.12 * (1 - power)) * (0.4 + 0.6 * hold))[:, None]

    # --- blue: deep everywhere, with water coming down it
    if blue > 0.01:
        wet = blue * alive * (0.45 + 0.55 * hold)
        rgb += c["prussian"] * (0.05 * wet)
        if ear.beat and power > 0.4 or s.drop:
            up = s.drops >= 2 and ear.beats % 2 == 1       # the second wash also runs back up
            st["sheets"] = st["sheets"][-3:] + [[0.0, up]]
        st["flow"] += beats * (0.12 + 0.25 * power)
        body = np.zeros(g.n)
        crest = np.zeros(g.n)
        lag = 0.16 * g.lane + 0.10 * np.sin(5 * g.across + st["flow"])
        for one in st["sheets"]:
            one[0] += beats
            fall = one[0] * 1.05 - lag - 0.1                   # how far the front of the water has run
            down = (1 + y if one[1] else 1 - y)
            behind = fall - down
            body = np.maximum(body, (behind > 0) * (behind < 0.24) * (1 - 0.8 * np.clip(behind / 0.24, 0, 1)))
            crest = np.maximum(crest, (np.abs(behind - 0.03) < 0.05) * np.clip(1.6 - one[0] / 2, 0, 1))
        if s.since < 3:                                     # the wash itself: all of it, then it runs off
            body = np.maximum(body, np.clip(1.35 - s.since / 1.8 - 0.5 * g.lane, 0, 1))
        pool = y < -1.05 + 0.30 * ear.rumble * power            # the bass stands in the tray
        body = np.maximum(body, pool * 0.75)
        slow = ((y * 0.8 + st["flow"] + 0.3 * g.lane) % 1.0 < 0.26) * (1 - power)    # a trickle when it's calm
        body = np.maximum(body, 0.5 * slow)
        rgb += c["prussian"] * (body * wet * 0.90)[:, None]
        rgb += c["wave"] * ((crest * power * 0.8 + body * 0.03) * wet)[:, None]
        rgb += c["wave"] * ((st["side"] | f.cube.corners) * (g.lane < 0.25) * ~thing * snap * power * wet * 0.55)[:, None]
        # Nothing got through where the thing lay
        rgb *= np.where(around | thing, 1 - 0.96 * wet, 1.0)[:, None].astype(np.float32)

    rgb *= s.light
    rgb += c["white"] * (thing * near * blue * alive * s.light * (0.62 + 0.15 * kick * power) * (0.6 + 0.4 * hold))[:, None]
    rgb += c["white"] * (lit * near * alive * s.hero_light * (0.45 + 0.25 * (1 - blue)) * (0.4 + 0.6 * hold))[:, None]
