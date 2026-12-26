"""Somebody Told Me: gossip over a changing-room door. Two outfits hang side by side on the front of the cube: a sharp blue
suit with hard shoulders, pinstriped legs and flat shoes, and a red dress with thin straps and a skirt of swinging frills.
Every clap they swap halves, and you see the blue and the red cross over on the rail as they do. The voice is a secret
passed along: each syllable is an ivory block that runs across the top of the door from one hanger to the other. Before a
drop the louvre door shuts over them. At the drop the halves are shuffled so fast that both outfits turn the same violet.
Every eight bars they come apart again, blue and red. From the second drop the four halves also deal themselves round in a ring.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Somebody Told Me - Josh Harris Club Remix", "artist": "The Killers/Josh Harris", "bpm": 134.0, "seconds": 401}
SWATCHES = {"suit": "#0a48ff", "dress": "#ff0a1e", "violet": "#9a14ff", "ivory": "#fff0dc"}


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    out = np.abs(g.x)
    upright = g.post | g.corner
    rail = ~upright
    stripe = np.zeros(cube.n, bool)  # every other strip, for pinstripes
    for i, part in enumerate(cube.runs):
        stripe[part] = i % 2 == 0
    # how much of the front, the sides and the back shows
    front = np.where(g.z > 0.7, 1.0, 0.0).astype(np.float32)
    top, right = g.y > 0, g.x > 0
    # The still parts of the four garments, the same for either side of the door
    jacket = top * (upright * (stripe | g.corner) + rail * (out > 0.22))
    button = top * upright * (np.abs((g.y * 4.2) % 1 - 0.5) < 0.17)
    legs = ~top * (upright * stripe * (np.abs(g.y + 0.06) > 0.07) + rail * (out > 0.50))
    straps = top * (upright * (~stripe | (g.y < 0.25)) * (g.y > 0.06) * ~g.corner + rail * (out > 0.62) * stripe + g.corner * cube.diagonals)
    f32 = lambda a: np.asarray(a, np.float32)
    return {"hero": Hero("voice", 260, 1300), "score": Score(), "at": g, "out": out, "upright": upright, "rail": rail,
            "front": front, "top": top, "right": right, "jacket": f32(jacket), "button": f32(button), "legs": f32(legs),
            "straps": f32(straps), "swapped": [0, 0], "go": [9.0, 9.0], "next": 0, "blur": 0.0, "step": 0.0, "words": [],
            "speaker": 0, "said": 9.0, "hop": 0.0, "clap": 0.0, "sway": 0.0, "hem": 0.0, "deal": 0, "half": 9.0,
            "wide": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt, 0.1) / s.span
    if f.discontinuity:
        st["words"].clear()
        st["go"] = [9.0, 9.0]
    alive = min(1.0, 3 * f.energy)
    busy = float(np.clip(s.drive * 1.3 - 0.1, 0, 1))
    ease = lambda name, to, slow: st.__setitem__(name, st[name] + (to - st[name]) * (1 - np.exp(-beats / slow)))
    playing = busy > 0.4
    wild = playing and s.drops > 0
    scene = s.scene % 4 if s.drops < 2 else (s.scene + 2) % 4  # 0 shuffle, 1 apart, 2 dealt round, 3 shuffle
    if s.since < 8:
        scene = 0
    shuffling = wild and scene in (0, 3)
    dealing = wild and scene == 2
    ease("blur", 1.0 if shuffling else 0.0, 2.5 if shuffling else 0.6)
    ease("wide", busy * (0.35 + 0.65 * (s.drops > 0)), 1.0)

    # --- when the halves change hands ---
    st["half"] += beats
    st["sway"] += beats
    swap = []
    if shuffling:  # top, bottom, top, bottom, twice a beat
        if ear.beat or st["half"] > 0.5:
            swap = [st["next"]]
            st["half"] = 0.0 if ear.beat else st["half"] - 0.5
    elif dealing:
        if ear.beat:
            st["deal"] += 1
            st["half"] = 0.0
    elif ear.snap and playing and min(st["go"]) > 0.7:
        swap = [st["next"]] if s.scene % 2 == 0 else [0, 1]
    elif not playing and ear.beat and s.ear.beats % 8 == 0:
        swap = [st["next"]]
    for part in swap:
        st["swapped"][part] ^= 1
        st["go"][part] = 0.0
        st["next"] = 1 - part
    takes = 0.45 if shuffling else 0.6 if playing else 3.0
    st["go"] = [v + beats / takes for v in st["go"]]

    st["hop"] = 1.0 if ear.kick else st["hop"] * np.exp(-beats / 0.35)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.3)
    ease("hem", ear.rumble, 0.2)

    # --- who wears what: how much suit there is in every light ---
    top, right, y, out = st["top"], st["right"], g.y, st["out"]
    if dealing:  # the suit's two halves go round the four places like cards
        place = np.where(top, np.where(right, 1, 0), np.where(right, 2, 3))
        suit = ((place - st["deal"]) % 4 < 2).astype(np.float32)
    else:
        share = []
        for part in (0, 1):
            q = np.clip((st["go"][part] - 0.5) * 6 + 0.5, 0, 1)
            left = 1 - st["swapped"][part]
            share.append(q * left + (1 - q) * (1 - left))
        left = np.where(top, share[0], share[1])
        suit = np.where(right, 1 - left, left).astype(np.float32)

    # --- the clothes ---
    swing = np.sin(st["sway"] * np.pi * (0.5 if playing else 0.16) + 1.4 * g.x)
    flare = 0.42 + 0.35 * st["hem"] * busy
    frill = ((y * 3.2 + 0.35 * swing + st["sway"] * 0.25) % 1.0 < flare) | (y < -0.93)
    skirt = ~top * (st["upright"] * frill + st["rail"] * ((out * 3 + 0.5 * swing + st["sway"] * 0.25) % 1.0 < flare + 0.2))
    kick = st["hop"] * busy
    blue_top = st["jacket"] * (0.42 + 0.25 * busy + 0.4 * st["clap"] * busy)
    blue_low = st["legs"] * (0.38 + 0.75 * kick)
    red_top = st["straps"] * (0.42 + 0.25 * busy + 0.4 * st["clap"] * busy)
    red_low = skirt * (0.38 + 0.75 * kick)
    blue, red = blue_top + blue_low, red_top + red_low
    # nothing much behind the front until the beat is on
    seen = st["front"] + (1 - st["front"]) * (0.06 + 0.42 * st["wide"] * (g.z > -0.7) + 0.30 * st["wide"] * (s.drops > 1))
    body = seen * alive
    mix = st["blur"] * 0.92
    paint = np.zeros((4, g.n), np.float32)
    paint[0] = blue * suit * body * (1 - mix)
    paint[1] = red * (1 - suit) * body * (1 - mix)
    if mix > 0.02:  # nobody can say whose is whose
        paint[2] = np.maximum(blue * (0.35 + 0.65 * suit), red * (1 - 0.65 * suit)) * body * mix * 1.25
    if playing:
        paint[3] += st["button"] * suit * body * kick * 0.7

    # --- the swap itself: two blocks crossing on the rails ---
    rail = st["rail"] | g.corner
    for part in (0, 1):
        q = st["go"][part]
        if q >= 1:
            continue
        lane = rail & (top if part == 0 else ~top)
        way = 1 if st["swapped"][part] else -1  # the suit half goes right, or comes back
        at = way * (2 * q - 1)
        bright = alive * (0.5 + 0.7 * busy) * seen * lane
        half_wide = 0.30 if playing else 0.16
        paint[0] += (np.abs(g.x - at) < half_wide) * bright * (1 - 0.6 * mix)
        paint[1] += (np.abs(g.x + at) < half_wide) * bright * (1 - 0.6 * mix)
        paint[2] += (np.abs(np.abs(g.x) - abs(at)) < half_wide) * bright * mix

    # --- the door: louvres that shut from the floor up before a drop ---
    if s.togo < 16:
        shut = np.clip((16 - s.togo) / 13, 0, 1)
        slat = (y * 7) % 1.0 < 0.72 - 0.42 * shut
        covered = np.clip((shut * 2.3 - 1.1 - y) * 8, 0, 1)
        paint *= 1 - covered * (1 - 0.35 * slat)
    if s.since < 12:
        paint *= np.float32(1 + 0.35 * np.exp(-s.since / 5))
    paint *= np.float32(s.light * (1 - 0.30 * h.shine))

    # --- the secret: every syllable runs over the top of the door ---
    st["said"] += beats
    if ear.beat and ear.beats % 8 == 0:
        st["speaker"] ^= 1
    if h.note and st["said"] > 0.22:
        st["words"] = st["words"][-4:] + [[0.0, st["speaker"]]]
        st["said"] = 0.0
    hush = alive * s.hero_light
    line = st["front"] * (y > 0.70)
    word = np.zeros(g.n, np.float32)
    for one in st["words"]:
        one[0] += beats * (1.0 if playing else 0.6)
        at = (one[0] * 2.3 - 1.15) * (-1 if one[1] else 1)
        np.maximum(word, np.clip((0.17 - np.abs(g.x - at)) * 14, 0, 1), out=word)
    st["words"] = [w for w in st["words"] if w[0] < 1.05]
    word *= line
    lips = line * g.corner * (right == bool(st["speaker"])) * h.level * h.shine
    word = np.maximum(word, lips * 0.9) * hush
    paint *= 1 - 0.9 * np.minimum(word, 1)
    paint[3] += word * 1.25
    rgb += paint.T @ np.stack([c["suit"], c["dress"], c["violet"], c["ivory"]])
