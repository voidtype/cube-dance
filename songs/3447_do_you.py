"""Haggling over a rug. He's saffron on the left posts and she's deep teal on the right, and the height of
each block is a price: his drops a notch on the beat, hers creeps up one on the next. When they nearly
meet he clutches his chest and jumps back to the top. Every word is an offer thrown across the gap.

In the breakdown she turns and walks off, teal sliding away down the right side. The drop is the
handshake: the rug unrolls from the crowd's feet, up the front and all the way round the frame, in fat
madder, saffron and teal stripes that get tugged along on each beat, and each word shakes one cream line
and its fringe across both of them. Later the weave turns to diamonds, and then two rugs pull apart.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "11181169_Do You__(Original Mix)", "artist": "", "bpm": 118.0, "seconds": 297}
SWATCHES = {"saffron": "#ffa200", "teal": "#00a08c", "madder": "#e3122c", "cream": "#ffe9c4"}
NOTCHES = 8


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.74
    # The way the rug goes: floor from back to front, up the front, back over the top, down the back
    u = np.where(front, 1 + (y + 1) / 2, np.where(y < -0.74, (z + 1) / 2, np.where(y > 0.74, 2 + (1 - z) / 2, 3 + (1 - y) / 2)))
    return {
        "hero": Hero("voice", 250, 1500), "score": Score(), "at": at, "front": front,
        "u": u.astype(np.float32), "from": np.abs((u + 1) % 4 - 2).astype(np.float32),
        "his": x < -0.74, "hers": x > 0.74, "ends": front & (np.abs(y) > 0.74),
        "weft": (np.floor((x + 1) * 7) % 2 == 0),
        "diamond": ((np.abs(x) + np.abs(y)) * 0.9 + (1 - z) * 0.45).astype(np.float32),
        "ask": 7.0, "bid": 0.0, "ask_at": 7.0, "bid_at": 0.0, "turn": 0, "clutch": 0.0,
        "march": 0.0, "marched": 0.0, "tug": 0.0, "snare": 0.0, "words": [], "way": 1, "rug": 0.0, "shake": 0.0, "clock": 0.0,
        "most": 1e-4, "usual": 0.0, "age": 999.0, "sold": False, "turns": 0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["words"].clear()
        st["rug"], st["sold"], st["usual"] = 0.0, False, 0.0
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["tug"] = 1.0 if ear.beat else st["tug"] * np.exp(-beats / 0.40)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.35)
    st["clutch"] *= np.exp(-beats / 0.8)
    # There's no deck to say where a chorus is, so hear the weight of the song step up and fall away
    loud = ear._loud
    st["most"] = max(loud, st["most"] * np.exp(-f.dt / 300), 1e-4)
    st["usual"] += (loud - st["usual"]) * (1 - np.exp(-beats / (3 if st["usual"] < 0.3 * loud else 14)))
    power = loud / st["most"]
    st["age"] += beats
    if not st["sold"] and ear.beat and power > 0.6 and (st["clock"] > 56 and loud > 1.5 * st["usual"] or s.drive > 0.8 and st["clock"] > 190 and power > 0.7):
        st["sold"], st["age"], st["turns"] = True, 0.0, st["turns"] + 1
    elif st["sold"] and power < 0.5 and st["age"] > 8:
        st["sold"] = False
    sold, age = float(st["sold"]), st["age"]
    st["rug"] += (sold - st["rug"]) * (1 - np.exp(-beats / (0.12 if sold > st["rug"] else 2.5)))
    rug = st["rug"]
    front = st["front"]

    # --- the haggling ---------------------------------------------------------------------------
    if ear.beat and s.drive > 0.3:
        st["turn"] += 1
        if st["turn"] % 2:
            st["ask"] -= 1
        else:
            st["bid"] += 1
        if st["ask"] - st["bid"] < 1.5:  # far too cheap!
            st["ask"], st["bid"], st["clutch"] = NOTCHES - 1.0, float(st["turn"] // 2 % 3), 1.0
    st["ask_at"] += (st["ask"] - st["ask_at"]) * (1 - np.exp(-beats / 0.10))
    st["bid_at"] += (st["bid"] - st["bid_at"]) * (1 - np.exp(-beats / 0.10))
    talk = 1 - rug
    if talk > 0.02:
        walk = np.clip((s.calm - 6) / 24, 0, 1) * (s.drive < 0.5)  # she's leaving
        for mine, price, name, gone in ((st["his"], st["ask_at"], "saffron", 0.0), (st["hers"], st["bid_at"], "teal", walk)):
            there = -0.92 + 1.84 * price / (NOTCHES - 1)
            block = np.clip((0.20 - np.abs(g.y - there)) * 16, 0, 1)
            coins = (g.y < there - 0.2) * (np.floor((g.y + 1) * 12) % 3 > 0)
            moved = st["tug"] * ((st["turn"] % 2 == 1) == (name == "saffron"))
            glow = mine * (block * (0.75 + 0.45 * moved) + coins * (0.24 + 0.16 * moved))
            if gone > 0:  # only what's behind her is left, and then not even that
                glow = glow * (g.z < 1.05 - 2.2 * gone) + mine * np.clip((0.22 - np.abs(g.z - 1 + 2.0 * gone)) * 12, 0, 1) * 0.9
            rgb += c[name] * (glow * alive * talk)[:, None]
        # the counter between them: his half and her half of the front floor rail
        counter = front & (g.y < -0.74)
        beat = 0.22 + 0.5 * st["snare"] * s.drive
        rgb += c["saffron"] * (counter * (g.x < -0.06) * beat * alive * talk)[:, None]
        rgb += c["teal"] * (counter * (g.x > 0.06) * beat * alive * talk * (1 - walk))[:, None]
        # he clutches his chest: the whole left side gasps
        rgb += c["madder"] * (st["his"] * st["clutch"] * 0.6 * talk)[:, None]

    # --- the rug ------------------------------------------------------------------------------------
    if ear.beat:
        st["march"] += 0.5  # half a stripe at a time, a hard tug
    st["marched"] += (st["march"] - st["marched"]) * (1 - np.exp(-beats / 0.13))
    if rug > 0.01:
        scene = int(age // 32 + (st["turns"] > 1)) % 4
        if scene == 1:    # diamonds opening from the middle of the front
            place = st["diamond"] * 2.0 - st["marched"]
        elif scene == 3:  # two rugs, pulled apart from the middle of the front
            place = np.abs(st["u"] - 1.5) * 2 - st["marched"]
        else:
            place = st["u"] * 2 - st["marched"] * (1 if scene == 0 else -1)
        k = np.floor(place).astype(int)
        part = place - k
        wool = (part < 0.62 + 0.16 * ear.rumble)
        out = st["from"] < 0.95 + 0.55 * age if age < 6 else 1.0  # still unrolling
        push = 0.45 + 0.55 * st["tug"]
        near = np.where(front, 1.0, 0.62)
        for j, name in enumerate(("madder", "saffron", "madder", "teal")):
            rgb += c[name] * ((k % 4 == j) * wool * out * near * push * rug * alive)[:, None]
        # the roll itself, cream, running ahead of the wool
        if age < 6:
            roll = np.clip(1.4 - np.abs(st["from"] - 0.95 - 0.55 * age) * 9, 0, 1)
            rgb += c["cream"] * (roll * rug)[:, None]
        # the snare beats the dust out of one thread along the middle of every stripe
        rgb += c["cream"] * ((np.abs(part - 0.3) < 0.05) * out * st["snare"] * rug * 0.8)[:, None]
    rgb *= s.light * (1 - 0.30 * h.shine)

    # --- every word: an offer across the gap, or the line that shakes across them both -----------------
    if h.note:
        st["way"], st["shake"] = -st["way"], 1.0
        if rug < 0.5:
            st["words"] = st["words"][-3:] + [[0.0, st["way"]]]
    st["shake"] *= np.exp(-beats / 0.9)
    for word in st["words"]:
        word[0] += beats
        head = (-1.0 + 2.6 * word[0]) * word[1]
        behind = (head - g.x) * word[1]
        dash = (behind > 0) * np.clip(1 - behind / 0.75, 0, 1) * front * ((g.y > 0.74) if word[1] > 0 else (g.y < -0.74))
        rgb += c["cream"] * (dash * s.hero_light * alive * 1.2)[:, None]
    st["words"] = [word for word in st["words"] if word[0] < 1.2]
    if rug > 0.05 and h.shine > 0.02:
        line = 0.30 * st["shake"] * np.sin(st["clock"] * 25)
        both = front * (np.abs(g.x) > 0.74) * np.clip((0.17 - np.abs(g.y - line)) * 16, 0, 1)
        fringe = st["ends"] * st["weft"] * (0.35 + 0.65 * st["shake"])
        rgb += c["cream"] * ((both + 0.8 * fringe) * h.shine * rug * s.hero_light)[:, None]
