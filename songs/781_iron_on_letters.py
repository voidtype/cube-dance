"""Five letters made only of straight strokes, one to a face, like iron-on transfers on a T-shirt: D, A, N, C, E
in cherry, sky and mustard. While the choir sings alone, every syllable presses one more stroke on, white hot,
then cooling to its colour; a clap gets under the corner and peels the finished letter off front and
back, and the next one is started on the sleeves. When the bass comes in the strokes shake loose and tumble round their squares, then
land as letters with legs: hips stay on the posts and the feet swing in along the floor on the beat, front and
back against left and right. The second time every limb has a different colour.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "D.A.N.C.E.", "artist": "Jus†ice", "bpm": 113.0, "seconds": 242}
SWATCHES = {"cherry": "#ff0a35", "sky": "#0f9dff", "mustard": "#ffae00", "hot": "#fff4e0"}
KNOBS = {"kick": Knob(1.0, 0.0, 1.3), "ink": Knob(1.0, 0.2, 1.3)}
PADS = {"dance": Pad("fire", "cherry"), "peel": Pad("fire", "hot")}
STROKES = 4


def strokes(letter, u, v):
    """The four presses of the iron that make a letter, as (lights, 4), from the outside of a face."""
    left, right, top, foot = u < -0.72, u > 0.72, v > 0.72, v < -0.72
    bar, gap = np.abs(v) < 0.10, np.abs(v) < 0.24
    if letter == 0:  # D, with its two right corners cut off
        parts = left, top & ~left & (u < 0.70), right & (np.abs(v) < 0.70), foot & ~left & (u < 0.70)
    elif letter == 1:  # A, open at the bottom, the bar standing clear on both legs
        parts = left & ~gap, top & ~left & ~right, right & ~gap, (left | right) & bar
    elif letter == 2:  # N, its slope caught at two corners
        slope = (np.abs(u + v) < 0.55) & (top | foot)
        parts = left & ~slope, slope & (u < 0), slope & (u > 0), right & ~slope
    elif letter == 3:  # C
        parts = right & (v > 0.5), top & ~right, left & ~top & ~foot, foot | right & (v < -0.5)
    else:  # E
        parts = left & ~gap, top & ~left & (u < 0.6), left & bar, foot & ~left & (u < 0.6)
    return np.stack(parts, 1).astype(np.float32)


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T / 1.34
    out = 1.24 / 1.34
    faces = []
    for skin, u, v in ((z > out, x, y), (x > out, -z, y), (z < -out, -x, y), (x < -out, z, y), (y > out, x, -z)):
        i = np.flatnonzero(skin)
        u, v = u[i], v[i]
        # how far round the square, 0 to 4, clockwise from the top left
        lap = np.where(np.abs(v) >= np.abs(u), np.where(v > 0, (u + 1) / 2, 2 + (1 - u) / 2),
                       np.where(u > 0, 1 + (1 - v) / 2, 3 + (v + 1) / 2)) % 4
        faces.append({"i": i, "u": u, "v": v, "lap": lap, "ink": [strokes(k, u, v) for k in range(5)]})
    return {
        "hero": Hero("voice", 280, 1500), "score": Score(fade=False), "faces": faces,
        "fast": 0.0, "slow": 0.0, "heard": 0.0, "all": 0.0,
        "dance": False, "dances": 0, "since": 99.0, "beats": 0, "kick": 0.0, "side": 0, "alive": 0.0,
        "face": 0, "letter": 0, "done": 0, "hot": np.zeros(STROKES), "peel": -1.0, "wait": 0.0, "old": [], "word": 0, "turned": 9.0,
    }


def surge(f, st, b):
    """True when the bass walks in: suddenly twice what it was, and half of all the sound there is."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32 or f.dt <= 0:
        return False
    mono = np.mean(wave, axis=1, dtype=np.float64)
    total = np.cumsum(mono)
    n = len(total) // 16
    low, loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n)))), float(np.sqrt(np.mean(mono * mono)))
    st["fast"] += (low - st["fast"]) * (1 - np.exp(-b / 0.7))
    st["all"] += (loud - st["all"]) * (1 - np.exp(-b / 0.7))
    came = st["heard"] > 16 and st["fast"] > 1.75 * st["slow"] and st["fast"] > 0.55 * st["all"] > 0.02
    st["slow"] += (low - st["slow"]) * (1 - np.exp(-b / 14))
    st["heard"] += b
    return came


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(dance=False, dances=0, since=99.0, done=0, peel=-1.0, old=[], fast=0.0, slow=0.0, heard=0.0, turned=9.0)
        st["hot"][:] = 0
    st["alive"] += (min(1.0, 5 * f.energy) - st["alive"]) * (1 - np.exp(-b))
    inks = c["cherry"], c["sky"], c["mustard"]
    power = st["alive"] * f.knob["ink"]
    st["since"] += b
    st["wait"] += b
    st["turned"] += b
    if ((surge(f, st, b) or s.drop) and (not st["dance"] or st["since"] > 64) and st["since"] > 8) or f.pad["dance"].pressed:
        st.update(dance=True, since=0.0, dances=st["dances"] + 1, beats=0, side=0, word=st["letter"], turned=0.0)
    elif st["dance"] and s.calm > 8 and st["since"] > 16:
        st.update(dance=False, done=0, wait=0.0, peel=-1.0)
        st["hot"][:] = 0
    if ear.beat:
        st["beats"] += 1
        st["kick"] = 1.0
        st["side"] ^= 1
        if st["dance"] and st["beats"] % 4 == 0:
            st["word"], st["turned"] = (st["word"] + 1) % 5, 0.0
    st["kick"] *= np.exp(-b / 0.45)

    if not st["dance"]:
        # --- the ironing board: one letter, one face, a stroke for every syllable ----------------------
        press = h.note or st["wait"] > 1.9 and ear.beat
        if press and st["peel"] < 0 and st["done"] < STROKES:
            st["hot"][st["done"]] = 1.0
            st["done"] += 1
            st["wait"] = 0.0
        rip = st["done"] == STROKES and st["wait"] > 0.9 and (ear.snap or ear.beat or st["wait"] > 4)
        if (rip or f.pad["peel"].pressed) and st["peel"] < 0:
            st["peel"] = 0.0
        if st["peel"] >= 0:
            st["peel"] += b / 0.8
            if st["peel"] >= 1:
                st.update(peel=-1.0, done=0, wait=0.0, letter=(st["letter"] + 1) % 5, face=1 - st["face"])
        st["hot"] *= np.exp(-b / 0.5)
        on = (np.arange(STROKES) < st["done"]) * (0.62 + 0.38 * h.level)
        ink = inks[st["letter"] % 3]
        for one in st["faces"][st["face"]:4:2]:  # on the front and the back of the shirt, or on both sleeves
            art, i = one["ink"][st["letter"]], one["i"]
            stay, curl = 1.0, 0.0
            if st["peel"] >= 0:  # from the bottom right corner up, the curl showing its white back
                gone = (one["v"] - one["u"]) / 2 - (2.3 * st["peel"] - 1.15)
                stay, curl = np.clip(gone * 25, 0, 1), np.clip(1.5 - np.abs(gone) / 0.08, 0, 1)
            rgb[i] += ink * ((art @ on.astype(np.float32)) * stay * power)[:, None]
            rgb[i] += c["hot"] * ((art @ st["hot"].astype(np.float32)) * stay * power * 0.9 + curl * power)[:, None]
        # The next bare shirt waits: only its four corners, dim
        for nxt in st["faces"][1 - st["face"]:4:2]:
            pin = (np.abs(nxt["u"]) > 0.76) & (np.abs(nxt["v"]) > 0.76)
            rgb[nxt["i"]] += inks[(st["letter"] + 1) % 3] * (pin * (0.10 + 0.35 * st["kick"] * s.drive) * power)[:, None]
        return

    # --- dancing -----------------------------------------------------------------------------------
    second = st["dances"] % 2 == 0
    phrase = int(st["since"] // 32)
    loose = st["since"] < 4 or (phrase + second) % 3 == 2
    step = 1 - st["kick"] ** 2  # moves on the hit, then rests
    inkpot = np.stack((*inks, c["hot"]))
    for k, one in enumerate(st["faces"][:4]):
        pair = k % 2 == st["side"]
        i, u, v = one["i"], one["u"], one["v"]
        letter = (st["word"] + k) % 5
        glow = power * (0.95 if pair else 0.055)
        if loose:
            # Four bars tumble round the square, one side to a beat, each to its own count
            way = 1 if k % 2 else -1
            paint = np.zeros((len(i), 4), np.float32)
            for n in range(3):
                at = way * (st["beats"] - 1 + step) * (1, 0.5, 1)[n] + (0, 1.6, 2)[n]
                off = np.abs((one["lap"] - at + 2) % 4 - 2)
                bar = np.clip((0.36 - off) * 30, 0, 1)
                paint[:, (n + k) % 3] += bar * power * (0.9 if pair else 0.45)
                tip = np.clip(1.5 - np.abs(off - 0.34) / 0.03, 0, 1) * st["kick"]
                paint[:, 3] += tip * power * 0.8
            rgb[i] += paint @ inkpot
            continue
        art = one["ink"][letter]
        swing = st["kick"] * f.knob["kick"] if pair else 0.0
        upper = v > -0.06
        body = art * upper[:, None] if swing > 0.2 else art
        fresh = np.exp(-st["turned"] / 0.4)
        if second:
            tones = np.stack([inks[(n + letter) % 3] for n in range(STROKES)])
        else:
            tones = np.repeat(inks[letter % 3][None], STROKES, 0)
        light = body @ ((tones + c["hot"] * 0.6 * fresh) * glow)
        if swing > 0.2:  # one leg swings across the floor, the other stands. They swap every other beat.
            lead = (st["beats"] // 2 + k // 2) % 2
            low = np.maximum(-v, 0)
            for leg, way in enumerate((1, -1)):
                reach = 1.25 * swing if leg == lead else 0.0
                off = np.abs(u + way * 0.86 - way * reach * low) / np.sqrt(1 + reach * reach)
                limb = np.clip((0.17 - off) * 40, 0, 1) * ~upper
                tone = inks[(letter + 1 + leg) % 3] if second else inks[letter % 3]
                shoe = (v < -0.72) * (leg == lead)
                light += tone * (limb * glow * 1.05)[:, None] + c["hot"] * (limb * shoe * glow * 0.7)[:, None]
        rgb[i] += light
    # The voice still sings the word: its letter stands on the roof
    top = st["faces"][4]
    rgb[top["i"]] += c["hot"] * (top["ink"][st["word"]].max(1) * h.level * h.shine * power * 0.45 * (not loose))[:, None]
    f.light("dance", inks[st["word"] % 3], 0.3 + 0.7 * st["kick"])
