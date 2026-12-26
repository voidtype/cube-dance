"""Two people folding a big white sheet, who have done it a thousand times. The honey one stands in the left
posts and the dove-blue one in the right, with the cotton stretched between them on the front. They shake it,
halve it, walk in along the rails until their hands touch in the middle, and step back out holding something
smaller. Every sung syllable runs from both hands into the cloth as a little warmth and a little blue. In the
chorus the sheet is thrown wide open and billows. At the last one it's only a hand wide, they stay together
holding it, and their two colours soak through everything from either side and meet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "When You Say Nothing At All", "artist": "Ronan Keating", "bpm": 174, "seconds": 255}
SWATCHES = {"cotton": "#fff4e6", "honey": "#ff9a1f", "dove": "#4f8dff"}

# How big the cloth is after each fold: how wide, how far down it hangs, how far back it reaches
FOLDS = np.array([(1.1, -1.1, 0.1), (1.1, 0.05, 0.5), (0.56, 0.45, 0.6), (0.3, 0.6, 0.6)])


def setup(cube):
    at = Place(cube)
    pick = {k: getattr(at, k).astype(np.float32) for k in ("x", "y", "z")}
    front = np.where(pick["z"] > 0, 1.0, 0.0).astype(np.float32)
    far = np.abs(pick["x"])
    return {"hero": Hero("voice", 220, 1200), "score": Score(fade=False), "n": cube.n, **pick, "front": front,
            "left": (pick["x"] < 0), "far": far,
            # The outside of a post is the person, the strips on the inside of it are the edge of the cloth
            "person": (far > 0.9) & (pick["z"] > 0.9), "edge": far < 0.8, "mid": far < 0.72,
            "rail": np.abs(pick["y"]) > 0.7,
            "step": 0.0, "fold": 0, "cloth": FOLDS[0].copy(), "billow": 0.0, "roll": 0.0, "touch": 9.0,
            "words": [], "soak": 0.0, "apart": 0.85, "hush": 1.0, "met": False}


def smooth(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, z, far, front = st["x"], st["y"], st["z"], st["far"], st["front"]
    if f.discontinuity:
        st["words"], st["touch"], st["step"], st["met"] = [], 9.0, 0.0, False
    alive = min(1.0, 3.5 * f.energy)
    last = s.drops >= 2 and s.storm > 0.25

    # --- the dance: shake, halve, walk in, touch, back out ---
    st["step"] += beats * (alive > 0.15) / (24 if s.storm > 0.5 else 32)
    st["touch"] += beats
    if s.drop:
        st["step"], st["met"], st["billow"], st["fold"] = 0.0, False, 1.0, 3 if s.drops >= 2 else 0
        st["touch"] = 0.0
    if st["step"] >= 1:
        st["step"] -= 1
        st["met"] = False
    u = st["step"]
    apart = 0.85 - 0.67 * (smooth((u - 0.45) / 0.27) - smooth((u - 0.82) / 0.18))
    if last:
        apart = 0.2 + 0.05 * np.sin(0.4 * f.t)
    elif u > 0.76 and not st["met"]:
        st["met"], st["touch"] = True, 0.0
        st["fold"] = (st["fold"] + 1) % 4
        if st["fold"] == 0:
            st["billow"] = 1.0
    st["apart"] += (apart - st["apart"]) * (1 - float(np.exp(-beats / 0.8)))
    apart = float(st["apart"])
    st["cloth"] += (FOLDS[st["fold"]] - st["cloth"]) * (1 - float(np.exp(-beats / 1.6)))
    wide, hem, deep = (float(v) for v in st["cloth"])
    wide = min(wide, apart + 0.2)           # it only ever reaches from one pair of hands to the other
    st["billow"] = max(st["billow"] * float(np.exp(-beats / 9)), 0.25 + 0.45 * s.storm)
    if ear.snap:
        st["billow"] = min(1.0, st["billow"] + 0.12)
    st["roll"] += beats * (0.10 + 0.16 * st["billow"])
    hush = 0.45 if s.togo < 6 and s.since > 20 else 1.0     # they hold their breath before a chorus
    st["hush"] += (hush - st["hush"]) * (1 - float(np.exp(-beats / (0.3 if s.since < 2 else 1.5))))

    # --- the cloth: soft pleats of light that roll along it ---
    wave = np.sin(7.5 * x + 2.2 * z - 6.28 * st["roll"]) + 0.6 * np.sin(4.1 * y - 3.3 * x + 4.0 * st["roll"])
    pleat = np.clip(0.15 + 0.75 * st["billow"] - 0.25 + 1.5 * wave, 0, 1)
    drop = hem + 0.16 * st["billow"] * np.sin(3.0 * x - 5.0 * st["roll"])
    cloth = np.clip((wide - far) * 12, 0, 1) * np.clip((z - deep) * 8, 0, 1)
    hang = np.clip((y - drop) * 10, 0, 1)
    cloth *= hang * np.where(st["rail"], pleat, 0.75) * st["edge"]
    # what the two of them have already left in it
    mix = np.clip(0.5 + x / (0.55 + 1.2 * abs(wide)), 0, 1)
    tint = np.clip(np.abs(mix - 0.5) * 2, 0, 1) ** 0.8
    white = (cloth * (1 - 0.75 * tint) * (0.62 + 0.38 * s.storm))[:, None]
    rgb += c["cotton"] * white
    own = cloth * 0.7 * tint
    left = own * st["left"]
    right = own * ~st["left"]

    # --- the two of them: their posts, and a tall stripe across the rails once they walk in ---
    breath = 0.62 + 0.30 * h.level + 0.12 * ear.thump * s.drive
    near = np.clip((0.19 - np.abs(far - apart)) * 14, 0, 1) * st["mid"]
    stand = min(1.0, max(0.0, (apart - 0.35) / 0.4))   # the posts are empty once they have walked in
    hands = np.clip((0.2 - np.abs(y - max(hem, -0.35) - 0.12 * np.sin(6.28 * st["roll"]))) * 14, 0, 1) * (far > 0.7)
    home = (0.7 * st["person"] * (y < 0.72) + hands) * stand
    shade = 0.78 + 0.22 * np.sin(5.0 * y - 1.3 * f.t)
    body = np.maximum(near, home) * front * breath * shade
    left += body * st["left"]
    right += body * ~st["left"]

    # --- the singing: each syllable goes from both hands into the middle ---
    if h.note and h.since < 0.02 and alive > 0.2 and (not st["words"] or st["words"][-1][0] > 0.5):
        st["words"] = st["words"][-4:] + [[0.0, h.pitch]]
    word = np.zeros(st["n"], np.float32)
    for one in st["words"]:
        one[0] += beats
        if one[0] < 4:
            here = 0.80 - 0.23 * one[0]
            word += np.clip(1.3 - np.abs(far - here) / 0.11, 0, 1) * (1 - one[0] / 4)
    word = np.minimum(word, 1) * (z > 0.6) * st["mid"] * (0.5 + 0.5 * h.shine)
    left += 0.9 * word * st["left"]
    right += 0.9 * word * ~st["left"]
    rgb += c["cotton"] * (0.30 * word)[:, None]

    # --- the last chorus: the colours soak through everything and meet ---
    st["soak"] += (float(last) - st["soak"]) * (1 - float(np.exp(-beats / (2.0 if last else 6.0))))
    if st["soak"] > 0.01:
        spread = 1.05 - 1.25 * min(1.0, s.since / 14) if last else -0.2
        soaked = np.clip((far - spread) * 4, 0, 1) * front * st["soak"] * np.where(st["rail"], 0.08 + 0.92 * pleat, st["edge"] | st["person"])
        left += 0.75 * soaked * st["left"]
        right += 0.75 * soaked * ~st["left"]
    rgb += c["honey"] * np.minimum(left, 1)[:, None]
    rgb += c["dove"] * np.minimum(right, 1)[:, None]

    # --- hands touching ---
    t = st["touch"]
    if t < 6:
        glow = np.clip(1.5 - np.abs(far - 0.17 * t) / (0.10 + 0.06 * t), 0, 1) * front * st["mid"] * (1 - t / 6) ** 1.5
        rgb += c["cotton"] * glow[:, None]
    rgb *= alive * st["hush"]
    np.clip(rgb, 0, 1, out=rgb)
