"""How many people does it take to reach round a very old tree? The cube is the trunk, dark umber bark in
crooked upright ridges, and two lamplit arms set out from the middle of the front, one each way. Verse by verse
another person takes a hand (copper, cream, red wool), so the line creeps round the sides towards the back.
Every sung word raises a hand up each front post and sends a warm squeeze out to the fingertips, the kick thumps up
through the roots and the snare lights the clasped hands. In a chorus the fingertips touch behind the tree, the closed
ring is lifted to the roof and dances round, and the trunk under it fills with honey light, one growth ring a beat.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Throw Your Arms Around Me", "artist": "Hunters & Collectors", "bpm": 112.97, "seconds": 233}
SWATCHES = {"umber": "#6b2a0c", "copper": "#ff6a1c", "cream": "#ffdca0", "wool": "#e01c22", "honey": "#ffa010",
            "lamp": "#fff0cc"}
PEOPLE = 16  # in the whole ring, eight each way


def setup(cube):
    g = Place(cube)
    turn = (g.around - 0.25 + 0.5) % 1.0 - 0.5  # 0 in the middle of the front, half a turn at the back
    away = np.abs(turn) * 2
    wander = 0.9 * np.sin(2.3 * g.y + 1.0) + 0.5 * np.sin(5.1 * g.y + 9 * turn)
    ridge = np.sin(2 * np.pi * 14 * turn + 2.2 * wander)
    body = turn * PEOPLE
    joint = np.abs((body + 0.5) % 1.0 - 0.5)  # 0 where two hands meet
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "at": g, "turn": turn, "away": away,
            "ridge": np.clip(ridge * 5 - 4.0, 0, 1).astype(np.float32),
            "deep": np.clip(ridge * 5 - 2.6, 0, 1).astype(np.float32),
            "joint": joint, "words": [], "reach": 0.3, "fill": 0.0, "ring": 0.0, "step": 0.0, "goal": 0.0, "lift": -1.0,
            "face": (g.z > 0.6) & g.post,
            "grow": [], "raise": 0.0, "hold": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["words"].clear(), st["grow"].clear()
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    # Who is here: one more each side as the song goes on, everyone in a chorus
    chorus = s.storm > 0.6
    gone = f.track.progress if f.track and f.track.progress is not None else min(1.0, s.opened / 400)
    joined = 3 + int(np.clip(gone * 5.5, 0, 3))
    near = float(np.clip((6 - s.togo) / 5, 0, 1)) if not chorus else 0.0  # holding back before a chorus
    ease("hold", near, 0.4)
    hold = 1 - 0.72 * st["hold"]
    ease("reach", 1.08 if chorus else joined / 8 * (1 - 0.45 * st["hold"]), 0.7 if chorus else 1.2, 1.5)
    ease("ring", float(chorus), 0.5, 2.0)
    ease("fill", 1.15 if chorus else 0.0, 0.7, 2.5)
    ring, fill = st["ring"], st["fill"]

    # The ring steps round one person at a time once it has closed
    if ear.beat and chorus:
        st["goal"] += 1.0 if (s.scene // 1) % 2 == 0 else -1.0
        st["grow"] = st["grow"][-3:] + [0.0]
    st["step"] += (st["goal"] - st["step"]) * (1 - np.exp(-beats / 0.16))

    # --- bark, and the thump in the roots ---
    away, up = st["away"], g.up
    bark = st["ridge"] * (0.38 + 0.25 * ear.rumble) * (0.45 + 0.55 * (1 - up))
    root = np.clip((0.12 + 0.62 * ear.thump - up) * 9, 0, 1) * ear.thump * s.drive
    rgb += c["umber"] * (bark * alive * hold * (1 - 0.6 * ring))[:, None]
    rgb += c["copper"] * (st["ridge"] * root * 0.75 * hold * (1 - 0.5 * ring))[:, None]

    # --- honey light from the inside, a growth ring a beat ---
    if fill > 0.02:
        front = np.clip((fill - up) * 8, 0, 1)
        glow = 0.30 + 0.20 * ear.rumble
        for k in range(len(st["grow"])):
            st["grow"][k] += beats
            glow = glow + 0.75 * np.clip(1 - np.abs(up - 0.62 * st["grow"][k]) / 0.13, 0, 1)
        rgb += c["honey"] * (st["deep"] * front * np.minimum(glow, 1.1) * alive)[:, None]

    # --- the people ---
    reach = st["reach"] + 0.03 * h.level * (1 - ring)
    swing = st["step"] / PEOPLE
    if ring > 0.02 or st["step"] % 1 > 0.01:
        body = (st["turn"] - swing) * PEOPLE
        joint = np.abs((body + 0.5) % 1.0 - 0.5)
    else:
        body, joint = st["turn"] * PEOPLE, st["joint"]
    who = np.floor(body + 1000).astype(int) % 3
    there = np.clip((reach - away) * 26, 0, 1)
    # Arms low round the roots. In a chorus the ring is lifted over everybody's heads
    ease("lift", 1.0 if chorus else -1.0, 0.55, 1.2)
    band = np.clip((0.24 - np.abs(g.y - st["lift"])) * 12, 0, 1)
    arms = there * band * np.clip((joint - 0.05) * 25, 0, 1)
    coat = np.stack((c["copper"], c["cream"] * 0.85, c["wool"]))
    warm = (0.42 + 0.22 * ear.rumble + 0.25 * ring) * hold * alive
    rgb *= (1 - 0.75 * arms)[:, None]
    rgb += coat[who] * (arms * warm)[:, None]
    # Snare: every pair of clasped hands
    hands = np.clip((0.17 - joint) * 14, 0, 1) * there * band
    rgb += c["lamp"] * (hands * ear.crack * (0.35 + 0.65 * s.drive) * hold)[:, None]

    # --- each word squeezes its way out from the front ---
    if h.note:
        st["words"] = st["words"][-4:] + [[0.0, 0.6 + 0.4 * h.level]]
    squeeze = np.zeros(g.n, np.float32)
    for w in st["words"]:
        w[0] += beats
        squeeze += np.clip(1 - np.abs(away - 0.42 * w[0]) / 0.09, 0, 1) * w[1] * np.exp(-w[0] / 2.2)
    heart = np.clip((0.10 + 0.13 * h.level - away) * 20, 0, 1) * h.level
    rgb += c["cream"] * (there * band * np.minimum(0.6 * squeeze + 0.5 * heart, 0.8) * hold * alive)[:, None]
    # A hand raised up each front post, as high as the singing is loud
    ease("raise", h.level, 0.12, 0.7)
    top = -0.75 + 1.45 * st["raise"]
    arm = st["face"] * np.clip((top - g.y) * 9, 0, 1) * (1 - ring)
    palm = np.clip((g.y - top + 0.30) * 9, 0, 1)[:, None]
    rgb += (c["wool"] * 0.65 * (1 - palm) + c["lamp"] * 0.9 * palm) * (arm * hold * alive)[:, None]
    # Fingertips, feeling for the next hand
    tips = np.clip(1 - np.abs(away - reach + 0.02) / 0.035, 0, 1) * (1 - ring) * band
    rgb += c["lamp"] * (tips * (0.55 + 0.45 * ear.thump) * alive)[:, None]
    # The touch itself runs back round to the front as the chorus lands
    if s.since < 3:
        rush = np.clip(1 - np.abs(away - (1 - s.since * 0.5)) / 0.14, 0, 1)
        rgb += c["lamp"] * (rush * 0.9 * alive)[:, None]
