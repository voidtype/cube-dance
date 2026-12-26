"""A giant tortoise that lost a century. A dark olive dome sits on the floor, its rings of growth lit thinly
like a sawn stump, and very slowly it lifts one front foot. By the time the foot comes down, the seasons
have whipped round the roof square above: white, green, amber and bare blue, one to a side. The dome's rings
are its years: each beat grows a new one from the middle in the colour of the season overhead, and pushes the
old ones out. At the drop the years go by so fast the roof fuses into one pale band, the rings spread out
from the shell over the entire frame, and the feet stamp, left on the kick and right on the snare. Then the
tortoise finally looks up: a gold eye opens in the middle of the front beam, follows the tune and blinks. After the
second drop time runs backwards and the rings close in.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lost Time", "artist": "Technimatic", "bpm": 174, "seconds": 333}
SWATCHES = {"olive": "#4a5204", "winter": "#dfe8ff", "spring": "#1fc43a", "amber": "#ff7a00", "bare": "#1650ff",
            "pale": "#ffe9bd", "gold": "#ff9a00"}
SEASONS = ("winter", "spring", "amber", "bare")
GAP = 0.27  # metres from one ring to the next


def setup(cube):
    at = Place(cube)
    X, Y, Z = np.asarray(cube.xyz, np.float32).T
    # A squashed dome, its middle on the floor and a little towards the crowd
    out = np.sqrt(np.square(X) + np.square((Y + 1.45) * 1.05) + np.square(Z - 0.55))
    front = at.z > 0.72
    return {"hero": Hero("lead", 290, 1200), "score": Score(fade=False), "at": at, "out": out.astype(np.float32),
            "roof": at.up > 0.88, "front": front, "foot": front & (np.abs(at.x) > 0.72) & (at.up < 0.62),
            "beam": front & (at.up > 0.88), "right": at.x > 0, "x": at.x.astype(np.float32),
            "y": at.up.astype(np.float32), "around": at.around.astype(np.float32),
            "grow": 0.0, "goal": 0.0, "year": 0.0, "stomp": np.zeros(2), "eye": 0.0, "look": 0.0, "lift": 0.0,
            "blink": 9.0, "wide": 0.0, "dust": np.zeros(2)}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stomp"][:] = 0
        st["wide"] = st["eye"] = 0.0
    alive = min(1.0, 3 * f.energy)
    fast = s.drops > 0 and s.drive > 0.45 and s.togo > 8
    back = -1.0 if s.drops >= 2 else 1.0
    tense = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    if s.drop:
        st["wide"], st["eye"], st["blink"] = 0.4, 0.0, 9.0
    st["wide"] += (float(fast) - st["wide"]) * (1 - np.exp(-beats / (0.8 if fast else 4.0)))
    wide = st["wide"]
    pal = np.stack([c[k] for k in SEASONS]).astype(np.float32)

    # --- the years: rings that grow from the middle of the shell -------------------------------
    if ear.beat:
        st["goal"] += 1.0
    elif s.drive < 0.3:
        st["goal"] += beats * 0.12
    st["goal"] = min(st["goal"], st["grow"] + 2)
    st["grow"] += (st["goal"] - st["grow"]) * (1 - np.exp(-beats / 0.22))  # each one shoves the rest out
    if st["grow"] > 4000:
        st["grow"] -= 4000
        st["goal"] -= 4000
    ring = st["out"] / GAP - back * st["grow"]
    age = np.floor(ring)
    part = ring - age
    thick = 0.20 + (0.06 + 0.16 * ear.thump) * wide + 0.06 * s.drive
    rings = np.clip((thick / 2 - np.abs(part - 0.5)) * 14, 0, 1)
    edge = 1.75 * (0.75 + 0.25 * tense) + 2.3 * wide  # the shell's rim, or the whole frame
    shell = np.clip((edge - st["out"]) * 9, 0, 1)
    which = (np.floor(age / 4).astype(int)) % 4  # four rings to a season
    tint = pal[which] * (0.35 + 0.65 * wide) + c["olive"] * (0.65 * (1 - wide))
    rgb += tint * (rings * shell * (0.42 + 0.33 * wide + 0.25 * ear.thump * s.drive))[:, None]
    rim = np.clip(1.5 - np.abs(st["out"] - edge) / 0.05, 0, 1) * (1 - wide)
    dome = shell * (1 - wide) * (0.07 + 0.22 * ear.thump * s.drive)
    rgb += c["olive"] * (dome + 0.8 * rim)[:, None]

    # --- the roof: a year going round -----------------------------------------------------------
    st["year"] = (st["year"] + beats * back * (0.016 + 0.05 * s.drive + 0.10 * (1 - tense))) % 1.0
    turn = (st["around"] + 0.125 + st["year"]) % 1.0 * 4
    season = pal[turn.astype(int) % 4]
    crack = np.clip((np.abs(turn % 1.0 - 0.5) - 0.40) * 40, 0, 1)  # a dark gap between two seasons
    roof = st["roof"] * (1 - 0.95 * crack)
    rgb *= (1 - st["roof"] * 0.9)[:, None]
    rgb += season * (roof * (1 - wide) * tense * (0.40 + 0.25 * ear.crack * s.drive))[:, None]
    if wide > 0.02:
        band = st["roof"] * (g.z > 0.72) * (np.abs(st["x"]) > 0.55 * st["eye"])
        band = band + st["roof"] * (g.z <= 0.72) * 0.15
        rgb += c["pale"] * (band * wide * (0.30 + 0.30 * ear.crack + 0.12 * ear.rumble))[:, None]

    # --- the feet ---------------------------------------------------------------------------------
    st["lift"] = (st["lift"] + beats / 16) % 2.0  # one slow step every sixteen beats, left then right
    st["stomp"] *= np.exp(-beats / 0.45)
    if fast:
        if ear.beat and ear.beats % 2 == 0 or ear.kick and not ear.snap:
            st["stomp"][0] = 1.0
        if ear.snap:
            st["stomp"][1] = 1.0
    phase = st["lift"] % 1.0
    slow = np.sin(np.pi * min(phase / 0.92, 1.0)) ** 2
    for k in range(2):
        mine = st["foot"] & (st["right"] == bool(k))
        high = (0.24 * slow * (int(st["lift"]) == k)) * (1 - wide) + 0.26 * (1 - st["stomp"][k]) * wide
        toes = np.clip((st["y"] - high) * 30, 0, 1) * np.clip((high + 0.30 - st["y"]) * 30, 0, 1) * mine
        rgb *= (1 - mine * (st["y"] < high + 0.36) * 0.92)[:, None]
        rgb += (c["olive"] * 1.2 + c["pale"] * 0.55 * st["stomp"][k]) * (toes * (0.65 + 0.5 * st["stomp"][k]))[:, None]

    # --- the eye, on top ----------------------------------------------------------------------------
    awake = fast and s.since > 3
    st["eye"] += (float(awake) - st["eye"]) * (1 - np.exp(-beats / (1.5 if awake else 1.0)))
    st["blink"] += beats
    if awake and ear.beat and ear.beats % 16 == 0:
        st["blink"] = 0.0
    if h.on:
        st["look"] += ((h.pitch - 0.4) * 0.5 - st["look"]) * (1 - np.exp(-f.dt / 0.08))
    if st["eye"] > 0.02:
        lid = abs(np.cos(np.pi * min(st["blink"], 1.0)))
        off = np.abs(st["x"])
        open_ = 0.5 * st["eye"] * lid * (0.85 + 0.15 * h.level)
        white = np.clip((open_ - off) * 30, 0, 1) * st["beam"]
        pupil = np.clip((0.09 - np.abs(st["x"] - np.clip(st["look"], -0.24, 0.24))) * 40, 0, 1)
        rgb *= (1 - white)[:, None]
        rgb += c["gold"] * (white * (1 - pupil) * (0.8 + 0.4 * h.level))[:, None]
    rgb *= alive * (0.55 + 0.45 * tense)
