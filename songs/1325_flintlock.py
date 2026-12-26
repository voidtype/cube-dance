"""Inside the lock of an old pistol. A brass hammer as big as the front face is drawn back click by
click over the grey mist of first light, a white chip of flint in its jaw, and the ratchet lights up
tooth by tooth behind it. The voice polishes the brass and turns the mist to dawn. The drop lets go:
the hammer slams down in a scrape of white sparks, the pan flashes orange, everything holds its
breath, and a bar of fire goes the length of the cube, trailing smoke rings. Then it's a duel: a shot
for every other beat, along the barrel, in from both posts, up all four, or straight at the crowd."""
import math

import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pistols At Dawn - Culture Shock Remix", "artist": "Seinabo Sey/Culture Shock", "bpm": 174, "seconds": 322}
SWATCHES = {"mist": "#7f8aa6", "dawn": "#ff6a7a", "brass": "#ffa526", "spark": "#fff6e4", "fire": "#ff4a08",
            "smoke": "#8d7fc0"}
NAMES = ("mist", "dawn", "brass", "spark", "fire", "smoke")
MIST, DAWN, BRASS, SPARK, FIRE, SMOKE = range(6)
DOWN, CLICK, FULL = 30.0, 7.5, 16  # degrees: where the hammer rests, each click, and how many


def frac(v):
    return v - np.floor(v)


def apart(a, b):
    """Degrees between two directions, signed."""
    return (frac((a - b) / 360 + 0.5) - 0.5) * 360


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    turn = np.degrees(np.arctan2(y, x)).astype(np.float32)
    other = np.degrees(np.arctan2(y, -x)).astype(np.float32)
    strike = [np.sqrt(np.square(x - k) + np.square(y - 0.55) + np.square(z - 1)).astype(np.float32) for k in (1, -1)]
    pan = np.sqrt(np.square(np.abs(x) - 1) + np.square(y + 1) + np.square(z - 1)).astype(np.float32)
    face = z > 0.75
    ways = ((x, -x), (1 - 2 * np.abs(x), 2 * np.abs(x) - 1), (y, y), (z, -x))
    return {"hero": Hero("voice", 250, 1100), "score": Score(), "y": y, "turns": (turn, other), "strike": strike,
            "pan": pan, "face": face, "near": np.where(face, 1.0, 0.35 + 0.2 * z).astype(np.float32),
            "grain": at.grain, "lane": at.lane.astype(np.float32), "ways": ways, "ring": np.hypot(x, y) + 9.0 * ~face,
            "wave": (2.2 * x + 1.5 * z, 4.3 * x - 2.0 * z, 6.0 * x + 3.0 * z + 4 * y),
            "ink": np.zeros((len(NAMES), cube.n), np.float32),
            "cock": 0, "slow": 0.0, "angle": DOWN, "tick": 0.0, "voice": 0.0, "dawn": 0.0, "bank": 0.0, "war": 0.0,
            "go": 99.0, "shots": [], "scrapes": [], "rings": [], "count": 0, "was": "", "side": 0, "shut": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    drive, storm, crowd = float(s.drive), float(s.storm), st["near"]
    ink = st["ink"]
    ink.fill(0)
    if f.discontinuity:
        for name in ("shots", "scrapes", "rings"):
            st[name].clear()
        st.update(go=99.0, war=0.0, cock=0)

    def ease(name, to, up, down=None):
        st[name] += float(to - st[name]) * (1 - math.exp(-beats / (up if to > st[name] else down or up)))

    # Where the next chorus is, and the moment it lands
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else ""
    togo = float(s.togo)
    if song and kind != "chorus" and song.next_phrase and song.next_phrase.kind == "chorus":
        togo = min(togo, float(song.next_phrase_in or 0.0) / s.span)
    landed = s.drop or (kind == "chorus" and st["was"] not in ("chorus", "") and f.energy > 0.15 and st["go"] > 20)
    st["was"] = kind
    build = float(np.clip(1 - togo / 14, 0, 1)) if togo < 14 else 0.0
    st["go"] = min(99.0, st["go"] + beats)
    if landed:
        st["go"], st["war"], st["count"] = 0.0, 1.0, 0
        st["shots"].clear()
        st["scrapes"] = [[0.0, 0], [0.0, 1]]
    go = st["go"]
    ease("war", float(storm > 0.4 and build == 0), 0.5, 1.5)
    war = st["war"]
    fighting = war > 0.4 and go > 1.8

    # --- the hammer: a click a beat, right back, then let down gently. In a fight it snaps.
    if fighting:
        if ear.beat:
            st["count"] += 1
            if st["count"] % 2:
                ways = st["ways"][int(s.scene + 2 * (s.drops - 1)) % 4]
                st["shots"] = st["shots"][-2:] + [[0.0, ways[st["count"] // 2 % 2]]]
                st["cock"] = 0
            else:
                st["cock"] = 10
        if ear.snap:
            st["side"] ^= 1
            st["scrapes"] = st["scrapes"][-2:] + [[0.0, st["side"]]]
            st["rings"] = st["rings"][-2:] + [0.0]
    elif go < 1.8:
        st["cock"] = 0
    else:
        st["slow"] += beats
        if ear.beat and drive > 0.3 or st["slow"] > 2:
            st["slow"] = 0.0
            st["cock"] = 0 if st["cock"] >= FULL and build == 0 else min(FULL, st["cock"] + (2 if build else 1))
            st["tick"] = 1.0
    goal = DOWN + CLICK * st["cock"]
    quick = 0.10 if goal > st["angle"] else 0.12 if war > 0.4 or go < 2 else 1.2
    ease("angle", goal, quick)
    st["tick"] *= math.exp(-beats / 0.25)
    ease("voice", h.level * h.on, 0.06, 0.4)
    ease("dawn", h.held, 3.0, 6.0)
    voice = st["voice"]

    # --- mist: hard-topped banks sliding over the floor, higher and pinker as she sings
    st["bank"] += beats * (0.10 + 0.08 * drive)
    b = st["bank"]
    top = -0.62 + 0.35 * st["dawn"] - 0.6 * build + 0.16 * np.sin(st["wave"][0] - 3 * b) + 0.10 * np.sin(st["wave"][1] + 4 * b)
    mist = (y < top) * (np.sin(st["wave"][2] - 5 * b) > -0.1) * crowd * (0.40 + 0.15 * float(ear.rumble))
    mist *= alive * (1 - 0.85 * war) * (1 - 0.7 * build)
    ink[MIST] += mist * (1 - 0.7 * st["dawn"])
    ink[DAWN] += mist * 0.9 * st["dawn"]

    # --- the lock itself. After the first shot there are two of them, facing each other.
    for turn in st["turns"] if s.drops and not (fighting and s.scene % 2) else st["turns"][:1]:
        lead = apart(turn, st["angle"])  # degrees ahead of the hammer's middle
        head = np.abs(lead) < 17
        tail = np.abs(np.abs(lead) - 180) < 9
        bright = (0.50 + 0.20 * st["tick"] + 0.55 * voice) * (1 - 0.65 * build) * (1 - 0.35 * war)
        ink[:, head] *= 0.1
        ink[BRASS] += (head | tail) * crowd * bright * alive
        flint = (lead > 10) & (lead < 17)
        ink[SPARK] += flint * crowd * (0.55 + 0.45 * st["tick"]) * alive
        if not fighting:  # the teeth it has gone past
            gone = apart(turn, DOWN)
            teeth = (gone > 0) & (lead < -17) & (gone < 160) & (frac(gone / 15) < 0.5) & st["face"]
            ink[BRASS] += teeth * (0.28 + 0.5 * st["tick"]) * alive * (1 - 0.8 * build)

    # --- letting go: sparks, the pan, a held breath
    if go < 1.8:
        if go > 1.35:
            ink *= 0.03
    scrapes = []
    for one in st["scrapes"]:
        one[0] += beats
        age = one[0]
        if age < 2:
            first = go < 1.8
            out = st["strike"][one[1]]
            reach = (2.6 if first else 1.5) * (1 - math.exp(-age / 0.35))
            thrown = (st["grain"] > (0.45 if first else 0.62)) & (out < reach) & (out > reach - (1.6 if first else 0.8))
            ink[SPARK] += thrown * ((1.2 if first else 0.95) * math.exp(-age / 0.55) * (go < 1.35 or go > 1.8))
            scrapes.append(one)
    st["scrapes"] = scrapes
    if 0.35 < go < 1.35:
        size = 1.7 * math.sin(math.pi * min(1.0, (go - 0.35) / 1.0) ** 0.6)
        flash = st["pan"] < size
        ink[:, flash] *= 0.15
        ink[FIRE] += flash * 1.1
        ink[SPARK] += (st["pan"] < 0.35 * size) * 0.8

    # --- shots: a white tip, a yard of fire, then smoke in rings
    if landed:
        st["due"] = True
    if go >= 1.8 and st.get("due"):
        st["due"] = False
        st["shots"] = [[0.0, st["ways"][0 if s.drops < 2 else 1][0]]]
    shots = []
    for one in st["shots"]:
        one[0] += beats
        if one[0] > 3.6:
            continue
        shots.append(one)
        behind = -1.05 + 1.7 * one[0] - one[1]
        fade = max(0.0, 1 - one[0] / 3.6)
        body = (behind > 0) & (behind < 1.15)
        ink[:, body] *= 0.25
        licks = frac(one[1] * 2.5 + st["lane"] - 2 * one[0]) < 1.25 - 0.75 * behind
        ink[FIRE] += body * licks * (1.15 - 0.55 * behind) * alive
        ink[BRASS] += ((behind > 0) & (behind < 0.45)) * 0.22 * alive
        ink[SPARK] += ((behind > 0) & (behind < 0.13)) * 0.9 * alive
        puffs = (behind > 1.3) & (behind < 3.0) & (frac(behind * 2.4) < 0.4)
        ink[SMOKE] += puffs * crowd * 0.55 * fade * alive
    st["shots"] = shots
    st["rings"] = [a + beats for a in st["rings"] if a < 2]
    for age in st["rings"]:  # a smoke ring opens over the front face on the snare
        ink[SMOKE] += (np.abs(st["ring"] - 0.92 - 0.28 * age) < 0.05 + 0.03 * age) * 0.85 * (1 - age / 2.05) * alive
    # The bass sits in the breech: the floor corners of the front burn low
    if fighting:
        ink[FIRE] += (st["pan"] < 0.15 + 0.55 * float(ear.rumble)) * 0.45 * float(ear.rumble) * war

    ink *= float(0.25 * s.light + 0.75 * s.hero_light)
    rgb += ink.T @ np.stack([c[k] for k in NAMES])
