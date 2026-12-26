"""A city of idols. Eight fat chrome towers, two shoulder to shoulder on every post, push up out of the floor to
different heights, and a tall ultraviolet eye with a pale pupil floats over each one. In the intro they arrive one
by one, one for each synth note. In the breakdown the chrome goes dark and only the eyes hover. When the sub lands
the eyes shut and all eight towers stand at full height, white, for one beat. Then they slam down like organ keys
and a violet wave runs from every foot across the whole floor and roof. The beat plays the towers a few keys at a
time, and every sixteen beats the ground turns: the city grows out of a wall, hangs from the roof, comes back.
After the second landing there are two cities, one from each side, and their towers mesh like teeth.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "6A - 7 - Synth City", "artist": "Dimension", "bpm": 174, "seconds": 251}
SWATCHES = {"chrome": "#d4eaff", "steel": "#2c62a0", "eye": "#6a00ff", "pupil": "#ecd4ff"}
# Which way the towers grow (0 across the front, 1 up), from which side, and if every other one comes from the far side
GROUNDS = ((1, 1, 0), (0, 1, 0), (1, -1, 0), (0, -1, 0), (1, 1, 1), (0, 1, 1))
FIRST, SECOND = (0, 1, 2, 3), (4, 5, 2, 4, 1)
KEYS = 8


def setup(cube):
    xyz, at = np.asarray(cube.xyz, np.float32), Place(cube)
    grounds = []
    for axis, up, teeth in GROUNDS:
        side = 1 - axis  # the way two neighbours stand next to each other, as seen from the front
        there = (np.abs(xyz[:, side]) > 0.98) & (np.abs(xyz[:, 2]) > 0.98)
        i, j = np.flatnonzero(there), np.flatnonzero(~there)
        who = (xyz[i, 2] < 0) * 4 + (xyz[i, side] > 0) * 2 + (np.abs(xyz[i, side]) > 1.16)
        height = (xyz[i, axis] * up + 1.36) / 2.72
        if teeth:
            height = np.where(who % 2 == 1, 1 - height, height)
        grounds.append((i, who, height.astype(np.float32), j, at.arm[j].astype(np.float32)))
    rng = cube.rng
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "grounds": grounds, "rng": rng,
            "order": np.array([2, 1, 3, 0, 6, 5, 7, 4]), "phase": rng.random(KEYS), "tall": np.zeros(KEYS),
            "goal": np.zeros(KEYS), "speed": np.zeros(KEYS), "lid": np.zeros(KEYS), "glow": np.zeros(KEYS),
            "down": np.zeros(KEYS), "turn": 0, "beat": 0, "jolt": 9.0, "next": 0, "drift": 0.0, "nth": 0, "place": 0.0,
            "chrome": 0.0, "force": 1.0, "hang": 0.0, "on": False, "arrive": Arrival()}


class Arrival:
    """Hears the sub bass land, even when there was a beat all along."""

    def __init__(self):
        self.loudest, self.landed = 1e-3, False
        self.clear()

    def clear(self):
        self.now = self.lately = self.heard = self.rest = 0.0
        self.since = 99.0
        self.recent = []  # what was heard in the last beat and a half

    def hear(self, wave, dt, beats):
        self.heard += beats
        self.since += beats
        if wave is None or len(wave) < 64 or dt <= 0:
            return False
        mono = np.asarray(wave).mean(axis=1)
        low = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))[1:5]) / len(mono)
        loud = float(np.sqrt(np.square(low).sum()))
        self.now += (loud - self.now) * (1 - np.exp(-dt / 0.15))
        self.loudest = max(self.loudest * np.exp(-dt / 400), self.now)
        yes = self.heard > (24 if self.landed else 72) and self.since > 48 and self.now > 2.3 * self.lately and self.now > 0.65 * self.loudest and self.rest < 0.4 * self.now
        self.lately *= np.exp(-dt / 6)
        self.recent.append((self.heard, self.now))
        while self.recent[0][0] < self.heard - 1.5:
            self.lately = max(self.lately, self.recent.pop(0)[1])
        self.rest += (loud - self.rest) * (1 - np.exp(-dt / 1.2))
        if yes:
            self.since, self.landed = 0.0, True
        return yes


def skyline(rng, many):
    """Heights that never look alike: a few very tall, the rest low, and always one of each at the front."""
    tall = 0.14 + 0.24 * rng.random(KEYS)
    tall[rng.permutation(KEYS)[:many]] = 0.60 + 0.16 * rng.random(many)
    front = rng.permutation(4)
    tall[front[0]], tall[front[1]] = 0.74, 0.22
    return tall


def render(f, rgb):
    st, c, rng = f.state, f.colour, f.state["rng"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.5)
    place = getattr(f.track, "elapsed", None) or 0.0
    if f.discontinuity:
        for name in ("tall", "goal", "speed", "lid", "glow", "down"):
            st[name][:] = 0
        st.update(turn=0, jolt=9.0, next=0, chrome=0.0, hang=0.0, on=False)
        st["arrive"].clear()
        if place < st["place"]:  # gone back, so tell the story again
            st["nth"], st["arrive"] = 0, Arrival()
    st["place"] = place
    alive = min(1.0, 3 * f.energy)
    bass = st["arrive"]
    # Only the sub coming back is a landing. A bar without it in the middle of a drop is not.
    landed = bass.hear(f.audio.wave, f.dt, beats) or s.drop and bass.since > 48 and bass.lately < 0.3 * bass.loudest
    if landed:
        bass.since = 0.0
    if landed or s.opened > 160 and bass.rest > 0.75 * bass.loudest:
        st["on"] = True
    elif bass.since > 32 and bass.rest < 0.38 * bass.loudest:
        st["on"] = False
    storm = st["on"]
    hush = bass.heard > 24 and bass.since > 8 and bass.rest < 0.38 * bass.loudest  # the gap before it lands
    still = not storm and (hush or s.calm > 6)
    st["drift"] += beats
    st["jolt"] += beats
    slam = False

    if landed:
        st["nth"] += 1
        st["beat"], slam, st["hang"], st["turn"] = 0, True, 1.0, 0
    elif storm and ear.beat:
        st["beat"] += 1
        slam = st["beat"] % 16 == 0
        if slam:
            path = FIRST if st["nth"] < 2 else SECOND
            st["turn"] = path[st["beat"] // 16 % len(path)]
            st["tall"][:] = 0.95
        else:
            st["jolt"], st["force"] = 0.0, 0.6
        if not slam:  # a chord on the organ: a few keys go down and come back at new heights
            keys = np.append(rng.permutation(4)[:1], 4 + rng.permutation(4)[:1])
            st["down"][keys] = 0.5
            st["goal"][keys] = np.where(st["goal"][keys] > 0.5, 0.2, 0.62) + 0.14 * rng.random(2)
    elif not storm and st["turn"]:
        st["turn"] = 0
        st["tall"][:] = 0
    if slam:
        st["down"][:] = 0.7
        st["goal"][:] = skyline(rng, 5 if storm else 3)
        st["speed"][:] = -3.0
        st["lid"][:] = 0
        st["jolt"], st["force"] = 0.0, 1.0

    # The hero raises towers and opens their eyes
    if h.note:
        count = KEYS if storm or still else int(np.clip(2 + s.opened // 12, 2, 8))
        k = st["order"][st["next"] % count]
        st["next"] += 1
        st["glow"][k] = 1.0
        if not storm:
            st["goal"][k] = 0.22 + 0.42 * rng.random()
    if storm:
        st["glow"] = np.maximum(st["glow"], h.level * 0.7 * (st["goal"] > 0.5))
    st["glow"] *= np.exp(-beats / 1.6)

    # At the landing they all stand at full height for a beat, then go down together
    hang = st["hang"] > 0
    if hang:
        st["hang"] -= beats
        st["tall"][:], st["speed"][:], st["down"][:], st["jolt"] = 1.0, 0.0, 0.7, 0.0
    # Pressed keys fall fast, then spring up past their height and settle
    st["down"] = np.maximum(0, st["down"] - beats)
    pressed = st["down"] > 0
    goal = np.where(pressed, 0.04, st["goal"])
    stiff = np.where(pressed, 60.0, 14.0 if storm else 1.1)
    drag = np.where(pressed, 11.0, 4.6 if storm else 1.7)
    for _ in range(0 if hang else 3):
        st["speed"] += (stiff * (goal - st["tall"]) - drag * st["speed"]) * beats / 3
        st["tall"] = np.clip(st["tall"] + st["speed"] * beats / 3, 0, 1.0)
    awake = ~pressed & (st["goal"] > 0.05) & (not hang)
    st["lid"] += (awake - st["lid"]) * (1 - np.exp(-beats / np.where(awake, 0.5, 0.06)))
    st["chrome"] += ((0.0 if still else 1.0) - st["chrome"]) * (1 - np.exp(-beats / (0.05 if storm else 2.0)))

    i, who, height, ground, arm = st["grounds"][st["turn"]]
    # The sub pushes every tower up a little, and a snare lights a row of windows right across the city
    top = np.minimum(1.0, st["tall"] + (0.10 * min(1.0, bass.now / bass.loudest) if storm and not hang else 0.0))
    # Chrome: wide hard reflections sliding up blue steel, and a bright rim at the top of each tower
    body = np.flatnonzero((height < top[who]) & (top[who] > 0.015))
    w, up = who[body], height[body]
    power = float(st["chrome"] * alive * (0.88 + 0.12 * ear.thump if storm else 0.62 + 0.12 * ear.thump))
    if hang:
        rgb[i] = c["chrome"] * alive
    else:
        slide = (up * 1.9 + st["phase"][w] - 0.09 * st["drift"] - top[w]) % 1.0
        shine = (slide < 0.60) | (up > top[w] - 0.05)
        rgb[i[body]] = np.where((shine | (storm and ear.crack > 0.6))[:, None], c["chrome"] * power, c["steel"] * power).astype(np.float32)

    # Where the towers hit the ground, a violet wave runs from every foot over the floor and the roof
    if st["jolt"] < 3 and not hang:
        lag = st["jolt"]
        wave = np.flatnonzero((arm < 0.1 + 0.8 * lag) & (arm > 0.8 * lag - (0.75 if st["force"] > 0.9 else 0.28)))
        if ear.crack > 0.3 and storm:
            rgb[ground[arm > 0.62]] += c["pupil"] * float(0.7 * ear.crack * alive)
        rgb[ground[wave]] += c["eye"] * float(np.clip(1.5 - lag / 2, 0, 1) * st["force"] * alive)
    rgb *= s.light

    # The eyes, floating just over the towers, with a pale pupil that looks about
    look = 0.05 * np.sin(st["drift"] * 0.35 + 6.28 * st["phase"])
    hover = np.minimum(top + 0.17 + (look if still else 0.0), 0.88)
    off = np.abs(height - hover[who])
    wide = (0.085 + 0.035 * st["glow"]) * st["lid"]
    bright = (0.60 + 0.40 * st["glow"]) * alive * s.hero_light
    eye = np.flatnonzero((off < wide[who]) & (wide[who] > 0.01))
    rgb[i[eye]] = (c["eye"] * bright[who[eye]][:, None]).astype(np.float32)
    pupil = eye[off[eye] < 0.35 * wide[who[eye]]]
    rgb[i[pupil]] = (c["pupil"] * bright[who[pupil]][:, None]).astype(np.float32)
    np.clip(rgb, 0, 1, out=rgb)
