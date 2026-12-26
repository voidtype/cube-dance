"""A city of idols. Sixteen chrome shrine towers push up out of the floor to different heights, and a small
ultraviolet eye floats over each one. In the intro they arrive one by one, one for each synth note. In the
breakdown the chrome goes dark and only the eyes hover. At the drop the eyes shut and every tower slams down
like an organ key, the ground jolts, and a new skyline springs up; the beat then plays the towers a few keys at
a time. After the second drop the ground itself turns: the city grows out of a wall, then hangs from the roof.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "6A - 7 - Synth City", "artist": "Dimension", "bpm": 174, "seconds": 251}
SWATCHES = {"chrome": "#c8e4ff", "steel": "#1c3a5c", "eye": "#6200ff", "pupil": "#e6c8ff"}
GROUNDS = ((1, 1), (0, 1), (1, -1), (2, -1), (0, -1), (2, 1))  # axis, and which way is up
KEYS = 16


def setup(cube):
    xyz, at = cube.xyz, Place(cube)
    long_way, slanted = np.zeros(cube.n, int), np.zeros(cube.n, bool)
    slanted[np.flatnonzero(cube.diagonals)] = True
    for run in cube.runs:
        long_way[run] = int(np.ptp(xyz[run], axis=0).argmax())
    grounds = []
    for axis, up in GROUNDS:
        a, b = [k for k in range(3) if k != axis]
        # Each post is a bundle of four chords, and each chord is a tower
        who = ((xyz[:, a] > 0) * 8 + (xyz[:, b] > 0) * 4 + (np.abs(xyz[:, a]) > 1.17) * 2 + (np.abs(xyz[:, b]) > 1.17))
        i = np.flatnonzero((long_way == axis) & ~slanted)
        height = (xyz[:, axis] * up + 1.36) / 2.72
        j = np.flatnonzero((height < 0.17) & (long_way != axis) & ~slanted)
        grounds.append((i, who[i], height[i].astype(np.float32), j, at.arm[j].astype(np.float32)))
    rng = cube.rng
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "grounds": grounds, "rng": rng,
            "order": rng.permutation(KEYS), "phase": rng.random(KEYS), "tall": np.zeros(KEYS), "goal": np.zeros(KEYS),
            "speed": np.zeros(KEYS), "lid": np.zeros(KEYS), "glow": np.zeros(KEYS), "down": np.zeros(KEYS),
            "turn": 0, "scene": 0, "beat": 0, "jolt": 9.0, "next": 0, "drift": 0.0, "nth": 0, "place": 0.0, "chrome": 0.0,
            "force": 1.0, "hang": 0.0, "arrive": Arrival()}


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
    """Heights that never look alike: a few very tall, the rest low."""
    tall = 0.16 + 0.34 * rng.random(KEYS)
    tall[rng.permutation(KEYS)[:many]] = 0.66 + 0.2 * rng.random(many)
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
        st.update(turn=0, jolt=9.0, next=0, chrome=0.0, hang=0.0)
        st["arrive"].clear()
        if place < st["place"]:  # gone back, so tell the story again
            st["nth"], st["arrive"] = 0, Arrival()
    st["place"] = place
    alive = min(1.0, 3 * f.energy)
    landed = st["arrive"].hear(f.audio.wave, f.dt, beats) or s.drop and st["arrive"].since > 16
    if landed:
        st["arrive"].since = 0.0
    bass = st["arrive"]
    storm = bass.since < 32 or s.storm > 0.5 and bass.rest > 0.55 * bass.loudest and (st["nth"] > 0 or s.opened > 128)
    hush = bass.heard > 24 and bass.since > 8 and bass.rest < 0.38 * bass.loudest  # the gap before it lands
    still = hush or s.calm > 6 and not storm
    st["drift"] += beats
    st["jolt"] += beats
    slam = False

    if landed:
        st["nth"] += 1
        st["scene"], st["beat"], slam, st["hang"] = s.scene, 0, True, 0.9
        st["turn"] = 0 if st["nth"] < 2 else 1
        st["tall"][:] = 1.0
    elif storm and ear.beat:
        st["beat"] += 1
        slam = st["beat"] % 16 == 0
        if s.scene != st["scene"]:
            st["scene"], slam = s.scene, True
            if st["nth"] >= 2:
                st["turn"] = 1 + st["turn"] % (len(GROUNDS) - 1)
                st["tall"][:] = 0.9
        if st["beat"] % 2 == 0 and not slam:
            st["jolt"], st["force"] = 0.0, 0.5
        if not slam:  # a chord on the organ: a few keys go down and come back at new heights
            keys = rng.permutation(KEYS)[:3]
            st["down"][keys] = 0.55
            st["goal"][keys] = 0.2 + 0.68 * rng.random(3)
    if slam:
        st["down"][:] = 0.9
        st["goal"][:] = skyline(rng, 8 if storm or landed else 5)
        st["speed"][:] = -3.0
        st["lid"][:] = 0
        st["jolt"], st["force"] = 0.0, 1.0

    # The hero raises towers and opens their eyes
    if h.note:
        count = KEYS if storm or still else int(np.clip(2 + s.opened // 8, 2, 11))
        k = st["order"][st["next"] % count]
        st["next"] += 1
        st["glow"][k] = 1.0
        if not storm:
            st["goal"][k] = 0.24 + 0.62 * rng.random()
    if storm:
        st["glow"] = np.maximum(st["glow"], h.level * 0.7 * (st["goal"] > 0.6))
    st["glow"] *= np.exp(-beats / 1.6)

    # At the drop they all stand at full height for an instant, then go down together
    hang = st["hang"] > 0
    if hang:
        st["hang"] -= beats
        st["tall"][:], st["speed"][:], st["down"][:], st["jolt"] = 1.0, 0.0, 0.9, 0.0
    # Pressed keys fall fast, then spring up past their height and settle
    st["down"] = np.maximum(0, st["down"] - beats)
    pressed = st["down"] > 0
    goal = np.where(pressed, 0.03, st["goal"])
    stiff = np.where(pressed, 60.0, 9.0 if storm else 1.1)
    drag = np.where(pressed, 11.0, 3.6 if storm else 1.7)
    for _ in range(0 if hang else 3):
        st["speed"] += (stiff * (goal - st["tall"]) - drag * st["speed"]) * beats / 3
        st["tall"] = np.clip(st["tall"] + st["speed"] * beats / 3, 0, 1.0)
    awake = ~pressed & (st["goal"] > 0.05)
    st["lid"] += (awake - st["lid"]) * (1 - np.exp(-beats / np.where(awake, 0.7, 0.06)))
    st["chrome"] += ((0.0 if still else 1.0) - st["chrome"]) * (1 - np.exp(-beats / (0.1 if storm else 2.0)))

    i, who, height, ground, arm = st["grounds"][st["turn"]]
    top = st["tall"]
    # Chrome: hard bright reflections sliding up dark steel, and a bright rim at the top of each tower
    body = (height < top[who]) & (top[who] > 0.015)
    lit, w = i[body], who[body]
    slide = (height[body] * 2.7 + st["phase"][w] - 0.09 * st["drift"] - top[w]) % 1.0
    shine = hang | (slide < 0.52) | (height[body] > top[w] - 0.035)
    power = float(st["chrome"] * alive * (0.75 + 0.2 * ear.thump if storm else 0.4 + 0.1 * ear.thump))
    rgb[lit] = np.where(shine[:, None], c["chrome"] * power, c["steel"] * float(st["chrome"] * alive * 0.8)).astype(np.float32)

    # The ground jolts where the towers hit it: a hard ultraviolet wave out from every foot
    if st["jolt"] < 3 and not hang:
        reach = st["jolt"] * 0.75
        wave = np.abs(arm - reach) < 0.16
        rgb[ground[wave]] += c["eye"] * float(np.clip(1.3 - st["jolt"] / 2.4, 0, 1) * st["force"] * alive)
    rgb *= s.light

    # The eyes, floating just over the towers, with a pale pupil that looks about
    hover = top + 0.105 + (0.05 * np.sin(st["drift"] * 0.35 + 6.28 * st["phase"]) if still else 0.0)
    hover = np.minimum(hover, 0.93)
    off = np.abs(height - hover[who])
    wide = (0.028 + 0.022 * st["glow"]) * st["lid"]
    eye = (off < wide[who]) & (wide[who] > 0.006)
    bright = (0.45 + 0.55 * st["glow"]) * alive * s.hero_light
    rgb[i[eye]] = c["eye"] * bright[who[eye]][:, None].astype(np.float32)
    pupil = eye & (off < 0.011 + 0.012 * st["glow"][who])
    rgb[i[pupil]] = c["pupil"] * bright[who[pupil]][:, None].astype(np.float32)
    np.clip(rgb, 0, 1, out=rgb)
