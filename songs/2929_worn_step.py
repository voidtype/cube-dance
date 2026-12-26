"""One stone stair worn hollow by the same feet. A cold granite step lies ruler straight across the
top of the frame, and every kick is a footfall in the same spot: an amber press that thuds outwards
from the middle of the front. Each one wears the stone a little, so the line opens in the middle and hangs
like a smile, and the voice polishes it to honey. For the last bar before the weight lands there is one honey
step and nothing else.
Then eight hundred years go by in a breath, and every time it lands it's a different disaster. First sea-green light
wells up out of the dent and shoots up both front posts. Next the step cracks in two and the halves swing down and
away from a white-hot split. Then the feet turn and stream up the posts in saffron. Last, the water tips right over,
from one post to the other, brimming.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7.-Mantra", "artist": "", "bpm": 172.0, "seconds": 228}
SWATCHES = {"granite": "#8fa9d8", "honey": "#ffb428", "foot": "#ff5a00", "well": "#10e8a8", "lip": "#d8fff0"}


class Landing:
    """Hears weight land: a jump in the bass (``big``) or only in the loudness, or the bass back after a rest.

    The song's own sudden steps are often not a breakdown and a drop, so this listens for the step itself.
    """

    def __init__(self, jump=1.8, share=0.6, stir=1.8, rest=999, back=0.5, gap=16, floor=0.1):
        self.want = (jump, share, stir, rest, back, gap, floor)
        self.clear()

    def clear(self):
        self.now, self.usual, self.top = np.zeros(2), np.zeros(2), np.full(2, 1e-3)
        self.heard = self.quiet = self.was = self.beats = 0.0
        self.since, self.count, self.hit, self.big = 999.0, 0, False, False

    def hear(self, f, beats):
        jump, share, stir, rest, back, gap, floor = self.want
        if f.discontinuity:
            self.clear()
        dt, wave, self.hit = f.dt, f.audio.wave, False
        if dt <= 0:
            return self
        new = np.array([f.audio.bass, f.energy]) * 0.4
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            total = np.cumsum(mono)
            new = np.sqrt([np.square((total[16:] - total[:-16]) / 16).mean(), np.square(mono).mean()])
        self.heard += dt
        self.beats += beats
        self.since = min(999.0, self.since + beats)
        self.now = np.maximum(np.minimum(new, self.now + (new - self.now) * (1 - np.exp(-dt / 0.03))), self.now * np.exp(-dt / 0.5))
        if self.heard < 2:
            self.usual = self.now.copy()
        low, loud = self.now
        big = low > floor and (low > share * self.top[0] and low > jump * self.usual[0] or self.quiet > rest and low > back * self.top[0])
        again = 1 < self.since < gap and low > 1.7 * self.was and big       # that was only the pick-up
        if self.heard > 2 and (self.since > gap and (big or loud > max(0.03, stir * self.usual[1])) or again):
            self.hit, self.big, self.since, self.was = True, bool(big), 0.0, low
            self.count += 1
        self.quiet = 0.0 if low > back * self.top[0] else self.quiet + beats
        if self.since < 4:
            self.was = max(self.was, low)
        self.usual = self.usual + (self.now - self.usual) * (1 - np.exp(-dt / 2.5))
        self.top = np.maximum(self.top * np.exp(-dt / 300), self.usual)
        return self


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 250, 1200), "score": Score(), "at": at,
            "face": np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.10, 0.16)).astype(np.float32),
            "chip": (0.55 + 0.45 * (np.sin(23 * at.x + 5 * at.lane) * np.sin(19 * at.z) > -0.2)).astype(np.float32),
            "side": np.where(at.z >= 0, 0.0, 0.5) + np.where(at.y >= 0, 0.0, 0.25),
            "rail": (np.abs(at.x) < 0.84) & (np.abs(at.z) > 0.7),
            "falls": [], "gleams": [], "worn": 0.0, "sunk": 0.0, "level": -1.3, "walk": 0.0, "tip": 0.0,
            "press": 0.0, "loud": 0.0, "usual": 0.0, "most": 1e-3, "flood": 99.0, "floods": 0, "move": 0, "land": Landing(1.7, 0.7, 99, gap=24, floor=0.28), "hush": 0.0, "climb": 0.0,
            "posts": (np.abs(at.x) > 0.8) & (at.z > 0.7), "power": 0.5, "lean": 1.0, "snare": 0.0}


def render(f, rgb):
    s_, c, dt = f.state, f.colour, f.dt
    h, g = s_["hero"], s_["at"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        s_["falls"].clear(), s_["gleams"].clear()
        s_.update(worn=0.0, sunk=0.0, level=-1.3, loud=0.0, usual=0.0, flood=99.0, floods=0, move=0, hush=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive

    def ease(name, to, up, down=None):  # times in beats
        s_[name] += (to - s_[name]) * (1 - np.exp(-beats / (up if to > s_[name] else down or up)))

    # This song grows by steps instead of stopping first, so hear when it suddenly gets heavier
    wave = f.audio.wave
    now = f.energy * 0.2 if wave is None or len(wave) < 32 else float(np.sqrt(np.square(wave).mean()))
    if s_["usual"] == 0.0:
        s_["loud"] = s_["usual"] = now
    s_["loud"] += (now - s_["loud"]) * (1 - np.exp(-beats / 1.5))
    s_["usual"] += (now - s_["usual"]) * (1 - np.exp(-beats / 20))
    s_["most"] = max(s_["loud"], s_["most"] * np.exp(-dt / 300))
    ease("power", float(np.clip(1.25 * s_["loud"] / s_["most"] - 0.15, 0, 1)), 1.0, 4.0)
    s_["flood"] += beats
    land = s_["land"].hear(f, beats if s.span < 0.5 else 2 * beats)  # a slow count here is half time
    if land.since < 1 and s_["flood"] > 40 and (land.beats > 110 or land.now[0] > 0.34):  # the first hundred steps only wear it down
        s_["flood"], s_["floods"], s_["level"], s_["press"] = 0.0, s_["floods"] + 1, -0.4, 1.0
        s_["move"] = (s_["floods"] - 1) % 4 + 1
    since, move = s_["flood"], s_["move"]
    rush = float(np.exp(-max(0.0, since - 16) / 8)) if since < 90 else 0.0  # four bars at full, then it settles
    drive = max(drive, 0.9 * rush)
    # One bar with nothing but a honey step: the first by counting, the rest when the bass has drained away
    alone = s_["floods"] == 0 and 123.5 < land.beats < 134 or s_["floods"] > 0 and since > 24 and land.now[0] < 0.35 * land.top[0]
    ease("hush", float(alone and since > 1), 0.8, 0.08)
    hush = s_["hush"]

    # Every footfall takes a little stone away
    if ear.beat and drive > 0.4:
        s_["worn"] = min(1.1, s_["worn"] + 0.0085)
    if ear.kick:
        s_["falls"] = s_["falls"][-1:] + [[0.0, 0.5 + 0.5 * drive]]
        s_["press"] = 1.0
    s_["press"] *= np.exp(-beats / 0.5)
    if ear.snap:
        s_["snare"], s_["lean"] = 1.0, -s_["lean"]
    s_["snare"] *= np.exp(-beats / 0.6)
    ease("sunk", float(s_["floods"] > 0 and (since < 32 or s_["power"] > 0.6)) * (drive > 0.4), 1.0, 6.0)
    depth = max(s_["worn"], 2.45 * s_["sunk"]) + 0.10 * s_["press"] * drive
    x, y, z = g.x, g.y, g.z
    if move == 2:  # cracked in two: each half hangs from its own post and swings down
        swing = min(1.0, since / 1.5) * (1.0 + 0.10 * s_["press"])
        top = 0.97 - 1.75 * swing * np.clip(1.02 - np.abs(x), 0, 1) - 0.12 * swing
    else:
        top = 0.97 - depth * (1 - 0.42 * x * x)  # the surface of the step

    # --- the stone: a thick line, its dent hanging lower and lower
    under = top - y
    thick = 0.24 + 0.22 * drive
    line = np.clip(under * 14 + 1, 0, 1) * np.clip((thick - under) * 9, 0, 1)
    floor = 0.10 * (y < -0.74) * s_["face"]  # the step below, always there
    stone = line * s_["face"] * s_["chip"] * (0.50 + 0.25 * s_["press"] * drive)
    rgb += c["granite"] * ((stone + floor * s_["chip"]) * alive)[:, None]

    # --- the light that wells up out of the dent
    deep = float(np.clip((depth - 1.25) / 0.8, 0, 1)) * drive * (s_["floods"] > 0)
    deep = max(deep, rush) * (0.0 if move == 3 else 1.0)
    if move == 2:
        deep *= 0.55
    ease("level", -1.3 + deep * (1.2 + 0.8 * ear.rumble + 0.9 * rush), 0.35 if since < 8 else 1.6, 3.0)
    over = -1.0 if since % 16 < 8 else 1.0  # right over to one post for two bars, then the other
    ease("tip", over * 1.25 if move == 4 else s_["lean"] * 0.14, 0.6)
    water = s_["level"] + s_["tip"] * x + 0.05 * np.sin(4 * z + 3 * f.t)
    below = water - y
    if deep > 0.02:
        wet = np.clip(below * 9, 0, 1) * np.maximum(np.clip((y - top) * 6 + 1, 0, 1), rush * s_["posts"])
        rip = 0.55 + 0.45 * np.sin(9 * below - 2.0 * f.t)
        rgb *= (1 - 0.8 * wet * deep)[:, None]
        rgb += c["well"] * (wet * deep * s_["face"] * (0.30 + 0.35 * rip + 0.25 * ear.rumble + 0.35 * rush))[:, None]
        rgb += c["lip"] * (np.clip(1.4 - np.abs(below) / 0.07, 0, 1) * deep * s_["face"] * 0.9)[:, None]

    # --- the feet that pour over it, faster as the song leans in
    s_["walk"] += beats * (0.5 + 0.5 * s_["sunk"])
    pour = max(0.0, drive - 0.25) * (0.35 + 0.65 * max(s_["power"] ** 2, rush)) * (1.0 if s_["floods"] else 0.35)
    if pour > 0.02:
        tread = ((1.7 * x - s_["walk"] + s_["side"]) % 1.0) < 0.36 + 0.25 * rush
        rgb += c["foot"] * (tread * s_["rail"] * s_["face"] * pour * (0.55 + 0.45 * s_["press"]))[:, None]

    # --- the third time they turn and stream up the posts instead, and out along the step
    if move == 3 and since < 200:
        s_["climb"] += beats * (0.75 + 0.75 * rush)
        up = ((1.3 * (y + 0.12 * np.sign(x) * g.lane) - s_["climb"] + 0.5 * (x > 0)) % 1.0) < 0.42 + 0.25 * rush
        out = ((1.5 * np.abs(x) - s_["climb"]) % 1.0) < 0.42
        power = max(drive, 0.35) * (0.75 + 0.35 * s_["press"])
        rgb *= (1 - 0.8 * s_["posts"])[:, None]
        rgb += c["foot"] * (up * s_["posts"] * power)[:, None] + c["honey"] * (up * s_["posts"] * power * 0.35)[:, None]
        rgb += c["honey"] * (out * s_["rail"] * (z > 0.7) * power * 0.8)[:, None]
    if move == 2 and since < 40:  # the split itself, white hot, cooling
        split = np.clip(1.5 - np.abs(x) / (0.10 + 0.25 * np.exp(-since / 4)), 0, 1) * (z > 0.7)
        rgb += c["lip"] * (split * np.exp(-since / 16))[:, None]

    # --- the footfall itself, always in the same spot, thudding outwards over the front
    far = np.hypot(x, 0.75 * (y - 0.9)) + 0.8 * (1 - z)
    for one in s_["falls"]:
        one[0] += beats
        age = one[0]
        if age < 1.5:
            ring = np.clip(1.5 - np.abs(far - 0.1 - 1.5 * age) / 0.20, 0, 1)
            heel = np.clip((0.42 - far) * 8, 0, 1) * np.exp(-age / 0.45)
            rgb += c["foot"] * ((ring * np.exp(-age / 0.55) * 1.2 + heel * 1.4) * one[1] * alive)[:, None]
    # The snare is the other foot, coming down on one front post and then the other
    if s_["snare"] > 0.03 and s_["floods"]:
        post = (x * s_["lean"] > 0.72) & (z > 0.7) & (y < 0.75)
        rgb += c["honey"] * (post * s_["snare"] * drive * 0.95 * np.clip((y + 1.1) * 1.5, 0.35, 1))[:, None]

    rgb *= max(0.45 + 0.5 * s_["power"], 1.05 * rush) * (1 - 0.94 * hush)  # as bright as the song is heavy
    # --- the voice polishes the hollow, from its middle outwards
    if h.note:
        s_["gleams"] = s_["gleams"][-1:] + [0.0]
    shine = np.clip((0.35 + 1.1 * h.level - np.abs(x)) * 4, 0, 1)
    glow = (np.clip(1.3 - np.abs(under - 0.08) / 0.16, 0, 1) * shine * h.shine
            + 0.8 * (y < -0.74) * (np.abs(x) < 0.1 + 0.6 * h.level) * h.shine * (depth < 1.7) * (s_["floods"] > 0))
    for i, age in enumerate(s_["gleams"]):
        s_["gleams"][i] = age = age + beats
        if age < 2:
            glow = glow + np.clip(1.4 - np.abs(np.abs(x) - 0.8 * age) / 0.12, 0, 1) * (np.abs(under) < 0.35) * np.exp(-age)
    glow = glow * (1 - hush) + hush * 0.75 * (y > 0.8) * (np.abs(x) < 0.8) * (z > 0.7)
    rgb += c["honey"] * (glow * s_["face"] * alive * 1.1)[:, None]
