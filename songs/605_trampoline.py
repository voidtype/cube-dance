"""A trampoline hidden in the stage. The floor square is a taut aqua net, and a brass weight drops onto
it with the funk, sending a ripple round the net and flying a bit higher each time, post after post.
Before the drop a weight comes up on every post and the net pulls tight.
At the drop the net's edges snap up to the ceiling and become a swinging trapeze while six weights go
up at once, each with its own height and its own bounce. The big bounce comes back to the floor: orange and
yellow blocks shoot up all four posts on every beat, the whole net flashes as they land, and the fourth
one goes right into the top beams. The last bar of every eight there's only the net, waiting. When the
low end leaves, one weight hangs in the air as if it forgot to come down. Later the net stops halfway
and weights bounce on both sides of it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "5380219_Get_On_Up_Original_Mix", "artist": "", "bpm": 110.0, "seconds": 219}
SWATCHES = {"net": "#00e0c8", "deep": "#004a5c", "brass": "#ffa21a", "copper": "#ff5a14", "hot": "#fff3c8", "sun": "#ffd400", "flame": "#ff7a00"}
# post, beats in the air, how high, tone
SIX = ((0, 2.0, 0.70, 0), (1, 3.0, 0.92, 1), (2, 2.0, 0.55, 1), (3, 4.0, 1.00, 0), (0, 4.0, 0.98, 1), (2, 3.0, 0.90, 0))


class Weight:
    """Hears the low end step up: ``lands`` is True on the hit that's heavier than the last three bars."""
    def __init__(self):
        self.full = 1e-3
        self.clear()

    def clear(self):
        self.peaks, self.now, self.clock, self.level = [], 0.0, 0.0, 0.0
        self.since, self.lands, self.heavy, self.steady = 500.0, False, 0.0, 0.0
        self.times, self.storm = 0, 0.0
        self.deep, self.all, self.age, self.full_on = 0.0, 0.0, 0.0, False
        self.broad = self.usual = 0.0  # all of the sound now, and lately
        self.joined = False  # True when it lands because it was already going, not because it stepped up

    def hear(self, wave, dt, span):
        self.lands = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        low = float(np.sqrt(np.square(spec[7:35]).sum()))
        self.level += (low - self.level) * (1 - np.exp(-dt / 0.03))
        self.full = max(self.level, self.full * np.exp(-dt / 900))
        self.now, self.clock, self.since = max(self.now, self.level), self.clock + dt / span, min(500.0, self.since + dt / span)
        more = len(self.peaks) >= 8 and self.level > max(1.2 * sorted(self.peaks)[-2], 0.6 * self.full, 0.2)
        gone = len(self.peaks) >= 4 and max(self.peaks[-3:]) < 0.72 * self.full and self.level > max(0.86 * self.full, 0.2)
        loud = float(np.sqrt(np.square(mono).mean()))
        self.broad += (loud - self.broad) * (1 - np.exp(-dt / 0.5))
        self.usual += (self.broad - self.usual) * (1 - np.exp(-dt / span / 10)) if self.age > 2 else self.broad - self.usual
        first = self.since > 499  # booms in an intro aren't the drop: the first one has to be the whole band
        band = first and self.age > 12 and self.broad > 1.7 * self.usual and self.broad > 0.2
        if band or self.since > 24 and (more or gone) and not (first and self.age < 44):
            self.lands, self.since, self.peaks, self.joined = True, 0.0, [], False
        # The full groove has far more bass in it than the intro or the breakdown, however loud it's played
        beats, k = dt / span, 1 - np.exp(-dt / span / 3)
        self.age += beats
        self.deep += (low - self.deep) * k
        self.all += (float(np.sqrt(np.square(mono).mean())) - self.all) * k
        was, share = self.full_on, self.deep / (self.all + 1e-4)
        self.full_on = self.age > 6 and share > (0.50 if was else 0.68)
        if self.full_on and not was and self.since > 16 and not (first and 6.5 < self.age < 44):
            self.lands, self.joined, self.since = True, self.since > 499, 0.0
        if self.clock >= 1:
            self.peaks, self.now, self.clock = (self.peaks + [self.now])[-12:], 0.0, self.clock % 1
        recent = sorted(self.peaks[-4:]) or [0.0]
        on = recent[len(recent) // 2] > max(0.82 * self.full, 0.08) or self.since < 6
        self.steady = self.steady + dt / span if on else 0.0
        if self.since - dt / span < 8 <= self.since and on:
            self.times += 1  # it stayed, so it was a real one and not a single boom
        self.heavy += (on - self.heavy) * (1 - np.exp(-dt / span))
        play = self.full_on or self.since < 28
        self.storm = 1.0 if self.lands else self.storm + (play - self.storm) * (1 - np.exp(-dt / (1.5 * span)))
        return self


def setup(cube):
    at = Place(cube)
    ring = np.where(np.abs(at.x) > np.abs(at.z), np.where(at.x > 0, 1 + at.z, 5 - at.z), np.where(at.z > 0, 3 - at.x, 7 + at.x)) / 2
    posts = []
    for q in range(4):  # each post with its two corners
        idx = np.flatnonzero((np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7) & (at.quarter == q))
        posts.append((idx, at.up[idx]))
    floor, roof = np.flatnonzero(at.up < 0.14), np.flatnonzero(at.up > 0.86)
    return {"hero": Hero("stab", 400, 2000), "score": Score(fade=False), "low": Weight(), "at": at, "ring": ring % 4,
            "posts": posts, "floor": floor, "roof": roof, "mesh": np.where((ring[floor] * 18 + at.up[floor] * 14) % 1 < 0.55, 1.0, 0.15),
            "weave": np.where((ring[roof] * 18) % 1 < 0.7, 1.0, 0.25),
            "clock": 0.0, "post": 0, "hops": 0, "last": 0, "drop": 0.0, "landed": np.zeros(6, int), "ripples": [], "heat": 0.0,
            "net": 0.0, "hang": 0.0, "late": False, "glint": 0.0, "bump": 0.0}


def _weight(rgb, st, c, post, high, speed, tone, heat, power, tall=0.075):
    """One brass block on a post, with a hard front and a streak on the side it came from."""
    idx, up = st["posts"][post]
    d = up - high
    block = np.abs(d) < tall
    back = -d * np.sign(speed) if abs(speed) > 0.05 else np.full(len(d), -1.0)
    streak = np.where((back > 0) & (back < 0.42 * abs(speed)), 1 - back / (0.42 * abs(speed) + 1e-6), 0) ** 1.5
    body = tone + (c["hot"] - tone) * heat
    rgb[idx] *= (1 - 0.95 * block)[:, None]
    rgb[idx] += body * ((block * 1.15 + 0.38 * streak * ~block) * power)[:, None]


def _toss(phase, apex, floor=0.10):
    """A throw: height and speed for a phase that runs 0 to 1 from the net and back to it."""
    return floor + (apex - floor) * 4 * phase * (1 - phase), (apex - floor) * (1 - 2 * phase)


def render(f, rgb):
    st, c, h, low, at = f.state, f.colour, f.state["hero"], f.state["low"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    if f.discontinuity:
        low.clear()
        st["ripples"], st["net"], st["hops"], st["hang"] = [], 0.0, 0, 0.0
    else:
        low.hear(f.audio.wave, dt, s.span)
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm = low.storm
    # A clock in beats that leans onto the beats that are heard, so weights come down on them
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.35 * (np.round(st["clock"]) - st["clock"])
    clock = st["clock"]
    st["heat"] = 1.0 if h.note else st["heat"] * np.exp(-beats / 0.45)
    st["glint"] = 1.0 if ear.snap else st["glint"] * np.exp(-beats / 0.35)
    if low.lands:
        st["late"], st["drop"] = low.times >= 1 or low.joined, np.round(clock)
        st["landed"][:] = 0
        st["ripples"] = [[q + 1, 0.0, 1.0] for q in range(4)]
    # 0 six at once, 1 juggled, 2 caught, 3 over and under the net, 4 the big bounce
    phrase = clock - st["drop"]
    plan = (4, 1, 4, 3) if low.joined else (0, 4, 3, 4) if st["late"] else (0, 4, 2, 4)
    act = plan[int(phrase // 32) % 4] if storm > 0.05 else -1
    bar = phrase % 32
    clear = float(np.clip((bar - 28) / 0.4, 0, 1)) * storm if storm > 0.5 else 0.0  # one bar with only the net
    st["bump"] = max(0.0, 1 - bar / 4) * storm  # and everything comes back harder
    hanging = (1 - low.heavy) * (1 - storm) * (low.times > 0)
    st["hang"] += (hanging - st["hang"]) * (1 - np.exp(-beats / 1.5))
    hang, solo = st["hang"], (1 - storm) * (1 - st["hang"])

    # Where the net is: on the floor, up at the ceiling, or halfway in the last act
    goal = 0.0 if storm < 0.3 or act == 4 or clear > 0 else 0.5 if act == 3 else 1.0
    st["net"] += np.clip(goal - st["net"], -beats * 1.6, beats * 1.6)
    net = st["net"]
    st["ripples"] = [[at_, far + beats * 1.15, size] for at_, far, size in st["ripples"] if far < 2.1][-8:]
    k = st["floor"]
    if net < 0.05 or storm > 0.3:
        wave = np.zeros(len(k), np.float32)
        for start, far, size in st["ripples"]:
            gap = np.abs((st["ring"][k] - start + 2) % 4 - 2)
            wave += size * np.clip(1.4 - np.abs(gap - far) / 0.13, 0, 1) * (1 - far / 2.2)
        grown = 0.16 + 0.30 * (1.0 if storm > 0.3 else float(np.clip((ear.beats - 24) / 10, 0, 1)))  # the net tightens after six bars
        taut = grown * (net < 0.05) * (1 - 0.55 * hang)
        slack = 0.5 + 0.5 * np.sin(2 * np.pi * (st["ring"][k] / 2 - clock / 8))
        taut = taut * (1 - hang + hang * 1.6 * slack**3)
        rgb[k] += c["net"] * (st["mesh"] * taut * alive)[:, None]
        rgb[k] += c["net"] * (np.minimum(wave, 1.2) * alive * (0.95 - 0.35 * storm))[:, None]
    if 0.02 < net < 0.97:  # the square on its way through the frame, or stopped in the middle
        sag = 0.035 * np.cos(np.pi * clock) if act == 3 and net > 0.45 else 0.0
        for q, (idx, up) in enumerate(st["posts"]):
            rgb[idx] += c["net"] * ((np.abs(up - 0.06 - 0.88 * net - sag * (-1) ** q) < 0.05) * 1.1 * alive)[:, None]
    power = storm * alive * (1 - clear)
    if storm > 0.02 and net > 0.6 and clear < 1:  # the trapeze: a bright bar that swings across the ceiling on its ropes
        swing = np.sin(np.pi * clock / 2)
        k = st["roof"]
        side = at.z[k] if st["late"] else at.x[k]
        bar = np.abs(side - 0.98 * swing) < 0.26
        rim = (0.10 + 0.26 * np.exp(-(clock % 1) / 0.35)) * st["weave"]
        rgb[k] += c["net"] * ((bar * (0.95 + 0.3 * st["glint"]) + ~bar * rim) * power)[:, None]
        for q, (idx, up) in enumerate(st["posts"]):
            sign = (1, 1, -1, -1)[q] if st["late"] else (1, -1, -1, 1)[q]
            reach = 0.30 * max(0.0, swing * sign)
            rgb[idx] += c["net"] * ((np.abs(up - (0.93 - reach)) < 0.03) * (reach > 0.02) * 0.9 * power)[:, None]

    # The intro's one weight: two beats a bounce, a bit higher each time, on to the next post
    if solo > 0.02:
        turn = int(clock // 2)
        if turn != st["last"]:
            st["last"], st["hops"] = turn, st["hops"] + 1
            st["ripples"].append([st["post"] + 1, 0.0, 1.0 if ear.thump > 0.1 or ear.rumble > 0.3 else 0.6])
            st["post"] = (st["post"] + (1 if st["hops"] // 8 % 2 == 0 else 3)) % 4
        high, speed = _toss(clock / 2 % 1, 0.34 + 0.62 * (st["hops"] % 8) / 7)
        _weight(rgb, st, c, st["post"], high, speed, c["brass"], st["heat"], solo * alive)
        if ear.beats >= 30:  # a second one joins, across from it and half a bounce behind
            for k, late in ((2, 0.5), (1, 0.25), (3, 0.75)):
                high, speed = _toss((clock / 2 + late) % 1, 0.62 + 0.3 * (k != 2))
                _weight(rgb, st, c, (st["post"] + k) % 4, high, speed, c["copper"], 0.6 * st["heat"], solo * alive, 0.10)

    # Hang time: the weight drifts round under the ceiling and takes its time
    if hang > 0.02:
        k = st["roof"]
        gap = np.abs((st["ring"][k] - clock / 8 + 2) % 4 - 2)
        rgb[k] += (c["brass"] + (c["hot"] - c["brass"]) * st["heat"]) * ((gap < 0.17) * hang * alive * 1.1)[:, None]
        under = np.abs((st["ring"][k] - clock / 8 + 0.02 + 2) % 4 - 2)
        rgb[k] += c["copper"] * (np.clip(1 - under / 0.7, 0, 1) ** 2 * (gap >= 0.17) * 0.3 * hang * alive)[:, None]

    # The big bounce: four blocks on every beat, the net flashes under them, and the fourth hits the ceiling
    if act == 4 and power > 0.01:
        phase, beat = clock % 1, int(np.floor(phrase)) % 4
        apex = (0.55, 0.70, 0.85, 1.02)[beat]
        high, speed = _toss(phase, apex, 0.08)
        for q, (idx, up) in enumerate(st["posts"]):
            tone = c["sun"] if (q + int(np.floor(phrase))) % 2 else c["flame"]
            block = np.abs(up - high) < 0.13
            rope = (up < high) * (0.22 + 0.30 * np.clip(1 - (high - up) / 0.5, 0, 1))
            rgb[idx] *= (1 - block * power)[:, None]
            rgb[idx] += tone * ((1.1 * block + rope * ~block) * power)[:, None]
        k = st["floor"]
        rgb[k] += c["net"] * (float(np.exp(-phase / 0.30)) * (0.75 + 0.35 * (beat == 0)) * power)
        if beat == 3:
            k = st["roof"]
            hit = float(np.clip(1.6 - abs(phase - 0.55) / 0.22, 0, 1))
            spread = np.abs((st["ring"][k] % 1) - 0.5) > 0.5 - 0.5 * min(1.0, max(0.0, (phase - 0.25) / 0.3))
            rgb[k] += np.where((np.floor(st["ring"][k] * 2) % 2 == 0)[:, None], c["sun"], c["flame"]) * (spread * hit * power)[:, None]
    if st["bump"] > 0.01 and clear == 0:
        rgb[st["floor"]] += c["net"] * (0.8 * st["bump"] ** 2 * alive)

    # Six at once
    if act in (0, 1, 2, 3) and power > 0.01:
        since = clock - st["drop"]
        for i, (post, long, apex, tone) in enumerate(SIX):
            tone = c["copper"] if tone else c["brass"]
            if act == 1:  # juggled: everyone throws the same height, one after another round the frame
                long, apex, since_ = 4.0, 0.95, since - (post + 2 * (i > 3))
            elif act == 2:  # caught: two go up together and two come down
                long, apex, since_ = 2.0, (0.92 if (int(since // 2) + post) % 2 else 0.34), since
            else:
                since_ = since
            phase = max(0.0, since_) / long
            if int(phase) != st["landed"][i]:
                st["landed"][i] = int(phase)
                st["ripples"].append([post + 1, 0.0, 0.8])
            if act == 3:  # over and under the net
                over = i in (0, 1, 2, 3)
                high, speed = _toss(phase % 1, 0.46 * apex + 0.02, 0.05)
                high, speed = (0.5 + high, speed) if over else (0.5 - high, -speed)
            else:
                high, speed = _toss(phase % 1, apex)
            _weight(rgb, st, c, post, high, speed, tone, st["heat"] * (0.8 if i < 4 else 0.3), power, 0.12)
