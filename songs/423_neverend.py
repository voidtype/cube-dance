"""An endless staircase. Pale lilac steps climb round the four sides, each a hard bar a little higher than the one
before, and the top one is also the bottom one: it always goes up and arrives where it began. SOLAH's voice is the
walker: every syllable takes one step across the front or a side, warm and bright, with the last few steps fading behind it.
In the breakdown only the walker and a few steps are left, and in the last quiet bar one dim tread. The drop turns
the whole staircase upside down, end over end: all four posts and the floor beams fill with lilac and white steps
that fall and never land, and hold for four bars. Each scene adds a flight or lets the stairs cross. The next drop is
the bigger one: the stairs run rose and white, they fall on both sides at once and the top beams join them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, turned

API = 1
SONG = {"title": "Neverend", "artist": "Pola & Bryson, SOLAH", "bpm": 174, "seconds": 295}
SWATCHES = {"lilac": "#b48cff", "rose": "#ff5f9e", "walker": "#ffe2b8", "shade": "#3a1f8f", "white": "#f4ecff"}
GRAVE = 24  # beats the drop's own picture lasts
STEPS = 16  # in one flight: four on each side, rising a quarter of the cube a side


class Impact:
    """Hears the moment the weight lands, and the gap before it, from nothing but the sound.

    ``hit``   True on the frame it lands: louder than anything in the last few beats.
    ``age``   beats since then, 999 before the first.   ``count``  how many so far.
    ``heavy`` 0-1, the full weight is there.   ``hush``  0-1, it has just gone quiet.
    ``gone``  beats since the full weight left.   ``bass``  how much of the sound is low.
    ``dark``  the same as hush, but it lets go when the quiet turns out to be a long one.
    """

    def __init__(self, ratio=1.35, share=0.3, quiet=8.0, gap=12.0, low=0.5, dip=0.72, back=9.0):
        self.ratio, self.share, self.quiet, self.gap, self.low, self.dip = ratio, share, quiet, gap, low, dip
        self.back, self.full = back, 1e-3  # back: this share of full weight straight after a hush is a hit too
        self.clear()

    def clear(self):
        self.fast = self.loud = self.bass = self.dark = self.still = self.usual = self.clock = self.heavy = self.hush = self.gone = 0.0
        self.past, self.hit, self.age, self.count = [], False, 999.0, 0

    def hear(self, wave, dt, span):
        self.hit = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return self
        beats = dt / span
        self.clock, self.age = self.clock + beats, min(999.0, self.age + beats)
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024))[7:35] / len(mono)
        rms = float(np.sqrt(np.square(mono).mean()))
        deep = float(np.sqrt(np.square(spec).sum()))
        self.bass += (min(1.5, deep / (rms + 1e-4)) - self.bass) * (1 - np.exp(-dt / 0.06))
        now = self.low * deep + (1 - self.low) * rms
        self.fast += (now - self.fast) * (1 - np.exp(-dt / 0.05))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.30))
        self.usual += (self.loud - self.usual) * (1 - np.exp(-beats / (4 if self.loud > self.usual else 16)))
        self.full = max(self.fast, self.full * np.exp(-dt / 900))
        self.past = [one for one in self.past if one[0] > self.clock - self.quiet]
        before = max((v for at, v in self.past if at < self.clock - 0.75), default=9.0)
        recent = max((v for at, v in self.past if at > self.clock - 2.2), default=0.0)
        self.past.append((self.clock, self.fast))
        lands = self.age > self.gap and self.fast > max(self.ratio * before, self.share * self.full)
        self.still = self.still + beats if self.hush > 0.5 else max(0.0, self.still - 2 * beats)
        if self.clock > self.quiet and (lands or self.still > 1 and self.age > 6 and self.fast > self.back * self.full):
            self.hit, self.age, self.count = True, 0.0, self.count + 1
        on = recent > 0.62 * self.full or self.age < 2
        self.gone = 0.0 if on else self.gone + beats
        self.heavy += (on - self.heavy) * (1 - np.exp(-beats / (0.15 if on else 1.0)))
        quiet = float(np.clip((self.dip - self.loud / (self.usual + 1e-4)) / 0.15, 0, 1)) if self.age > 6 else 0.0
        self.hush += (quiet - self.hush) * (1 - np.exp(-beats / (0.5 if quiet > self.hush else 0.12)))
        if self.hit:
            self.hush, self.still, self.heavy = 0.0, 0.0, 1.0
        self.dark = self.hush * float(np.clip((13 - self.still) / 4, 0, 1))
        return self


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 260, 1200), "score": Score(fade=False), "at": at,
            "scale": 1 / np.abs(cube.xyz).max(),
            "climb": 0.0, "steps": 0, "roll": 0.0, "goal": 0.0, "over": 99.0,
            "ear": Impact(1.6, 0.3, 14.0), "armed": False, "alone": False, "fall": 0.0, "hold": 0.0, "size": 0.0, "great": 0, "posts": at.post | at.corner,
            "low": at.up < 0.16, "high": at.up > 0.86, "first": (at.quarter == 0) & at.post,
            "pair": (at.quarter <= 1) & at.post,  # the two front posts
            "walk": 0, "trail": [], "tread": 0.0, "dim": 0.0, "now": 0.0, "loud": 0.0, "full": 0.0, "seen": None}


def stairs(around, up, rise, hand=1, flights=1):
    """How far each light is above the nearest tread, as the flight goes round. 0 to 1, and which step it is."""
    place = (around * hand % 1.0) * STEPS
    which = np.floor(place)
    return (up * flights - which / STEPS - rise) % 1.0 / flights, which


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    # The first half of the song has a beat too, so a chorus also has to be loud
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.4 * f.energy
    st["now"] = max(now, st["now"] * np.exp(-beats / 0.6))
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-beats / (0.7 if now > st["loud"] else 4)))
    big = max(np.clip((st["loud"] - 0.27) / 0.10, 0, 1), float(s.drops > 0 and st["loud"] > 0.65 * h.loudest)) * s.storm
    ev = st["ear"]
    if f.discontinuity:
        ev.clear()
        st.update(hold=0.0, size=0.0)
    ev.hear(wave, f.dt, s.span * (1.5 if s.span < 0.42 else 0.75 if s.span > 0.62 else 1.0))  # the beat clock may run at 174 or at 116
    st["armed"] = ev.hit or st["armed"] and ev.age < 3
    turning = st["armed"] and ev.fast > 0.28  # the weight itself, not a chord in the intro
    if turning:
        st["armed"] = False
    small = (ev.hit or s.drop and ev.age > 24) and not turning
    big = 1.0 if turning or st["over"] < 16 else big
    st["full"] += (big - st["full"]) * (1 - np.exp(-beats / (0.3 if big > st["full"] else 6)))
    storm = st["full"]
    if f.discontinuity:
        st["trail"], st["over"] = [], 99.0
    st["over"] += beats
    if turning or small:
        st["hold"], st["size"], st["fall"] = 0.0, 1.0 if turning else 0.62, 0.0
        st["great"] += turning
        st["alone"] = ev.hit and not turning  # only a chord coming in: just the two front posts
    st["hold"] += beats

    # --- turning the stairs over -----------------------------------------------------
    if turning:
        st["goal"] += np.pi
        st["over"] = 0.0
    gap = st["goal"] - st["roll"]
    st["roll"] += gap * (1 - np.exp(-beats / 1.1)) if gap > 0.004 else gap
    if st["seen"] is None or st["seen"][0] != st["roll"]:  # only worked out again while it turns
        p = turned(f.cube.xyz, roll=st["roll"]) * st["scale"]
        st["seen"] = st["roll"], p, (p[:, 1] + 1) / 2, np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) % 1.0
    _, p, up, around = st["seen"]

    # --- the climb: it goes up in clicks, one on each beat, and slides in between -------
    if s.ear.beat and s.drive > 0.3:
        st["steps"] += 1
        st["tread"] = 1.0
    st["tread"] *= np.exp(-beats / 0.5)
    goal = st["steps"] / STEPS
    pace = beats / (12 if storm > 0.5 else 40)
    st["climb"] += max(0.0, goal - st["climb"]) * (1 - np.exp(-beats / 0.12)) + pace / 4
    st["steps"] += pace / 4 * STEPS

    scene = s.scene % 4 if storm > 0.4 else 0
    st["dim"] += (np.clip(s.drive * 1.4, 0.75, 1) - st["dim"]) * (1 - np.exp(-beats / 3))
    thick = 0.080 + 0.050 * storm + 0.020 * st["tread"] + 0.035 * storm * s.ear.thump
    high, which = stairs(around, up, st["climb"], 1, 2 if storm > 0.4 else 1)
    tread = inside(high - thick, 0.006)
    # Light runs up the flight, so some steps are bright and most are not
    lead = (which / STEPS - st["climb"] * 2) % 1.0
    glow = 0.24 + 0.76 * (lead < (0.40 + 0.35 * storm))
    if s.drive < 0.4 and storm < 0.5:
        glow = 0.30 + 0.70 * (lead < 0.45)
    level = (0.65 + 0.35 * storm) * st["dim"] * (1 - 0.35 * h.shine)
    rgb += (tread * glow * level)[:, None] * c["lilac"]
    if storm < 0.4:  # quiet: a second flight half a turn on, so there are always steps on the front
        other, which = stairs(around, up, st["climb"] + 0.5)
        lead2 = (which / STEPS - st["climb"] * 2 + 0.5) % 1.0
        rgb += (inside(other - thick, 0.006) * (0.30 + 0.70 * (lead2 < 0.45)) * level * (1 - storm / 0.4))[:, None] * c["lilac"]
    # Under each step, the dark face of the riser
    rgb += (inside(np.abs(high - thick - 0.06) - 0.05, 0.01) * 0.45 * storm * (lead < 0.55))[:, None] * c["shade"]
    if storm > 0.4 and scene in (1, 3):  # a second flight half a turn on
        high, which = stairs(around, up, st["climb"] + 0.5)
        rgb += (inside(high - thick, 0.006) * ((which / STEPS - st["climb"] * 2 + 0.5) % 1 < 0.45) * storm * 0.8)[:, None] * c["rose"]
    if storm > 0.4 and (scene == 2 or scene == 3 and s.drops >= 2):  # one that goes round the other way
        high, which = stairs(around, up, st["climb"], -1)
        rgb += (inside(high - thick, 0.006) * ((which / STEPS + st["climb"] * 2) % 1 < 0.45) * storm * 0.7)[:, None] * c["rose"]
    # While it turns, the edge of the turning floor burns across the frame
    if st["over"] < 5:
        spin = inside(np.abs(p[:, 1]) - 0.20, 0.02) * np.exp(-st["over"] / 2.0)
        rgb += spin[:, None] * c["rose"]

    # Just before it, everything is gone but one dim tread
    if ev.dark > 0.01:
        rgb *= 1 - 0.96 * ev.dark
        rgb += (st["first"] * (np.abs(g.up - 0.32) < 0.045) * 0.40 * ev.dark)[:, None] * c["lilac"]

    # --- the drop's own picture: every post and floor beam full of steps, falling ---------
    left = st["size"] * float(np.clip((GRAVE - st["hold"]) / 6, 0, 1)) if st["size"] else 0.0
    if left > 0.01:
        great = st["great"] >= 2 and st["size"] == 1.0
        st["fall"] += beats * (0.5 + 1.5 * np.exp(-st["hold"] / 2))
        drop_ = (g.up * 4 + st["fall"] + 0.5 * (g.quarter % 2)) % 1.0  # a tread a quarter of a post high
        run = (around * STEPS + st["fall"] * 2) % 1.0
        where, step = st["pair"] if st["alone"] else st["posts"] | st["low"], np.where(st["posts"], drop_, run)
        white, dim = step < 0.40 + 0.15 * st["tread"], (step >= 0.40) & (step < 0.78)
        body = c["rose"] if great else c["lilac"]
        full = left * (0.80 + 0.35 * np.exp(-st["hold"] / 1.5))
        rgb *= (1 - left * where)[:, None]
        rgb += (where * dim * (0.62 * full))[:, None] * body
        rgb += (where * white * full)[:, None] * (c["white"] if not great else c["white"] * 0.75 + c["rose"] * 0.25)
        if great:  # and round the top, the other way
            top = st["high"] & ~st["posts"]
            other = (around * STEPS - st["fall"] * 2) % 1.0 < 0.5
            rgb += (top * other * full)[:, None] * c["rose"]
    # --- the hero: a walker, one step for each syllable -------------------------------------
    if h.note:
        st["walk"] += 1
        st["trail"] = st["trail"][-3:] + [[0.0, st["walk"]]]
    quarter = np.floor(((around + 0.125) % 1.0) * 4)  # whole sides, centred on each face
    last = len(st["trail"]) - 1
    for i, foot in enumerate(st["trail"]):
        foot[0] += beats
        n = foot[1]
        y = (n % 9) / 8 * 1.86 + 0.07 - 1
        side = quarter == (1, 0, 1, 2)[n % 4]  # the front, one side, the front, the other side
        size = 0.10 + 0.05 * h.level * (i == last)
        fade = max(h.level, float(np.exp(-foot[0] / 1.5))) if i == last else 0.70 * float(np.exp(-foot[0] / 3.5))
        light = side * inside(np.abs(p[:, 1] - y) - size, 0.02) * fade
        light = light * (1 - 0.95 * ev.dark * (1 - min(1.0, left))) * (1 - 0.7 * min(1.0, left))
        rgb *= 1 - 0.9 * light[:, None]
        rgb += light[:, None] * c["walker"]
    st["trail"] = [x for x in st["trail"] if x[0] < 10]
