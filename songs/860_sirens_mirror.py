"""A siren's mirror. A pearl oval as tall as the frame turns slowly, lovely from the front and lit by the singer.
Its back has teeth: once a turn, for one beat, green fangs snap shut there and are gone.
A boom in the quiet makes the whole frame flash its teeth.
At the drop it spins so fast that front and back are one thing: a mouth right round the cube, pearl fangs above and
green fangs below, that the bass prises open and the snare bites shut. Every other scene it slows enough to show both
faces chasing each other. The second drop tips the mouth on its side, so it bites from left and right, and they take turns from there.
When everything falls silent the mirror doesn't go out: it swings round to face the crowd and stays there, dim, rocking slowly. While the mirror looks away its reflection, a thin cold outline, is what the crowd sees.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Beautiful Lies VIP (Original Mix)", "artist": "B-complex", "bpm": 174.0, "seconds": 460}
SWATCHES = {"pearl": "#fff1e6", "blush": "#ff9ec8", "sea": "#7fd8ff", "venom": "#2bff3c", "gum": "#006b3a"}
KNOBS = {"mirror": Knob(1.0, 0.2, 1.4), "fangs": Knob(1.0, 0.2, 1.4)}
PADS = {"bite": Pad("fire", "venom")}
FANGS = 12


def setup(cube):
    at = Place(cube)
    side = np.arctan2(at.z, at.y) / (2 * np.pi) % 1.0
    return {"voice": Hero("voice", 260, 1200), "bass": Hero("bass"), "score": Score(), "plunge": Plunge(), "at": at,
            "ways": ((at.y, at.around), (at.x, side)), "turn": 0.125, "clock": 0.0, "creep": 0.0,
            "open": 0.0, "bite": 0.0, "ripple": 9.0, "alone": 0.0, "rock": 0.0}


class Plunge:
    """Hears this song's drops by weight alone. Its long quiet stretches have single booms as loud as a drop.

    So every boom opens the mouth, and it stays open only if the roar behind it holds.
    ``down`` is True while it's open, ``sure`` once the roar has held, ``hit`` on the frame it opens,
    ``since`` counts beats from there and ``count`` the real drops.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.quick = self.body = self.slow = self.heard = self.steady = self.thin = 0.0
        self.most, self.since, self.count = 1e-3, 999.0, 0
        self.down = self.sure = self.hit = False

    def hear(self, audio, dt, beats):
        self.hit = False
        if dt <= 0:
            return self
        wave = audio.wave
        now = 0.3 * audio.level if wave is None or len(wave) < 64 else float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        self.heard += beats
        self.since = min(999.0, self.since + beats)
        for name, lag in (("quick", 0.03), ("body", 0.45), ("slow", 4.0)):
            setattr(self, name, getattr(self, name) + (now - getattr(self, name)) * (1 - np.exp(-dt / lag)))
        self.most = max(self.quick, self.most * np.exp(-dt / 200))
        self.steady = self.steady + beats if self.body > 0.45 * self.most else 0.0
        if not self.down:
            leap = self.quick > 2.0 * self.body + 0.01 and self.quick > 0.7 * self.most and self.since > 3
            if self.heard > 24 and (leap or self.steady > 24):
                self.down = self.hit = True
                self.since = self.thin = 0.0
        elif not self.sure:
            if self.since > 3:
                self.sure = self.down = self.body > 0.45 * self.most
                self.count += self.sure
        else:
            self.thin = self.thin + beats if self.body < 0.38 * self.most else 0.0
            if self.thin > 2:
                self.down = self.sure = False
        return self


def oval(y, turn):
    """The mirror's outline on the frame: below 0 inside, 0 at the rim. ``turn`` is -1 to 1, 0 dead ahead."""
    return np.square(turn / 0.36) + np.square(y / 1.13) - 1


def fangs(y, turn, count, gap, reach):
    """Teeth from both ends with a gap between the jaws: points on the posts, stubs on the rails."""
    beside = np.abs(turn * count / 2 % 1.0 - 0.5) * 2  # 0 down the middle of a tooth
    return np.clip((np.clip((np.abs(y) - gap) / reach, 0, 0.62) - beside) * 9, 0, 1)


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    at, voice, bass = st["at"], st["voice"], st["bass"]
    s = st["score"].follow(f, voice)
    ear, beats = s.ear, dt / s.span
    bass.hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st.update(clock=0.0, open=0.0, bite=0.0, ripple=9.0)
        st["plunge"].clear()
    p = st["plunge"].hear(f.audio, dt, beats)
    scene = int(p.since // 32) if p.down else 0
    alive = min(1.0, 4 * f.energy)
    st["ripple"] = 0.0 if voice.note else st["ripple"] + beats
    st["bite"] = 1.0 if (ear.snap and p.down) or f.pad["bite"].pressed else st["bite"] * np.exp(-beats / 0.55)
    st["creep"] = (st["creep"] + beats / (4 * FANGS)) % 1.0

    number = p.count + (not p.sure)
    way = (number + 1 + scene // 2) % 2  # every second drop, the mouth is on its side
    y, around = st["ways"][way]
    mouth = p.down and scene % 2 == 0
    st["clock"] = 0.0 if p.hit else (st["clock"] + beats) % 8

    if mouth:
        want = 0.10 + 0.62 * bass.level * (1 - st["bite"])
        want = max(want, 0.95 * np.exp(-p.since / 0.8))
        st["open"] += (want - st["open"]) * (1 - np.exp(-dt / 0.035))
        place = (around + st["creep"]) % 1.0
        zig = np.abs(place * FANGS % 1.0 - 0.5) * 0.76 - 0.19  # one line that both jaws are cut along
        off = y - zig
        gap = st["open"]
        thick = 0.27 + 0.10 * st["bite"] + 0.45 * np.exp(-p.since / 2.5)
        up = np.clip((off - gap) * 30, 0, 1) * np.clip((gap + thick - off) * 30, 0, 1)
        down = np.clip((-off - gap) * 30, 0, 1) * np.clip((gap + thick + off) * 30, 0, 1)
        # a gleam goes round far faster than the teeth: the last sign that this is a mirror
        gleam = np.clip(1 - np.abs((around - 0.5 * p.since) % 1.0 - 0.5) / 0.09, 0, 1)
        root = np.clip((np.abs(place * FANGS % 1.0 - 0.5) - 0.34) * 20, 0, 1) * (np.abs(y) > 0.9) * max(0.0, 0.9 * gap - 0.25)
        power = (0.70 + 0.30 * max(st["bite"], ear.thump)) * k["fangs"]
        rgb += c["pearl"] * ((up * (0.8 + 0.5 * gleam) + root * (y > 0)) * power)[:, None]
        rgb += c["venom"] * ((down * (0.9 + 0.4 * gleam) + root * (y < 0)) * power)[:, None]
    else:
        fast = p.down
        # Nobody left singing: it finds the front, where the crowd is, and rocks there
        alone = float(f.energy < 0.06 and not fast)
        st["alone"] += (alone - st["alone"]) * (1 - np.exp(-beats / (4 if alone else 1)))
        alone = st["alone"]
        st["rock"] += beats / 16
        rest = (0.75 + 0.06 * np.sin(2 * np.pi * st["rock"]) - st["turn"] + 0.5) % 1.0 - 0.5
        st["turn"] += rest * alone * (1 - np.exp(-beats / 3))
        st["turn"] = (st["turn"] + (1 - alone) * beats / (4 if fast else 8 if s.drive > 0.4 else 16)) % 1.0
        alive = max(alive, 0.62 * alone)
        front = ((around - st["turn"]) % 1.0 - 0.5) * 2
        back = (front % 2.0) - 1.0  # 0 behind the mirror
        q = oval(y, front)
        glass = np.clip(-q * 14, 0, 1)
        rim = glass * np.clip((q + 0.42) * 14, 0, 1)
        wave = np.clip(1 - np.abs(np.sqrt(np.maximum(q + 1, 0)) - 0.35 * st["ripple"]) / 0.13, 0, 1) * glass
        tint = 0.5 + 0.5 * np.sin(5 * y + 7 * front + 0.5 * f.t)
        ghost = 0.16 * alone * (0.5 + 0.5 * np.sin(2 * np.pi * (y * 0.8 + st["rock"] * 2)))  # breath on the glass
        nacre = c["pearl"] * (0.62 + 0.38 * tint)[:, None] + (c["blush"] * 0.30) * (1 - tint)[:, None] + (c["sea"] * 0.16) * tint[:, None]
        sung = max(voice.level * voice.shine, 0.75 * fast)
        rgb += nacre * ((rim * (0.42 + 0.58 * sung) + glass * (0.03 + 0.17 * sung + ghost) + wave * 0.6 * voice.shine)
                        * alive * s.hero_light * k["mirror"])[:, None]
        # and its reflection, a thinner cold outline on the far side, so there's always one facing the crowd
        q = oval(y, back)
        ring = np.clip(-q * 14, 0, 1) * np.clip((q + 0.30) * 14, 0, 1)
        rgb += (0.6 * c["sea"] + 0.4 * c["blush"]) * (ring * (0.34 + 0.40 * sung) * alive * s.hero_light * k["mirror"])[:, None]
        bar = st["clock"]
        if fast:
            shut, seen = 0.12 + 0.55 * bass.level * (1 - st["bite"]), 1.0
        else:  # one beat in every eight
            into = bar - 4
            seen = 1.0 if 0 <= into < 1 else 0.0
            shut = max(0.10, 0.85 * (1 - 3.2 * into))
        seen = max(seen, min(1.0, 2 * st["bite"]) * (not fast))
        if seen > 0.02:
            jaw = fangs(y, back, 22, shut, 0.75) * (np.abs(back) < 0.36)
            rgb += c["venom"] * (jaw * seen * alive * s.light * k["fangs"])[:, None]
    # a wet spark on one lower corner for each kick, so the frame is felt under the mirror
    if s.drive > 0.4 and not p.down:
        foot = at.gaps[:, [0, 5, 1, 4][ear.beats % 4]]
        rgb += c["gum"] * ((foot < 0.13 + 0.1 * ear.thump) * ear.thump * 0.9 * s.light)[:, None]
    f.light("bite", c["venom"], 0.25 + 0.75 * st["bite"])
