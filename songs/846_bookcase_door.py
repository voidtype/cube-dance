"""A speakeasy behind a bookcase. The front face is one tall wall hung on a centre pin. This side of it is
books: oxblood, tan and olive spines with dark gaps, shuffling on the kick. The other side is the bar: absinthe
green bottles with brass necks. As the wall turns, its two brass edges leave the posts and slide in along the
top and bottom rails, meet in the middle and open out again with the other side showing.

Before the bass comes in it only peeps: each snare nudges it ajar and a thin green line leaks out down the two
posts, never more. The singer is the brass lamp over the door. When the band swells with no bass under it, only the lamp
is left. Then the bass lands, the wall snaps round and the whole bar stands there in solid green for a bar before it
starts to spin and fling bottles down the depth of the cube. Later it splits into saloon doors on an otherwise dark cube, then
twists so its top and bottom turn against each other in a storm of bottles, then struts round a quarter turn a beat.
Whenever the bass goes, the books are back as if nothing happened.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "3836553_Swing_Break_feat__Kate_Mullins_Original_Mix", "artist": "", "bpm": 110.0, "seconds": 300}
SWATCHES = {"oxblood": "#a81c10", "tan": "#b0581a", "olive": "#5c4a10", "absinthe": "#3cff4a",
            "brass": "#ffb02e", "lamp": "#ffe2a0"}


class Bass:
    """Hears the bass come back, and the song get louder with it. ``away`` while it's gone,
    ``hush`` when nearly everything is, or when the band swells up with nothing under it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.mean = self.loud = self.usual = self.quiet = self.heard = self.time = self.stay = self.swell = 0.0
        self.peak, self.since, self.drop, self.away, self.hush = 0.03, 999.0, False, False, False

    def hear(self, f, dt, beats):
        self.drop = False
        wave = f.audio.wave
        if dt <= 0 or wave is None or len(wave) < 64:
            return self
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        low = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        now = float(np.sqrt(np.square(np.asarray(wave)).mean()))
        self.heard += beats * (now > 0.004)
        self.time += dt * (now > 0.004)
        self.since = min(999.0, self.since + beats)
        self.fast += (low - self.fast) * (1 - np.exp(-dt / (0.05 if low > self.fast else 0.25)))
        self.mean += (self.fast - self.mean) * (1 - np.exp(-beats / 3))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.3))
        self.usual += (now - self.usual) * (1 - np.exp(-dt / 7))
        usual = self.usual / (1 - np.exp(-self.time / 7) + 1e-3)          # fair from the first second
        ready = self.quiet > 3.5 or self.peak < 0.07
        if (ready and self.fast > max(0.8 * self.peak, 0.12) and self.loud > 1.05 * usual
                and self.since > (32 if self.quiet > 10 else 60) and self.heard > 16):
            self.drop, self.since, self.quiet = True, 0.0, 0.0
        self.peak = max(self.mean, self.peak * np.exp(-dt / 200), 0.03)
        if self.fast < 0.62 * self.peak:
            self.quiet += beats
        elif self.mean > 0.7 * self.peak:
            self.quiet = 0.0
        self.away = self.quiet > 3.5 and self.since > 4
        bare = self.fast < 0.4 * max(self.peak, 0.12) and self.heard > 50 and self.since > 4
        self.swell = min(self.swell + beats, 1.0) if bare and self.loud > (1.10 if self.swell > 0.4 else 1.22) * usual else 0.0
        self.hush = self.swell > 0.4 or self.loud < 0.5 * usual and self.since > 4 and self.heard > 50
        self.stay = self.stay + beats if self.mean > 0.15 and not self.away else 0.0   # started in the thick of it
        return self


class Side:
    """Some of the lights, with their places, so each part is only worked out where it shows."""

    def __init__(self, g, idx):
        self.idx = idx
        for name in ("x", "y", "z", "lane"):
            setattr(self, name, getattr(g, name)[idx].astype(np.float32))


def setup(cube):
    at, rng = Place(cube), cube.rng
    F, B = Side(at, np.flatnonzero(at.z > 0.76)), Side(at, np.flatnonzero(at.z <= 0.76))
    # Books of uneven width along the rails, and lying in piles up the posts
    along = np.where(np.abs(F.x) < np.abs(F.y), F.x, F.y + 5)
    marks = np.concatenate((np.cumsum(rng.uniform(0.10, 0.24, 14)) - 1.05, np.cumsum(rng.uniform(0.10, 0.24, 14)) + 3.95))
    F.book = np.searchsorted(marks, along)
    tone = np.array([(0, 1, 3, 2, 0, 3)[i % 6] for i in range(len(marks) + 1)])   # 3 is a gap on the shelf
    F.tone = tone[F.book]
    F.odd = (F.book % 2).astype(np.float32)
    cell = (along * 3.5) % 1.0
    F.bottle = (cell < 0.52).astype(np.float32)
    F.neck = ((cell >= 0.52) & (cell < 0.68)).astype(np.float32)
    return {"hero": Hero("voice"), "bass": Bass(), "score": Score(), "at": at, "front": F, "back": B,
            "pos": 0.0, "thump": 0.0, "snap": 0.0, "turn": 0.0, "goal": 0.0, "peep": 0.0, "nod": 1.0,
            "full": 0.0, "fast": 0.0, "peak": 0.05, "found": 0, "since": 999.0, "dark": 0.0, "fling": 0.0, "lamp": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    F, B, h = st["front"], st["back"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span, drive = s.ear, s.span, s.drive
    if f.discontinuity:
        st.update(turn=0.0, goal=0.0, peep=0.0, full=0.0, found=0, since=999.0, fast=0.0)
        st["bass"].clear()
    step = 0.0 if f.freeze else dt / span * (-1 if f.reverse else 1)
    was = int(np.floor(st["pos"]))
    st["pos"] += step
    st["pos"] += (((f.audio.beat - st["pos"]) + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    pos = st["pos"]
    count = int(np.floor(pos))
    tick = count != was
    st["since"] = min(999.0, st["since"] + dt / span)
    bass = st["bass"].hear(f, dt, abs(step))
    wave = f.audio.wave                      # true loudness: the usual level is evened out
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 1.0))
    st["peak"] = max(st["fast"], st["peak"] * np.exp(-dt / 200), 0.05)
    roar = float(np.clip((st["fast"] / st["peak"] - 0.55) * 5, 0, 1))     # loud with a light kick is still loud
    push = max(drive, roar * (s.opened > 16))
    drop = bass.drop
    if drop:
        st["found"] += 1
        st["since"] = 0.0
    elif not st["found"] and bass.stay > 40:
        st["found"], st["since"] = 1, 8.0
    since = st["since"]
    alive = 1.0 if since < 4 else min(1.0, 3 * f.energy)
    st["full"] += ((1.0 if since < 4 else push) - st["full"]) * (1 - np.exp(-dt / (0.03 if since < 2 else 0.6)))
    full = st["full"]
    st["thump"] = 1.0 if ear.beat or drop else st["thump"] * np.exp(-dt / (0.35 * span))
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-dt / (0.45 * span))
    out = st["found"] > 0 and full > 0.4 and (not bass.away or since < 4)     # the bar is out
    reveal = out and since < 4                                # four beats of it, standing still
    scene = int(since // 32) % 4 if out else -1
    known = 0.62 if st["found"] == 0 else 1.0                 # before the first drop the lights are low
    gone = 1.0 if (bass.hush or s.togo < 1) and since > 4 else 0.0
    st["dark"] = 0.0 if drop else st["dark"] + (gone - st["dark"]) * (1 - np.exp(-dt / (0.06 if gone else 0.25)))
    lit = 1 - st["dark"]

    # --- the pin the wall turns on
    if drop:
        st["goal"] = 2 * np.pi * np.floor(st["turn"] / (2 * np.pi) + 0.5) + np.pi   # snapped round to the bar
        st["peep"] = 0.0
        ease = 0.12 * span
    elif reveal:
        ease = 0.12 * span
    elif out:
        kick = 0.55 + 0.9 * st["thump"]                       # each kick gives it another shove
        if scene == 0:
            st["goal"] += step * kick * np.pi / 2
        elif scene == 2:
            st["goal"] -= step * kick * np.pi / 2
        elif scene == 3 and tick:
            st["goal"] = np.pi / 2 * np.round(st["goal"] / (np.pi / 2)) + np.pi / 2   # a quarter turn a beat, with a swagger
        ease = 0.12 * span
    else:
        st["goal"] = 2 * np.pi * np.floor(st["goal"] / (2 * np.pi) + 0.5)   # books, and nothing to see here
        ease = 0.30 * span
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-dt / ease))
    if ear.snap and full > 0.4:
        st["nod"] *= -1
        st["peep"] = 0.75 if out and not reveal else 0.0 if reveal else 0.52
    st["peep"] *= np.exp(-dt / (0.5 * span))
    slow_peep = 0.42 * (1 - full) * (0.5 - 0.5 * np.cos(pos * np.pi / 8))   # drifting ajar in a breakdown
    nudge = (st["nod"] * st["peep"] if scene != 1 else 0.0) + slow_peep
    turn = st["turn"] + (nudge if out else np.clip(nudge, -0.52, 0.52))

    fr = np.zeros((len(F.idx), 3), np.float32)
    bk = np.zeros((len(B.idx), 3), np.float32)

    # --- how much of the front the wall covers, and which side of it shows
    if scene == 1:                                            # saloon doors, pushed on every kick
        w = 1.0 - 0.95 * abs(np.sin(pos * np.pi / 2))
        gap = np.abs(F.x) - (1.0 - w)
        shown = 1.0 if count % 4 < 2 else 0.0
        bar = np.full(len(F.idx), shown, np.float32)
        cover = np.clip(gap * 14 + 0.5, 0, 1)
        lip = np.clip(1.5 - np.abs(gap) * 14, 0, 1) * (w < 0.96)
    else:
        angle = turn + (np.where(F.y > 0, 0.0, np.pi / 2) if scene == 2 else 0.0)
        cos = np.cos(angle)
        w = np.abs(cos)
        gap = w * 1.06 - np.abs(F.x)
        bar = np.broadcast_to(np.asarray(cos < 0, np.float32), F.x.shape)
        cover = np.clip(gap * 14 + 0.5, 0, 1)
        lip = np.clip(1.5 - np.abs(gap) * 14, 0, 1) * np.clip((0.985 - w) * 30, 0, 1)   # hidden while it's shut
        if not out:
            lip *= gap > 0                                    # leave room for the green behind it
    # books: every other one steps forward on each kick
    pick = F.odd if count % 2 else 1 - F.odd
    page = (0.50 + full * (0.20 + 1.15 * st["thump"] * pick)) * alive * (0.8 if st["found"] == 0 else 1.0)
    spines = cover * (1 - bar) * page
    for k, name in enumerate(("oxblood", "tan", "olive")):
        fr += np.asarray(c[name], np.float32) * (spines * (F.tone == k))[:, None]
    # the bar on the other side
    pour = (1.0 if reveal else 0.45 + 0.40 * st["thump"] * full + 0.15 * out) * alive
    glass = 1 - F.neck if reveal else F.bottle                # solid green at first, bottles once it moves
    fr += np.asarray(c["absinthe"], np.float32) * (cover * bar * glass * pour)[:, None]
    fr += np.asarray(c["brass"], np.float32) * (cover * bar * F.neck * pour * 1.2)[:, None]

    # --- a thin green line where the wall has left the posts, until the secret is out
    if not out:
        slit = np.clip((np.abs(F.x) - w * 1.06) * 14 + 0.5, 0, 1) * (np.abs(F.x) > 0.8)
        fr += np.asarray(c["absinthe"], np.float32) * (slit * (0.55 + 0.45 * st["snap"]) * alive)[:, None]

    # --- bottles flung out down the depth, a few or a storm of them
    st["fling"] = (st["fling"] + step * (1.25 if scene == 2 else 0.8)) % 1000.0
    many = (0.20, 0.0, 0.36, 0.12)[scene] if out and not reveal else 0.0
    if many:
        trail = (B.z * 0.75 + st["fling"] + np.round(B.lane * 3) / 3 + 0.25 * np.abs(B.y)) % 1.0
        near = 0.70 + 0.275 * np.clip(B.z, -1, 1)
        shine = near * (0.75 + 0.35 * st["thump"]) * alive
        bk += np.asarray(c["absinthe"], np.float32) * ((trail < many) * shine)[:, None]
        bk += np.asarray(c["brass"], np.float32) * (((trail >= many) & (trail < many * 1.4)) * shine)[:, None]
    # the bass rolls barrels: the back floor and roof rails, only while the band plays
    roll = np.clip((0.22 - np.abs(np.abs(B.x) - abs(pos % 2 - 1))) * 12, 0, 1) * (B.z < -0.76) * (scene != 1 and not reveal)
    bk += np.asarray(c["tan"], np.float32) * (roll * ear.rumble * full * alive * 0.8 * known)[:, None]
    fr *= s.light * lit
    bk *= s.light * lit

    # --- brass edges of the wall, brighter as she sings
    glow = s.hero_light * alive
    edge = glow * lit * (1 - 0.6 * (not out))
    fr *= (1 - 0.8 * lip)[:, None]
    fr += np.asarray(c["brass"], np.float32) * (lip * (0.35 + 0.35 * h.level + 0.45 * max(st["snap"] * full, out)) * edge)[:, None]
    # --- the lamp over the door is the singer
    st["lamp"] += (h.level * (0.4 + 0.6 * h.shine) - st["lamp"]) * (1 - np.exp(-dt / 0.06))
    reach = 0.10 + 0.62 * st["lamp"]
    lamp = np.clip((reach - np.abs(F.x)) * 10, 0, 1) * (F.y > 0.76) * np.clip(st["lamp"] * 2.2 - 0.25, 0, 1) * glow
    fr *= (1 - 0.9 * lamp)[:, None]
    fr += np.asarray(c["lamp"], np.float32) * lamp[:, None]
    rgb[F.idx] = fr
    rgb[B.idx] = bk
