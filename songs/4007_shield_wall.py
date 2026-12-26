"""Two shield walls in the firelight. The blood-red row holds the left of the cube and the ochre row the
right, each a line of long painted shields, edge to edge. Every kick is a sword hilt on the shields, one row and
then the other. While it's quiet they stand on the front posts and the strip of bare ground between them
gets thinner and hotter every bar, and every eighth beat they hold their breath in the dark. Riff notes are spears thrown over it, along the top.

When the bass lands the rows fill the rails, solid red against solid ochre, and meet in a wide white seam
that the kicks shove most of the way across the front, with splinters flying off it. Then they break apart and charge again every bar, and in the
end one shield drops and the seam runs right through the other line."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Warrior's Dance (Edit)", "artist": "The Prodigy", "bpm": 137.0, "seconds": 174}
SWATCHES = {"blood": "#d00312", "ochre": "#e89a00", "steel": "#fff4e2", "coal": "#ff3a00"}


class Weight:
    """How much low end there is, against the loudest lately. ``land`` is True when it comes back."""

    def __init__(self):
        self.all = 0.0
        self.low, self.full, self.gone, self.since, self.now, self.lately, self.land = 0.0, 1e-3, 0.0, 99.0, 0.0, 0.0, False

    def hear(self, f):
        dt, wave, r = f.dt, f.audio.wave, 0.3 * f.audio.bass
        whole = r
        if f.discontinuity:
            self.gone, self.since, self.lately = 0.0, 99.0, 0.0
        if wave is not None and len(wave) >= 64:
            whole = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
            c = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            n = len(c) // 8
            r = float(np.sqrt(np.square((c[n:] - c[:-n]) / n).mean()))
        self.low = max(r, self.low * np.exp(-dt / 0.35))
        self.all = max(whole, self.all * np.exp(-dt / 0.35))
        self.full = max(self.full * np.exp(-dt / 120), self.full + (self.low - self.full) * (1 - np.exp(-dt)), 1e-3)
        self.now = min(1.0, self.low / self.full) * (self.low > 0.4 * self.all)  # it has to be bass, not a quiet mix
        self.lately += (self.now - self.lately) * (1 - np.exp(-dt / (1.0 if self.now > self.lately else 5.0)))
        self.since, self.land = self.since + dt, False
        if self.now < 0.5:
            self.gone += dt
        elif self.now > 0.72:
            self.land = self.gone > 0.7 and self.since > 5 and f.energy > 0.1
            self.since = 0.0 if self.land else self.since
            self.gone = 0.0
        return self


def setup(cube):
    at = Place(cube)
    rail_x = (np.abs(at.z) > 0.72) & ~at.post  # rails that run from one row to the other, with their corners
    rail_x &= ~(at.corner & (np.abs(at.x) > 0.99))
    other = np.where(at.post | at.corner, at.up * 2.0, at.z * 1.25 + 0.5)
    near = np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.2, 0.7))
    return {"hero": Hero("stab", 420, 2000), "score": Score(fade=False), "low": Weight(), "at": at,
            "rail_x": rail_x, "other": other.astype(np.float32), "near": near.astype(np.float32),
            "x": at.x.astype(np.float32), "floor": rail_x & (at.up < 0.2), "torch": at.lane * 6.28,
            "front": (at.z > 0.7), "firstrow": (at.z > 0.7) & (at.post | at.corner),
            "sky": np.flatnonzero((at.up > 0.86) & (at.z > 0.7)),
            "gap": 0.85, "aim": 0.85, "seam": 0.0, "push": 0.0, "hit": np.zeros(2), "side": 0,
            "clash": 0.0, "burst": 9.0, "loud": 0.0, "fight": False, "clock": 0.0, "began": 0.0, "bar": 0, "fights": 0,
            "spears": [], "way": 1, "heard": False, "still": 0.0, "wars": 0}


def s_bpm(f):
    """The tempo being heard, or the song's own when that isn't a likely one."""
    heard = f.audio.bpm or 0
    return heard if abs(heard / SONG["bpm"] - 1) < 0.09 else SONG["bpm"]


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    at, h, x = st["at"], st["hero"], st["x"]
    s, w = st["score"].follow(f, h), st["low"].hear(f)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["spears"].clear()
        st.update(aim=0.85, fight=False, clash=0.0, burst=9.0, heard=False, wars=0)
    ease = lambda now, to, slow: now + (to - now) * (1 - np.exp(-beats / slow))
    alive = min(1.0, 3 * f.energy)
    st["clock"] += dt * (s_bpm(f) / 60)
    wave = f.audio.wave
    if not st["heard"] and (f.energy > 0.02 if wave is None else np.abs(wave).max() > 0.01):
        st["heard"], st["clock"], st["bar"] = True, 0.0, 0  # count from the first sound
    st["still"] += beats
    if ear.kick:  # a hit after a rest lands on a bar line, so keep the count true to it
        off = (st["clock"] + 2) % 4 - 2
        if st["still"] > 1.5 and not st["fight"] and abs(off) < 0.4:
            st["clock"] -= off
        st["still"] = 0.0

    # --- the fight: shields meet when the bass lands, and part when it has gone for a while
    clash = w.land or s.drop and w.now > 0.6
    if clash:
        st["fight"], st["began"], st["bar"] = True, st["clock"], 0
        st["fights"] += 1
    elif st["fight"] and w.gone > (5 if st["clock"] - st["began"] > 8 else 2.5) * s.span:  # one lone blow is soon over
        st["fights"] -= st["clock"] - st["began"] <= 8
        st["fight"], st["aim"] = False, 0.62
    elif not st["fight"] and w.now > 0.7 and w.lately > 0.6 and ear.kick and s.opened > 12:
        st["fight"], st["began"], clash = True, st["clock"], True
    into = st["clock"] - st["began"]
    if st["fight"] and into > 16:
        st["wars"] = 1
    act = int(into // 32 + st["fights"] - 1) % 3 if into > 32 or st["fights"] > 1 else 0
    bar = int(st["clock"] // 4)
    if st["fight"]:
        phase = into % 8
        if act == 1:  # fall back, then charge
            to, st["aim"] = 0.0, 0.0 if phase % 4 > 3 or phase % 4 < 0.8 else 0.5
            if phase % 4 < 0.8 and st["bar"] != int(into // 4):
                clash = True
        elif act == 2:  # the line breaks and the winners pour through, one way and then the other
            to = 1.05 * np.sin(2 * np.pi * into / 16)
            st["aim"] = 0.0
        else:
            to, st["aim"] = st["push"], 0.0
        st["bar"] = int(into // 4)
    else:
        to = 0.0
        if bar != st["bar"]:  # a step closer
            st["bar"], st["aim"] = bar, max(0.13, st["aim"] - 0.04)
            st["hit"][:] = np.maximum(st["hit"], 0.7 * alive)
    if ear.kick:
        st["side"] ^= 1
        st["hit"][st["side"]] = 1.0
        st["push"] = (0.58 if st["side"] else -0.58) * (0.8 + 0.5 * ear.rumble)
    st["hit"] *= np.exp(-beats / 0.55)
    st["gap"] = ease(st["gap"], st["aim"], 0.16)
    st["seam"] = ease(st["seam"], to, 0.22)
    if clash:
        st["clash"], st["burst"], st["gap"] = 1.0, 0.0, 0.0
    elif ear.snap and st["fight"] and st["burst"] > 0.7:
        st["burst"] = 0.0
    st["clash"] *= np.exp(-beats / 2.0)
    st["burst"] += beats
    st["loud"] = ease(st["loud"], 1.0 if st["fight"] else 0.0, 0.1 if st["fight"] else 1.0)
    loud, gap, seam = st["loud"], st["gap"], st["seam"]
    # A sudden hole in the bass: everyone holds still in the dark
    room = 1 - 0.8 * float(np.clip(1.6 * (w.lately - w.now) - 0.15, 0, 1)) * (st["burst"] > 0.6)
    if not st["fight"] and st["clock"] % 8 > 7:  # a held breath before each second step, and before the clash
        room = 0.06

    # --- shields
    left = x < seam
    deep = np.where(left, seam - gap - x, x - seam - gap)  # how far behind the front of its row
    held = (deep > 0) | ~st["rail_x"]
    held &= st["rail_x"] | (np.sign(x) == np.where(left, -1, 1)) | (act == 2)
    cell = np.where(st["rail_x"], deep / 0.8, st["other"])
    p = cell % 1.0
    off = np.abs(p - 0.5)
    # Solid shields edge to edge on the front. Behind it every other one, so there's still darkness.
    odd = (np.floor(cell).astype(int) % 2 == 0) | st["front"]
    ring = (off > 0.475) & held & odd
    paint = held & (off < 0.46) & odd
    # Until they fight the rows are on the front posts, and after the first battle on the sides too
    stand = np.where(st["firstrow"], 1.0, np.where(st["rail_x"], loud, max(loud, 0.85 * st["wars"])))
    fire = 0.75 + 0.25 * np.sin(st["clock"] * 2.6 + st["torch"]) * np.sin(st["clock"] * 1.7 + 2 * x)
    beat = np.where(left, st["hit"][0], st["hit"][1])
    tone = paint * stand * fire * st["near"] * (0.34 + 0.24 * loud + (0.45 + 0.1 * loud) * beat) * alive
    metal = ring * stand * (0.12 + 0.7 * beat) * st["near"] * alive

    # --- bare ground, hotter as it thins, and the seam where they meet
    middle = np.abs(x - seam)
    heat = np.clip(1.25 - gap, 0.45, 1) ** 2
    bare = st["floor"] * (deep < 0) * heat * (0.5 + 0.65 * fire) * (1 - loud * 0.5) * alive
    width = 0.22 + 0.13 * st["clash"] + 0.05 * beat
    joined = st["rail_x"] * np.clip(1 - 6 * gap, 0, 1) * loud * st["near"]
    white = joined * (middle < width) * (0.75 + 0.5 * st["clash"])
    halo = joined * (middle < width + 0.1) * (0.35 + 0.4 * st["clash"])
    # splinters run out from the seam, then up the posts
    trip = middle + np.where(at.post, 0.6 * at.up, 0)
    front = 1.9 * st["burst"]
    splint = (trip < front) & (trip > front - 0.55) & (((3 * at.up + 3 * x) % 1.0) > 0.6) & ~(st["front"] & st["rail_x"])
    chips = splint * loud * np.exp(-st["burst"] / 0.8) * (0.5 + 0.6 * st["clash"]) * (at.up > 0.12)

    red, yellow = tone * left, tone * ~left
    layers = np.stack((red, yellow, metal + white, bare + halo + chips), 1)
    rgb += (layers * (room * (1 - 0.25 * h.shine))).astype(np.float32) @ np.stack(
        (c["blood"], c["ochre"], c["steel"], c["coal"]))

    # --- spears over the gap, one for each note
    if h.note and len(st["spears"]) < 4:
        st["way"] = -st["way"]
        st["spears"].append([0.0, st["way"]])
    sky = st["sky"]
    for spear in st["spears"]:
        spear[0] += beats
        tail = (-1.15 + 2.6 * spear[0]) - x[sky] * spear[1]
        shaft = np.clip(1 - tail / 0.65, 0, 1) * (tail > 0)
        rgb[sky] += (c["steel"] * shaft[:, None] ** 2 + c["ochre"] * 0.35 * shaft[:, None]) * (1.2 * alive * room)
    st["spears"] = [v for v in st["spears"] if v[0] < 1.15]
