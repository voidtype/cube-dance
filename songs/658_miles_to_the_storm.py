"""Counting the miles to a storm. A sheet of pale flash on the front of the cube, then amber dots tick off
the beats round its frame until a slab of slate purple rolls over the roof from the back and down the front
posts. Every round there are fewer dots, and the cloud hangs lower. Before the storm comes back the cloud thins to
one line on the roof; then a thick white bolt goes down a front post and the slab slams down the front after
it. When the weight lands, flash and slab arrive together, and now we're under it: slabs roll over one after another and lurch on every kick, or
slide across, or clap together in the middle, while each snare throws a jagged bolt down the front."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Thunder", "artist": "The Prodigy", "bpm": 134, "seconds": 247}
SWATCHES = {"flash": "#dce8ff", "slate": "#6a30e6", "mile": "#ff9a14"}
KNOBS = {"cloud": Knob(1.0, 0.5, 1.6), "roll": Knob(1.0, 0.5, 2.0)}
PADS = {"strike": Pad("fire", "flash")}
MILES = (8, 6, 5, 4, 3, 2)


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    front = z > 0.74
    rng = cube.rng
    # A lumpy skin for the cloud, the same all the way through
    lump = sum(np.sin(TAU * (a * x + b * y + c * z) + d) for a, b, c, d in
               zip(rng.uniform(-1.4, 1.4, 4), rng.uniform(-1, 1, 4), rng.uniform(-1, 1, 4), rng.uniform(0, 6, 4)))
    # Bolts: in along the top, down one post, out along the bottom, hopping between the strips as they go
    bolts = []
    for side in (-1, 1):
        for start, end in ((0.1, -0.5), (-0.6, 0.3), (0.5, 0.0)):
            path = front & (((x * side > 0.74)) | ((y > 0.74) & (x * side > start)) | ((y < -0.74) & (x * side > end)))
            far = (y < 0.74) * (0.74 - y) + (y > 0.74) * 0.0 + (y < -0.74) * np.abs(x * side - 1)
            hop = np.floor((x + 1.3 * y) * 3.2 + 9).astype(int)
            strip = np.where(np.abs(y) > 0.74, np.abs(y) > 0.93, np.abs(x) > 0.93)
            jag = (hop % 2 == 0) == strip
            bolts.append(((path & jag).astype(np.float32), (far / 3.4).astype(np.float32)))
    ring = ((np.arctan2(x, y) / TAU) % 1.0).astype(np.float32)
    return {"hero": Hero("drums"), "score": Score(fade=False), "x": x, "y": y, "z": z, "lump": (lump / 4).astype(np.float32),
            "front": front.astype(np.float32), "face": (0.45 + 0.55 * cube.xyz01[:, 2]).astype(np.float32),
            "over": (np.arctan2(y, z) / TAU).astype(np.float32),  # 0 in front, a quarter on the roof, half behind
            "ring": ring, "bolts": bolts, "bolt": 0, "struck": 9.0,
            "low": 0.0, "all": 0.0, "full": 0.9, "calm": 0.0, "under": False, "hot": 0.0, "acts": 0,
            "for": 0.0, "clock": 0.0, "round": 0, "at": 0.0, "flash": 0.0, "hush": 0.0,
            "roof": ((y > 0.74) & front).astype(np.float32)}


def weather(f, st):
    """How much of the storm is on top of us, 0-1: the sub and the loudness together."""
    w, low, loud = f.audio.wave, 0.3 * f.audio.bass, 0.25 * f.audio.level
    if w is not None and len(w) >= 32:
        mono = np.mean(w, axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        n = len(total) // 16
        low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        loud = float(np.sqrt(np.mean(np.square(mono))))
    ease = 1 - np.exp(-f.dt / 0.45)
    st["low"] += (low - st["low"]) * ease
    st["all"] += (loud - st["all"]) * ease
    now = 0.5 * st["low"] / 0.15 + 0.5 * st["all"] / 0.22
    st["full"] = max(0.9, st["full"] * np.exp(-f.dt / 300), now)
    return float(now / st["full"])


def render(f, rgb):
    st = f.state
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(low=0.0, all=0.0, calm=0.0, under=False, hot=0.0, round=0, at=0.0, hush=0.0)
    m = weather(f, st)
    alive = float(min(1.0, 4 * f.energy))
    st["calm"] = st["calm"] + beats if m < 0.54 else max(0.0, st["calm"] - 2 * beats)
    st["for"] += beats
    st["clock"] += beats
    if ear.beat:
        st["clock"] += 0.3 * (round(st["clock"]) - st["clock"])
    if not st["under"] and (m > 0.86 or m > 0.60 and st["calm"] > 16 and ear.kick):
        st.update(under=True, calm=0.0, flash=1.4, struck=0.0, clock=0.0)
        st["for"], st["acts"] = 0.0, st["acts"] + 1
    elif st["under"] and st["calm"] > 4:
        st.update(under=False, round=0, at=0.0, flash=0.0)
    # Beats without the sub. After sixteen the cloud thins out; after twenty-four it strikes.
    struck = 24 <= st["hush"] < 40 and not st["under"]  # nothing but the landing ends a strike
    st["hush"] = 0.0 if ear.drive > 0.5 and not struck or st["under"] and st["for"] < 4 else st["hush"] + f.dt * SONG["bpm"] / 60
    blow = st["hush"] - 24 if 24 <= st["hush"] < 40 else -1.0
    thin = float(np.clip((st["hush"] - 15) / 1.5, 0, 1)) if st["hush"] < 40 else 0.0
    st["hot"] += (st["under"] - st["hot"]) * (1 - np.exp(-beats / (0.1 if st["under"] else 1.0)))
    hot = float(st["hot"])
    fresh = float(np.exp(-st["for"] / 12)) * hot  # the first bars under it are the brightest
    st["flash"] *= np.exp(-beats / (0.45 + 1.1 * fresh))
    st["struck"] += beats
    if (ear.snap and st["struck"] > 0.8 and (hot > 0.5 and blow < 0 and not thin or blow > 3)) or f.pad["strike"].pressed:
        st["struck"], st["bolt"] = 0.0, (st["bolt"] + 1 + int(f.cube.rng.integers(4))) % 6
    x, y, z, lump = st["x"], st["y"], st["z"], st["lump"]
    n = f.cube.n
    slate, flash, mile = (np.zeros(n, np.float32) for _ in range(3))
    big = float(f.knob["cloud"])

    # --- counting ----------------------------------------------------------------
    if hot < 0.98:
        cold = alive * (1 - hot) * (blow < 0)
        miles = MILES[min(st["round"], len(MILES) - 1)]
        st["at"] += beats
        rolling = 3.0
        if st["at"] > miles + rolling:
            st["at"], st["flash"] = 0.0, 1.0
            st["round"] += 1
        at = float(st["at"])
        close = min(st["round"], 5) / 5
        # the cloud hangs lower every round
        base = 0.62 - 0.75 * close + 0.10 * np.sin(TAU * st["clock"] / 8)
        slate += np.clip((y - float(base) - 0.30 * lump) * 9, 0, 1) * st["face"] * float(cold * (1 - thin) * (0.20 + 0.12 * ear.thump))
        slate += (np.abs(y - 0.98) < 0.05) * st["front"] * float(0.45 * cold * thin)
        # one dot a beat round the front, left where it fell
        done = min(int(at), miles - 1)
        for k in range(done + 1):
            off = np.abs((st["ring"] - (k + 0.5) / miles + 0.5) % 1.0 - 0.5)
            age = at - k
            size = 0.030 + 0.030 * float(np.exp(-age / 0.35))
            power = (0.34 + 0.50 * float(np.exp(-age / 0.6))) * (1 if at < miles else float(np.exp(-(at - miles) / 0.4)))
            mile += np.clip((size - off) * 60, 0, 1) * st["front"] * float(cold * power * (1 - 0.45 * thin))
        if at > miles - 0.5:  # and there it comes over the roof
            go = (at - miles + 0.5) / (rolling + 0.5)
            gap = np.abs(st["over"] - (0.52 - 0.78 * go)) - 0.02 * lump
            slate += np.clip((0.105 * big - gap) * 40, 0, 1) * float(cold * (1 - thin) * (0.52 + 0.20 * ear.thump))

    # --- the strike: a bolt down one whole post, then the slab comes down after it ------
    if blow >= 0 and hot < 0.98:
        now = alive * (1 - hot) * float(np.clip((16 - blow) / 2, 0, 1))
        side = 1 if st["acts"] % 2 else -1
        tail = 1 - 2.3 * float(np.clip(blow / 0.35, 0, 1))
        flash += st["front"] * (x * side > 0.70) * (y > tail) * float(now * np.exp(-max(0.0, blow - 1.2) / 1.0))
        drop = float(np.clip((blow - 0.6) / 0.6, 0, 1)) ** 2
        head = 2.3 - 2.05 * drop + 0.40 * ear.thump * (drop >= 1) + 0.10 * lump  # its top edge, thrown up by each kick
        body = np.clip((head - y) * 14, 0, 1) * np.clip((y - head + 1.5) * 14, 0, 1) * st["front"]
        slate = slate * (1 - body) + body * float(now * (0.85 + 0.35 * ear.thump)) * (drop > 0)
        flash += np.clip(1 - np.abs(y - head) * 11, 0, 1) * st["front"] * float(0.9 * now * (drop > 0))

    # --- under it ------------------------------------------------------------------
    if hot > 0.02:
        # it moves in lurches, most of the way on the front half of each beat
        c = float(st["clock"] * f.knob["roll"]) if not f.freeze else 0.0
        c = -c if f.reverse else c
        whole = np.floor(c)
        c = float(whole + 1 - (1 - (c - whole)) ** 2.4)
        scene = (int(st["for"] // 32) + st["acts"] - 1) % 3
        beat = float(0.62 + 0.38 * ear.thump + 0.3 * fresh)
        fat = big * float(0.66 + 0.22 * ear.thump + 0.25 * fresh)
        if scene == 0:  # slabs rolling over the roof and down the front, one after another
            gap = np.abs((st["over"] + c / 8 + 0.25) % 0.5 - 0.25) - 0.025 * lump
            width = 0.085 * fat
            sheet = np.clip((width - gap) * 45, 0, 1)
            edge = np.clip(1 - np.abs(gap - width) * 55, 0, 1)
        elif scene == 1:  # the front goes across, leaning into the wind
            u = x + 0.35 * y + 0.12 * lump
            gap = np.abs((u - c * 0.35 + 0.7) % 1.4 - 0.7)
            width = 0.27 * fat
            sheet = np.clip((width - gap) * 14, 0, 1)
            edge = np.clip(1 - np.abs(gap - width) * 16, 0, 1)
        else:  # two of them clap together in the middle, every other beat
            shut = float(st["clock"] % 2)
            shut = max(0.0, 1 - shut / 1.5) if shut < 1.5 else (shut - 1.5) * 2
            gap = np.abs(np.abs(x) - 0.95 * (1 - shut) - 0.05) - 0.08 * lump
            width = 0.30 * fat
            sheet = np.clip((width - gap) * 14, 0, 1)
            edge = np.clip(1 - np.abs(gap - width) * 16, 0, 1)
        slate += sheet * st["face"] * float(hot * beat * 1.4)
        flash += edge * st["face"] * float(hot * (0.25 + 0.55 * ear.thump))

    # --- light ---------------------------------------------------------------------
    # Out in the open it's far off, a flicker along the roof. Under it, it fills the front.
    sheet_of = (st["front"] if hot > 0.5 else st["roof"]) * np.clip(0.75 + 0.9 * lump, 0.25, 1)
    flash += sheet_of * float(alive * min(1.0, st["flash"]))
    if st["struck"] < 1.5:
        path, far = st["bolts"][st["bolt"]]
        seen = np.clip((float(st["struck"]) / 0.18 + 0.15 - far) * 12, 0, 1)
        power = float(np.exp(-max(0.0, st["struck"] - 0.2) / 0.28)) * alive * (0.55 + 0.45 * hot)
        slate *= 1 - 0.8 * path * seen * power
        flash += path * seen * power
    rgb += np.stack((slate, flash, mile), 1).astype(np.float32) @ np.stack([f.colour[k] for k in ("slate", "flash", "mile")])
    f.light("strike", f.colour["flash"], 0.25 + 0.75 * float(np.exp(-st["struck"])))
