"""A cable-stayed bridge losing its stays. A bone-white tower stands on one front post, with a few steel-blue stays
strung from its head across the front, and every kick loads the next one. One line has come loose: it hangs taut along
the roof, drops just before the snare and slaps the deck flat and orange, then lashes back up in a long S.
When the weight goes the stays go dark one by one, until only the tower stands. The first drop is the line parting:
the whole front deck slaps orange on the beat with both front posts white. The second is the bridge going: the stays
snap, and the tower itself falls across the front, over the roof and down the far side, and lies there white.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "6273449_Whip_Slap_Original_Mix", "artist": "", "bpm": 174, "seconds": 231}
SWATCHES = {"bone": "#fff1d6", "steel": "#2f7dff", "hot": "#ff5a08", "thread": "#ff9a3c"}
STAYS = 5
LATER = 250  # beats
PINS = (44.18, 154.53)  # where the weight lands, in the song's own seconds, for a deck that says where it is


class Weight:
    """The low end as it's heard right now: when it lands, and how long it has been gone."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.env = self.slow = self.level = 0.0
        self.quiet, self.since, self.seen, self.was, self.landed, self.left = 0.0, 99.0, False, None, False, 99.0

    def hear(self, f, beats, beat):
        if f.discontinuity:
            self.clear()
        dt, wave = f.dt, f.audio.wave
        low = 0.4 * f.audio.bass
        if wave is not None and len(wave) >= 64:
            total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
            low = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        self.env = max(low, self.env * np.exp(-dt / 0.25))
        self.level = min(1.0, self.env / 0.62)
        self.since += beats
        self.seen = self.seen or self.level > 0.35
        self.quiet = 0.0 if self.level > 0.13 else self.quiet + beats
        self.landed, self.left = False, 99.0
        here = getattr(f.track, "elapsed", None) if f.track else None
        if here is not None:
            ahead = [p - here for p in PINS if p > here]
            self.left = min(ahead) / beat if ahead else 99.0
            self.landed = self.was is not None and any(self.was < p <= here < self.was + 0.5 for p in PINS)
        elif self.env > 0.36 and self.env > 2.2 * self.slow and self.since > 24:
            self.landed = True
        self.was = here
        if self.landed:
            self.since = 0.0
        self.slow += (self.env - self.slow) * (1 - np.exp(-dt / 1.6))
        return self


def setup(cube):
    at = Place(cube)
    faces = []
    for front in (True, False):
        k = np.flatnonzero(at.z > 0.7 if front else at.z < -0.7)
        x, y = at.x[k].astype(np.float32), at.y[k].astype(np.float32)
        faces.append({"k": k, "x": x, "y": y, "lane": at.lane[k].astype(np.float32), "grain": at.grain[k]})
    k = np.flatnonzero((np.abs(at.z) < 0.7))  # the four rails that join front to back
    return {"hero": Hero("drums"), "score": Score(), "weight": Weight(), "first": -1.0, "over": False, "alone": 0.0, "faces": faces, "joins": (k, at.x[k], at.y[k], at.z[k]),
            "tau": 9.0, "every": 2.0, "load": 0.0, "slap": 0.0, "step": 0, "act": 0, "acted": 0.0, "clock": 0.0,
            "fast": 0.0, "slow": 0.0, "most": 1e-3, "parted": 999.0, "gone": 0, "hits": 0}


def height(tau, every):
    """Where the loose line is: -1 slapped flat, 1 taut on the far side."""
    if tau < 0:
        return -1.0
    fall = every - 0.32
    if tau < fall or tau > every + 0.5:  # back up, or nothing came, so stay up
        return 1 - 2 * float(np.exp(-(tau / 0.33) ** 1.4))
    return max(-1.0, 1 - 2 * ((tau - fall) / 0.32) ** 2)


def whip(rgb, face, tau, every, flip, turn, tint, hot, bright):
    """The loose line, drawn from where it was a moment ago to where it is now."""
    a, b = (face["x"], face["y"]) if not turn else (face["y"], face["x"])
    now, was = height(tau, every), height(tau - 0.05, every)
    bend = 0.55 * np.exp(-tau / 0.55) * min(1.0, tau * 5) if tau < every else 0.0
    curve = bend * np.sin(4.4 * a - 7.0 * tau)
    b = b * flip - curve
    lo, hi = min(now, was) - 0.11, max(now, was) + 0.11
    body = np.clip((b - lo) * 25, 0, 1) * np.clip((hi - b) * 25, 0, 1)
    if now > 0.85:  # hanging taut, a thin line along the outside
        body = np.where(b > 0.93, 0.7, 0.0)
    on = np.flatnonzero(body > 0)
    k, body = face["k"][on], body[on, None]
    rgb[k] = rgb[k] * (1 - body) + (tint + (hot - tint) * float(np.exp(-tau / 0.5))) * (body * bright)


def slap(rgb, face, tau, flip, turn, hot, bright):
    """Flat on the deck, then splinters running out along it and up the sides."""
    a, b = (face["x"], face["y"]) if not turn else (face["y"], face["x"])
    a, b = np.abs(a), b * flip
    flat = (b < -0.72) * np.clip((a - 1.5 * (tau - 0.25)) * 12, 0, 1)
    reach = 2.4 * tau
    up = (b >= -0.72) * (np.abs(b + 0.8 - reach) < 0.16) * (face["lane"] > 0.35)
    body = flat * np.exp(-tau / 0.55) + up * np.exp(-tau / 0.4)
    on = np.flatnonzero(body > 0.02)
    k, body = face["k"][on], np.minimum(body[on, None], 1)
    rgb[k] = rgb[k] * (1 - body) + hot * (body * bright)


def crash(rgb, face, tau, side, c, alive):
    """The tower goes over: up its own post, along the roof and down the far one, then flat on the deck."""
    x, y = face["x"] * side, face["y"]
    # how far round each light is from the foot of the tower: 0-1 its post, 1-2 the roof, 2-3 the far post
    post, roof, far = x > 0.72, y > 0.72, x < -0.72
    way = np.where(post, (y + 1) / 2, np.where(roof, 1 + (1 - x) / 2, np.where(far, 2 + (1 - y) / 2, 9.0)))
    if tau < 2:  # it starts slowly and ends fast
        tip = 1 + 2 * (tau / 2) ** 2
        body = (way < tip) * np.where(way > tip - 0.5, 1.0, 0.55)
        rgb[face["k"]] = c["bone"] * (body * alive)[:, None]
        return
    down = tau - 2
    pulse = 0.60 + 0.40 * float(np.exp(-(down % 1.0) / 0.35))
    lying = (y < -0.72) * (1.0 if down < 1 else pulse)
    # what it lands on goes up both sides in splinters, hot
    up = (y >= -0.72) * (np.abs(x) > 0.72) * (y < -1 + 2.2 * min(1.0, down * 1.5)) * pulse
    rgb[face["k"]] = c["bone"] * (lying * alive)[:, None] + c["hot"] * (up * alive)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear = s.ear
    # The ear may take this for 130 or 87. It is 174, give or take the pitch.
    span = min((s.span * k for k in (1.0, 0.5, 0.75, 1.5, 2.0)), key=lambda v: abs(v - 60 / 174))
    beats = f.dt / span
    w = st["weight"].hear(f, beats, span)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(tau=9.0, parted=999.0, fast=0.0, slow=0.0, gone=0, first=-1.0, over=False, alone=0.0)
    for name in ("clock", "tau", "acted", "parted"):
        st[name] += beats
    st["load"] *= np.exp(-beats / 0.45)
    loud = float(np.sqrt(np.square(f.audio.wave).mean())) if f.audio.wave is not None and len(f.audio.wave) else f.energy * 0.3
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 1.5))
    calm = s.drive < 0.45

    if w.landed:
        here = getattr(f.track, "elapsed", None) if f.track else None
        if st["first"] < 0:
            st["first"] = st["clock"]
        # The tower only goes the second time the whole song lands, a good three hundred beats after the first
        st["over"] = here > 100 if here is not None else st["clock"] - st["first"] > LATER
        st["parted"], st["acted"], st["tau"] = 0.0, 0.0, 0.0
        st["act"], st["gone"] = 1 if st["over"] else 0, 0
    elif st["acted"] > 32 and ear.beat and not calm:
        st["acted"], st["gone"] = 0.0, 0
        st["act"] += 1
    kind = st["act"] % 4  # the deck, the sideways lash, the fan giving way, two lines at once
    side = -1 if st["act"] % 2 == 0 else 1

    if ear.kick:
        st["load"] = 1.0
        st["step"] += 1
    if ear.snap and st["tau"] > 0.85 and not calm:
        if st["tau"] < 4.5:
            st["every"] += (min(4.0, max(1.0, st["tau"])) - st["every"]) * 0.5
        st["tau"] = 0.0
        st["gone"] = (st["gone"] + 1) % (STAYS - 1)
    load, tau, every = st["load"], st["tau"], st["every"]
    full = float(np.clip((s.drive - 0.3) / 0.4, 0, 1))
    built = min(1.0, 0.35 + s.opened / 48)
    # Measured against the loudest a record gets, so the build stays small
    power = 0.42 + 0.58 * float(np.clip((st["fast"] - 0.36) / 0.20, 0, 1))
    # The weight has gone: the stays and the loose line go dark, and only the tower is left
    alone = float(np.clip((w.quiet - 2) / 7, 0, 1)) if w.seen and w.quiet < 44 else 0.0
    if w.left < 2:
        alone = 1.0
    st["alone"] = alone = max(alone, st["alone"] * float(np.exp(-beats / 0.5)))
    rest = 1 - alone
    event = st["parted"] < 10 and w.quiet < 2  # a single boom doesn't get to hold the lights up

    for n, face in enumerate(st["faces"]):
        k, x, y = face["k"], face["x"], face["y"]
        part = 1.0 if n == 0 else 0.5
        if event and st["over"]:
            if n == 0:
                crash(rgb, face, st["parted"], side, c, alive)
                if st["parted"] < 1.2:  # the stays let go: blue ends flung down across the deck
                    fly = (y < -0.72) & (np.abs((x * side + 1.1 * st["parted"]) * 2.5 % 1.0 - 0.5) < 0.22)
                    rgb[k[fly]] += c["steel"] * (1.1 - 0.8 * st["parted"]) * alive
            continue
        if event:
            tick = 0.62 + 0.38 * float(np.exp(-(st["parted"] % 1.0) / 0.35))
            hold = 1.0 if st["parted"] < 1 else tick
            if n == 0:
                deck, posts = y < -0.72, (np.abs(x) > 0.72) & (y >= -0.72)
                rgb[k[deck]] = c["hot"] * (hold * alive)
                rgb[k[posts]] = c["bone"] * (hold * alive)
                whip(rgb, {**face, "k": k}, tau, every, 1, False, c["thread"], c["hot"], 0.95 * alive)
            continue

        away = 1 - x * side  # distance from the tower
        # --- the tower, and the load of each kick running down it ---
        two = kind == 3 and full > 0.5 and rest > 0.5
        wide = 0.10 + 0.18 * (full * power * load > 0.35 or alone > 0.6)  # a kick fattens it
        mast = (away < wide) | (two & (away > 2 - wide))
        run = 1 - 2.2 * (1 - load)
        beam = 0.20 + 0.34 * full * power * load + 0.80 * (np.abs(y - run) < 0.26) * min(1.0, 2 * load) * (0.4 + 0.6 * power)
        beam = beam * (y < -1 + 2.05 * max(built, 1 - full)) * (1.0 if not calm else 0.6)
        on = np.flatnonzero(mast)
        rgb[k[on]] += c["bone"] * (beam[on] * part * (1 if n == 0 else rest) * alive)[:, None]

        # --- the stays: a few long marks across the front, one half loaded by each kick ---
        if n == 0 and rest > 0.02:
            down = np.maximum(1 - y, 0)
            slot = np.arctan2(down, np.maximum(away, 1e-3)) / (np.pi / 2) * (STAYS + 1)
            near = np.rint(slot)
            strung = (near >= 1) & (near <= max(2, round(STAYS * built * rest)))
            if kind == 2 and full > 0.5:
                strung &= near > st["gone"]
            mine = (near + st["step"]) % 2 < 1
            body = strung & mine & (np.abs(slot - near) < 0.30 + 0.12 * ear.rumble) & (away > 0.28) & (y < 0.72)
            glow = ((0.25 + 0.30 * ear.rumble) * power + 0.55 * load * power) * (0.4 if calm else 1.0)
            rgb[k[body]] += c["steel"] * (glow * rest * alive)

        late = tau - 0.18 * n
        amount = full * part * alive * power * rest
        if amount > 0.02:
            turn = kind == 1
            flip = 1 if not turn else side  # sideways it goes from the tower to the far post
            whip(rgb, face, late, every, flip, turn, c["thread"], c["hot"], 0.95 * amount)
            if late >= 0 and late < 2.5:
                slap(rgb, face, late, flip, turn, c["hot"], 1.1 * amount)
            if two and n == 0:
                whip(rgb, face, late, every, -flip, turn, c["steel"], c["hot"], 0.85 * amount)
                if late >= 0 and late < 2.5:
                    slap(rgb, face, late, -flip, turn, c["hot"], 0.8 * amount)
        if full < 0.98 and rest > 0.02:
            # one line left along the roof, coming apart strand by strand
            fray = min(0.75, s.calm / 48) * (np.abs(x) < 0.95)
            line = (y > 0.8) & (face["grain"] > fray)
            tremble = 0.55 + 0.45 * np.sin(6.283 * (st["clock"] * 2 + 3 * x))
            on = np.flatnonzero(line)
            rgb[k[on]] += (c["hot"] + (c["thread"] - c["hot"]) * load) * (
                tremble[on] * (0.5 + 0.5 * ear.voice) * (1 - full) * part * rest * alive)[:, None]

    # The slap goes through to the back along the deck
    hit = st["parted"] if event else tau
    if hit < 1.2 and (event or full * rest > 0.02):
        k, x, y, z = st["joins"]
        edge = 1 - 2.6 * hit
        body = (np.abs(z - edge) < 0.30) & (y < 0 if event or kind in (0, 2) else x * side < 0 if kind == 1 else y < 9)
        rgb[k[body]] += c["hot"] * (0.9 * (1 if event else full * rest * power) * alive * np.exp(-hit / 0.6))
    rgb *= 1.0 if event else max(float(s.light), 0.55 * alone)
