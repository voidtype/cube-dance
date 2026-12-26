"""Night is a blue cloth held up by two hands at the front top corners. Solid folds with silver hems run out from the
middle, down both posts and along the floor, one shake on every other beat, and the crumbs that fly off stick to the
dark behind as stars. When the bass goes, the cloth slips down until only its silver hem is left on the floor. The
drop whips it over the roof in less than half a beat, and the room underneath is disco copper at full blaze: a table round
the floor whose plates change places on the beat, and candles that dance with the kick and sing with the voice. Each
time the room is a different one: candles, a chandelier hung upside down, couples waltzing, mirrors. In every breakdown the night
closes over it again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "At Night (Kid Creme Funksta Remix) - Shakedown", "artist": "", "bpm": 125, "seconds": 487}
SWATCHES = {"silver": "#e6efff", "night": "#1230ff", "copper": "#ff6418", "rose": "#ff9a5a", "flame": "#fff1d2"}

STARS = 44


class Weight:
    """Hears the bass leave and come back, on the very frame it does. ``gone`` is seconds without it."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.peak = self.usual = self.heard = self.gone = self.away = 0.0
        self.full, self.since, self.count, self.hit = 0.02, 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + dt / s.span)
        self.away = max(self.gone, self.away - 3 * dt)  # remembered for a moment while the bass swells
        self.peak = max(loud, self.peak * np.exp(-dt / 0.5))
        self.full = max(loud, self.full * np.exp(-dt / 120), 0.02)
        jump = loud > 0.5 * self.full and loud > 0.03 and loud > 2.5 * self.usual
        back = self.heard > 4 and jump and (self.away > 1.2 or loud > 4.5 * self.usual)
        self.hit = bool(self.since > 12 and (back or s.drop))
        self.usual += (self.peak - self.usual) * (1 - np.exp(-dt / 1.3))
        self.gone = self.gone + dt if self.peak < 0.42 * self.full and self.heard > 4 else 0.0
        if self.hit:
            self.since, self.gone, self.away = 0.0, 0.0, 0.0
            self.count += 1
        return self


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = at.x, at.y, at.z
    front, back, roof, low = z > 0.70, z < -0.70, y > 0.70, y < -0.70
    # Along the cloth as it flies: 0 at the hem in front, 1 at the grip, 2 across the roof, 3 at the floor behind
    along = np.where(roof, 1.5 - z / 2, np.where(front, (y + 1) / 2, np.where(back, 2.5 - y / 2, 1.5 - z / 2)))
    # Down the cloth as it hangs: 0 in the middle of the top, 1 at the hands, 2 at the feet, 3 in the middle of the hem
    down = np.where(roof, np.abs(x), np.where(low, 3 - np.abs(x), 1.5 - y / 2))
    ring = np.where(front, (x + 1) / 2, np.where(x > 0.70, 1 + (1 - z) / 2, np.where(back, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    star = np.full(cube.n, STARS)
    sky = np.flatnonzero(~front & (y > -0.6) & ~at.corner)
    for k, i in enumerate(rng.choice(sky, STARS, replace=False)):
        near = np.arange(max(0, i - 8), min(cube.n, i + 9))
        star[near[at.run[near] == at.run[i]]] = k
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "weight": Weight(), "at": at,
            "along": along.astype(np.float32), "down": down.astype(np.float32), "ring": ring.astype(np.float32), "star": star,
            "front": front, "hem": front & low, "lintel": front & roof, "sill": front & roof & (y > 0.90), "low": low, "roof": roof,
            "born": np.full(STARS + 1, -1.0), "count": 0, "room": False, "sweep": 9.0, "turns": 0, "singer": 0,
            "sing": np.zeros(4), "step": 9.0, "steps": 0, "lid": 0.0, "back": 9.0, "bass": 0.0}


def _stick(st, many):
    """Crumbs land and stay. When the sky is full the oldest are shaken off."""
    for _ in range(many):
        st["born"][st["count"] % STARS] = 0.0
        st["count"] += 1


def _add(rgb, tone, power):
    """Add light only where there is some."""
    i = np.flatnonzero(power)
    if len(i):
        rgb[i] += np.multiply.outer(power[i].astype(np.float32), tone)


def _night(f, rgb, s, up, beats, alive, hop):
    """The cloth, hanging across the front."""
    st, c, at, hero = f.state, f.colour, f.state["at"], f.state["hero"]
    down, front = st["down"], st["front"]
    # With the bass gone it slips to the floor, and is all hem by the last bar of every four
    gone = up.gone / s.span - 1.0
    lid = 0.0
    if gone > 0:
        part = gone % 16
        lid = min(1.0, part / (12.0 if up.count else 3.0))
        if gone > 16 and part < 3:
            lid = 1 - part / 3  # shaken out once more
    st["back"] = 0.0 if up.gone > 0 else st["back"] + f.dt
    if up.gone > 0 or st["back"] > 0.8:  # while the bass is only just swelling, the hem stays where it is
        st["lid"] += (lid - st["lid"]) * (1 - np.exp(-beats / 0.25))
    lid = 2.02 * st["lid"]
    hung = front & (down >= lid)
    fallen = st["lid"] > 0.93
    if not fallen:
        fold = (down * 1.15 - 0.5 * (st["steps"] + hop)) % 1.0
        grown = min(1.0, s.opened / 48)
        wide = 0.34 + 0.26 * grown
        _add(rgb, c["night"], (hung & (fold < wide)) * (0.30 + 0.60 * fold / wide) * alive)
        _add(rgb, c["silver"], (hung & (fold >= wide) & (fold < wide + 0.11)) * (0.6 + 0.25 * grown) * alive)
        # The hands, reaching for each other with the voice
        hands = 0.86 - 0.70 * hero.level
        if lid < 0.5:
            _add(rgb, c["silver"], (st["sill"] & (np.abs(at.x) > hands)) * (0.2 + 0.6 * hero.level) * alive)
        # Every other beat the hem cracks along the floor, from the middle outwards
        if s.drive > 0.4 and s.opened >= 8 and st["steps"] % 2 and st["step"] < 0.9:
            crack = 1.1 * (1 - np.exp(-(st["step"] + 0.05) / 0.12))
            _add(rgb, c["silver"], (st["hem"] & (np.abs(at.x) < crack) & (np.abs(at.x) > 1.25 * (st["step"] - 0.2))) * (0.5 + 0.3 * grown))
        if f.state["score"].ear.beat and st["steps"] % 2 and alive > 0.3:
            _stick(st, 2 + min(3, s.opened // 32))
    else:
        _add(rgb, c["silver"], st["hem"] * (0.45 + 0.35 * hero.level) * alive)
    # The stars, out of sight when only the hem is left
    born = st["born"]
    born[:STARS] = np.where(born[:STARS] >= 0, born[:STARS] + beats, -1.0)
    shine = np.where(born >= 0, 0.45 + 0.8 * np.exp(-born / 0.8) + 0.35 * hero.level, 0.0)
    shine[-1] = 0.0
    _add(rgb, c["silver"], shine[st["star"]] * ((0.4 + 0.6 * alive) * max(0.0, 1 - 1.1 * st["lid"])))


def _room(f, rgb, s, up, beats, alive, hop):
    """The disco under the cloth. Four of them, one after the other."""
    st, c, at, hero = f.state, f.colour, f.state["at"], f.state["hero"]
    ear, y, ring = s.ear, at.y, st["ring"]
    kind = (max(up.count, 1) - 1 + st["turns"]) % 4
    fresh = max(0.0, 1.0 - max(0.0, up.since - 1.5) / 1.0) if up.since < 3 else 0.0  # the blaze of the first two beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.15)))
    lift = np.exp(-st["step"] / 0.35)
    odd = st["steps"] % 2
    hanging = kind == 1
    table = st["roof"] if hanging else st["low"]
    # The voice picks a candle, the kick makes two of them jump
    if hero.note:
        st["singer"] = (st["singer"] + (1 if kind % 2 == 0 else 3)) % 4
        st["sing"][st["singer"]] = 1.0
    st["sing"] *= np.exp(-beats / 0.6)
    if hero.on:
        st["sing"][st["singer"]] = max(st["sing"][st["singer"]], hero.level)
    if kind == 2:  # couples waltzing round floor and roof, turning about each other
        go = (st["steps"] + hop) * 0.25
        swing = 0.24 + 0.14 * np.cos((st["steps"] + hop) * np.pi / 2)
        for where, way in ((st["roof"], 1), (st["low"], -1)):
            for pair in (0, 2):
                for side, name in ((-1, "copper"), (1, "flame")):
                    gap = np.abs((ring - way * go - pair - side * swing + 2) % 4 - 2)
                    _add(rgb, c[name], (where & (gap < 0.17 + 0.05 * lift)) * (0.85 + 0.3 * lift) * alive)
        tall = np.array([0.0, 0.0, 0.0, 0.0]) + 0.9 * lift * (np.arange(4) % 2 == odd)
        _add(rgb, c["copper"], (at.post & (np.abs(y) < 0.7 * tall[at.quarter])) * 0.9)
    else:
        # The table: plates that slide one place on each beat
        place = (st["steps"] + hop) * 0.5
        slot = (ring * 2 + (-place if kind == 3 else place)) % 1.0
        plate = table & (slot < 0.42 + 0.16 * st["bass"])
        _add(rgb, c["copper"], plate * (0.95 + 0.3 * lift) * alive)
        _add(rgb, c["rose"], (plate & (st["front"] | (np.abs(y) > 0.93))) * (0.15 + 0.25 * lift) * alive)
        _add(rgb, c["rose"], (table & ~plate & (np.abs(y) > 0.93)) * 0.16)
        jump = (np.arange(4) % 2 == odd) * lift
        tall = np.minimum(1.5, 0.40 + 0.80 * jump + 0.75 * st["sing"])[at.quarter]
        ways = ((y + 0.72), (0.72 - y)) if kind == 3 else ((0.72 - y),) if hanging else ((y + 0.72),)
        for rise in ways:
            reach = tall * (0.62 if kind == 3 else 1.0)
            _add(rgb, c["copper"], (at.post & (rise > 0) & (rise < reach)) * (0.85 + 0.35 * st["sing"][at.quarter]) * alive)
            _add(rgb, c["rose"], (at.post & (rise > 0) & (rise < reach)) * 0.2 * lift * alive)
            _add(rgb, c["flame"], (at.post & (rise >= reach) & (rise < reach + 0.26)) * 1.1 * alive)
        # Between the kicks the light catches the beam across the front
        if odd and (s.drive > 0.4 or up.since < 12):
            over = st["hem"] if hanging else st["lintel"]
            _add(rgb, c["rose"], (over & (np.abs(at.x) < 0.95 * lift)) * 0.9)
    if fresh:
        blaze = (st["low"] | at.post & (y < -0.7 + 1.5 * min(1.0, up.since / 0.4)) | st["lintel"]) * fresh
        i = np.flatnonzero(blaze)  # pure copper, with a white-hot middle to each beam of the front
        rgb[i] = rgb[i] * np.float32(1 - fresh) + c["copper"] * blaze[i, None].astype(np.float32) * np.float32(1.1)
        _add(rgb, c["flame"], (st["front"] & (at.arm > 0.78)) * 0.8 * fresh)


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, up = s.ear, f.dt / s.span, st["weight"].follow(f, s)
    if f.discontinuity:
        st["born"][:] = -1.0
        st.update(count=0, room=False, sweep=9.0, lid=0.0, turns=0)
    alive = min(1.0, 3 * f.energy)
    st["sweep"] += beats
    st["step"] += beats
    if ear.beat:
        st["steps"] += 1
        st["step"] = 0.0
    hop = 1 - np.exp(-st["step"] / 0.12) - 1  # -1 as the beat lands, soon 0
    if up.hit:
        st.update(room=True, sweep=0.0, turns=0, lid=0.0)
    elif st["room"] and up.since > 12 and (up.gone > 0.7 or s.calm > 5):
        st.update(room=False, sweep=0.0, lid=0.0)  # the night closes over it
        st["born"][:] = -1.0
        _stick(st, 12)
    elif st["room"] and ear.beat and up.since > 20 and st["sweep"] > 16 and int(up.since + 0.5) % 32 == 0:
        st["sweep"] = 0.0
        st["turns"] += 1
    (_room if st["room"] else _night)(f, rgb, s, up, beats, alive, hop)

    # --- the edge of the cloth, flying over: out of the way in under half a beat, back in two ---------
    lasts = 0.45 if up.since < 4 else 2.0
    if st["sweep"] < lasts:
        along = st["along"]
        head = 3.3 * st["sweep"] / lasts
        if not st["room"]:
            head = 3.3 - head
        elif up.since >= 4:
            head = 3.3 - head  # it only passes, to change the scene
        if up.since < 4:
            rgb *= (along < head + 0.6)[:, None]  # the crowd's side is open from the first frame
        elif not st["room"]:
            rgb *= (along > head)[:, None]
        _add(rgb, c["silver"], (np.abs(along - head) < 0.14) * 1.25)
        _add(rgb, c["night"], ((along > head) & (along < head + 0.55)) * 0.9)
