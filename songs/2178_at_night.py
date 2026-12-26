"""Night is a black cloth shaken from a balcony. Two top corners grip it, a silver fold runs down the
front and cracks at the hem, and the crumbs that fly off stick to the dark as stars, more with every
phrase. The drop flicks the cloth right over the roof, and the room underneath is disco copper: a table
laid along the floor whose plates change places on the beat, and four candles that take turns to sing. Later
come couples waltzing round the roof and a chandelier hanging upside down. The cloth sweeps over
every eight bars to change the scene, and falls back over everything in a breakdown.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "At Night (Kid Creme Funksta Remix) - Shakedown", "artist": "", "bpm": 125, "seconds": 487}
SWATCHES = {"silver": "#dfe9ff", "night": "#1a1f7a", "copper": "#ff6f24", "rose": "#ff9a62", "flame": "#fff1d2"}

STARS = 54


class Surge:
    """The weight coming in, even after an intro with a beat. There may be no deck to say so."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.slow = self.heard = self.due = 0.0
        self.since, self.count, self.hit = 999.0, 0, False

    def follow(self, f, s):
        dt, wave, loud = f.dt, f.audio.wave, 0.3 * f.audio.bass
        if f.discontinuity:
            self.clear()
        if wave is not None and len(wave) >= 32:
            run = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
            n = len(run) // 16
            loud = float(np.sqrt(np.mean(np.square((run[n:] - run[:-n]) / n))))
        beats = dt / s.span
        self.heard += dt if f.energy > 0.05 else 0.0
        self.since = min(999.0, self.since + beats)
        self.fast += (loud - self.fast) * (1 - np.exp(-dt / 0.2))
        self.slow += (loud - self.slow) * (1 - np.exp(-dt / min(8.0, 0.5 + self.heard)))
        self.due = max(0.0, self.due - beats)
        if self.heard > 8 and self.fast > 1.4 * self.slow > 0.004:
            self.due = 1.2
        self.hit = bool(self.since > 28 and (s.drop or self.due and (s.ear.beat or s.ear.kick)))
        if self.hit:
            self.since, self.due = 0.0, 0.0
            self.count += 1
        return self


def setup(cube):
    at, rng = Place(cube), cube.rng
    x, y, z = at.x, at.y, at.z
    front, back, roof = z > 0.70, z < -0.70, y > 0.70
    # Along the cloth: 0 at the hem in front, 1 at the grip, 2 across the roof, 3 at the floor behind
    along = np.where(roof, 1.5 - z / 2, np.where(front, (y + 1) / 2, np.where(back, 2.5 - y / 2, 1.5 - z / 2)))
    along = np.where(~roof & ~front & ~back, 9.0, along)
    ring = np.zeros(cube.n)  # round the square, 0 to 4, seen from above
    ring = np.where(front, (x + 1) / 2, np.where(x > 0.70, 1 + (1 - z) / 2, np.where(back, 2 + (1 - x) / 2, 3 + (z + 1) / 2)))
    star = np.full(cube.n, -1)
    sky = np.flatnonzero((~front | (y > 0.70)) & (y > -0.6) & ~at.corner)
    for k, i in enumerate(rng.choice(sky, STARS, replace=False)):
        near = np.arange(max(0, i - 3), min(cube.n, i + 4))
        near = near[(at.run[near] == at.run[i])]
        star[near] = k
    outer = np.maximum(np.abs(x), np.abs(z)) > 0.93
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "surge": Surge(), "at": at,
            "along": along.astype(np.float32), "ring": ring.astype(np.float32), "star": star,
            "face": front & ~(y > 0.70) & ~(y < -0.70), "hem": front & (y < -0.70), "grip": front & roof,
            "low": (y < -0.70), "rim": (y < -0.93) & outer, "top": roof & (y > 0.93) & outer, "roof": roof,
            "born": np.full(STARS + 1, -1.0), "count": 0, "folds": [], "snap": 9.0, "shakes": 0, "clock": 0.0,
            "room": False, "sweep": 9.0, "scene": 0, "singer": 0, "sing": np.zeros(4), "step": 0.0, "steps": 0}


def _stick(st, many):
    """Crumbs land and stay. When the sky is full the oldest are shaken off."""
    for _ in range(many):
        st["born"][st["count"] % STARS] = 0.0
        st["count"] += 1


def render(f, rgb):
    st, c, dt, at = f.state, f.colour, f.dt, f.state["at"]
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats, up = s.ear, dt / s.span, st["surge"].follow(f, s)
    if f.discontinuity:
        st["folds"].clear()
        st["born"][:] = -1.0
        st.update(count=0, snap=9.0, room=False, sweep=9.0, shakes=0)
    alive = min(1.0, 3 * f.energy)
    y, along, ring = at.y, st["along"], st["ring"]
    st["sweep"] += beats
    if up.hit:
        st["room"], st["sweep"], st["scene"] = True, 0.0, (up.count - 1) % 2 * 2
        st["folds"].clear()
    elif st["room"] and up.since > 20 and s.calm > 5:
        st["room"], st["sweep"] = False, 0.0  # the cloth falls back
        st["born"][:] = -1.0
        st["count"] = 0
        _stick(st, 6)
    elif st["room"] and ear.beat and int(up.since + 0.5) % 32 == 0 and up.since > 20 and st["sweep"] > 16:
        st["sweep"] = 0.0
        st["scene"] += 1
    head = 3.3 * min(1.0, st["sweep"] / 2.2) ** 0.8  # how far the edge of the cloth has got
    if not st["room"]:
        head = 3.3 - head
    crossing = st["sweep"] < 2.2
    if ear.beat:
        st["steps"] += 1
        st["step"] = 0.0
    st["step"] += beats

    # ===== the room =====
    if st["room"]:
        shown = (along < head) | (along > 8) & ((at.z > 1 - 0.67 * head))
        scene = st["scene"] % 4
        hop = 1 - np.exp(-st["step"] / 0.12)
        # The table: plates that slide one place on each beat, neighbours in turn
        place = (st["steps"] + hop) * 0.5
        slot = (ring * 3 + (place if scene != 2 else -place)) % 1.0
        plate = slot < 0.46
        lift = np.exp(-st["step"] / 0.35)
        rgb += c["copper"] * (st["rim"] * (0.25 + 0.95 * plate))[:, None]
        rgb += c["rose"] * ((st["low"] & ~st["rim"] & ~at.corner & plate) * 0.75 * lift)[:, None]
        if scene in (1, 3):  # couples waltzing round the roof, turning about each other
            go = (st["steps"] + hop) * 0.25
            swing = 0.17 + 0.12 * np.cos((st["steps"] + hop) * np.pi / 2)
            for pair in range(2):
                for side, name in ((-1, "copper"), (1, "flame")):
                    gap = np.abs((ring - go - 2 * pair - side * swing + 2) % 4 - 2)
                    rgb += c[name] * (((gap < 0.10) & st["roof"]) * (0.8 + 0.3 * lift))[:, None]
        # The voice: candles that take turns, or a chandelier's, hanging from above
        if hero.note:
            st["singer"] = (st["singer"] + (1 if scene < 2 else 3)) % 4
            st["sing"][st["singer"]] = 1.0
        keep = hero.level if hero.on else 0.0
        st["sing"] *= np.exp(-beats / 0.6)
        st["sing"][st["singer"]] = max(st["sing"][st["singer"]], keep)
        tall = 0.35 + 1.15 * st["sing"][at.quarter]
        rise = (y + 0.70) if scene < 2 else (0.70 - y)
        candle = at.post & (rise > 0) & (rise < tall)
        wick = at.post & (np.abs(rise - tall - 0.10) < 0.10)
        dim = (0.16 + 0.75 * st["sing"][at.quarter]) * (0.4 + 0.6 * alive)
        rgb += c["copper"] * (candle * dim)[:, None]
        rgb += c["flame"] * (wick * (0.45 + 0.85 * st["sing"][at.quarter]))[:, None]
        if crossing:
            rgb *= shown[:, None]
    else:
        # ===== the night =====
        st["clock"] += beats
        cloth = st["face"] | st["grip"]
        weave = (at.lane * 7 + y * 2.2 + 0.25 * np.sin(st["clock"] * 0.4 + 2 * at.x)) % 1.0 < 0.45
        rgb += c["night"] * (cloth * weave * 0.45 * alive)[:, None]
        # The hands: silver at both grips, reaching for each other as the voice comes in
        hands = 1.02 - 0.10 - 0.80 * hero.level
        rgb += c["silver"] * ((st["grip"] & (y > 0.93) & (np.abs(at.x) > hands)) * (0.45 + 0.6 * hero.level))[:, None]
        # A shake: more of them each phrase
        every = (8, 4, 4, 2)[min(3, s.opened // 32)] if s.drive > 0.4 else 8
        due = ear.beat and st["steps"] % every == 0 or not st["folds"] and st["clock"] > 8.5
        if due and alive > 0.3:
            st["folds"] = st["folds"][-2:] + [0.0]
            st["clock"] = 0.0
            st["shakes"] += 1
        for i, age in enumerate(st["folds"]):
            fall = 1.05 - 1.05 * (age / 1.6) ** 1.6
            crest = fall + 0.06 * np.sin(4 * at.x + 1.3 * st["shakes"])
            rgb += c["silver"] * (cloth * (np.abs(along - crest) < 0.045))[:, None] * 1.1
            rgb += c["night"] * (st["face"] * (along > crest) * (along < crest + 0.30) * 0.9)[:, None]
            st["folds"][i] = age + beats
            if st["folds"][i] >= 1.6:
                st["snap"] = 0.0
                _stick(st, 2 + min(3, s.opened // 32))
        st["folds"] = [a for a in st["folds"] if a < 1.6]
        # The hem cracks from the middle outwards
        st["snap"] += beats
        if st["snap"] < 2:
            crack = 1.1 * (1 - np.exp(-st["snap"] / 0.14))
            line = st["hem"] & (np.abs(at.x) < crack) & (np.abs(at.x) > 1.3 * (st["snap"] - 0.25))
            rgb += c["silver"] * (line * 1.2 * np.exp(-st["snap"] / 0.6))[:, None]
        # The stars
        born = st["born"]
        born[:STARS] = np.where(born[:STARS] >= 0, born[:STARS] + beats, -1.0)
        shine = np.where(born >= 0, 0.42 + 0.75 * np.exp(-born / 0.8) + 0.35 * hero.level, 0.0)
        shine[-1] = 0.0
        rgb += c["silver"] * shine[st["star"]][:, None] * (0.4 + 0.6 * alive)
        if crossing:
            rgb *= ((along > head) | (along > 8))[:, None]

    # ===== the edge of the cloth, flying over =====
    if crossing:
        edge = np.abs(along - head) < 0.11
        fringe = (along > head) & (along < head + 0.45) & (at.lane < 0.5)
        rgb += c["silver"] * (edge * 1.25)[:, None]
        rgb += c["night"] * (fringe * 0.8)[:, None]
