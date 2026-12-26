"""A gothic nave that learns to can-can. Pale stone ribs stand on the four posts, and a gold cross
holds very still: a bar across the posts and a heart in the middle of the roof edge.

Four buttresses lean from the roof edge like legs, lit only where they cut the frame, so standing
still they're four feet in a row on the floor. They can't keep still: from the first bar they tap in turn and
swap places, while the ribs behind them are laid stone by stone up the posts. For the last bar there is only the
gold cross. When the bass arrives the whole line hitches up its skirts and kicks right up both front posts in rose,
cobalt, gold and violet, over a frilled petticoat that flounces to the choir, and the cross shrugs its arms on every
clap. Then they kick one after another, slide out into the splits, and turn cartwheels round the whole front. When the
bass takes a breath they hold the splits and sway.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justice - † - 03 - D.A.N.C.E.", "artist": "", "bpm": 113, "seconds": 242}
SWATCHES = {"stone": "#b9b4e0", "rose": "#ff1f6b", "cobalt": "#1540ff", "gold": "#ffae12", "violet": "#a01cff",
            "white": "#fff2dc"}
HIPS = (-0.60, -0.20, 0.20, 0.60)


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    flat = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    outer = (np.abs(x) > 0.87) & (np.abs(z) > 0.87)
    ribs = (flat == 1) & outer
    courses = ((y + 1) * 5.0) % 1.0 > 0.16  # the joints between the stones
    hem = np.flatnonzero((flat == 0) & (y > 0) & (z > 0))
    front = np.where(z > 0, 1.0, 0.45).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(fade=False), "x": x, "y": y, "front": front, "stage": np.clip((z + 0.1) / 0.8, 0, 1),
        "ribs": (ribs * courses * (z > 0)).astype(np.float32), "post": flat == 1,
        "hem": hem, "hem_x": x[hem], "hem_y": ((y[hem] - 0.72) / 0.28).astype(np.float32),
        "heart": ((flat == 0) & (y > 0) & (np.abs(x) < 0.13)).astype(np.float32) * front,
        "caps": at.corner & (y > 0) & (z > 0),
        "film": np.zeros((cube.n, 3), np.float32), "party": 0.0, "low": 0.0, "quiet": 0.0, "began": 0,
        "phase": 9.0, "count": 0, "claps": 0, "shrug": 0.0, "flounce": 0.0, "frill": 0.0, "wheel": 0.0,
        "hitch": 0.0, "lifted": 9.0,
        "land": Landing(2.2, 0.7, 99, gap=16, floor=0.4), "intro": 0.0, "since": 999.0, "danced": False, "alone": 0.0,
        "order": [0, 1, 2, 3], "swaps": 0, "spot": np.array(HIPS), "march": 0.0,
        "stone": (np.floor((y + 1) * 5) * 2 + (x > 0)) / 20, "fronts": (flat == 1) & (z > 0),
        "sill": (flat == 0) & (y < 0) & (z > 0), "ring": (flat != 2) & (z > 0), "round": np.arctan2(y, x) / (np.pi / 2),
    }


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


def bottom_share(audio, was):
    """How much of the sound is bass, whatever the volume: about 0.3 with only the choir, 0.8 dancing."""
    wave = audio.wave
    if wave is None or len(wave) < 64:
        return was
    mono = np.asarray(wave).mean(axis=1)
    power = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)))))
    if power.sum() < 1e-6:
        return 0.0
    cut = max(2, int(round(300 / 4410 * len(mono))))
    return float(np.sqrt(power[:cut].sum() / power.sum()))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, front = s.ear, st["x"], st["y"], st["front"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["film"][:] = 0
        st["quiet"], st["phase"] = 0.0, 9.0
        st.update(intro=0.0, since=999.0, danced=False, alone=0.0)
    alive = min(1.0, 4 * f.energy)

    # --- is it a dance yet?
    st["low"] += (bottom_share(f.audio, st["low"]) - st["low"]) * (1 - np.exp(-beats / 0.8))
    goal = float(np.clip((st["low"] - 0.52) / 0.16, 0, 1)) * alive
    was = st["party"]
    st["party"] += (goal - was) * (1 - np.exp(-beats / (0.35 if goal > was else 3.0)))
    party = st["party"]
    st["since"] = min(999.0, st["since"] + beats)
    landed = st["land"].hear(f, beats).hit
    if st["quiet"] > 8 and (landed or was < 0.6 <= party):  # hitch up those skirts
        st["party"] = party = 1.0
        st["since"], st["began"], st["quiet"], st["danced"] = 0.0, ear.beats, 0.0, True
    st["intro"] += beats
    st["danced"] = st["danced"] or party > 0.9
    last = not st["danced"] and 59.5 < st["intro"] < 70  # one bar with nothing but the cross
    st["alone"] += (float(last and party < 0.5) - st["alone"]) * (1 - np.exp(-beats / (0.3 if last else 0.05)))
    others = 1 - st["alone"]
    st["quiet"] = st["quiet"] + beats if party < 0.5 else 0.0
    st["hitch"] = float(np.clip((40 - st["since"]) / 8, 0, 1))
    scene = (ear.beats - st["began"]) // 32 % 4 if party > 0.5 else 0

    # --- what's heard
    st["phase"] += beats
    if ear.beat:
        st["phase"], st["count"] = 0.0, st["count"] + 1
    if ear.snap:
        st["claps"] += 1
        st["shrug"] = 1.0
        if party < 0.5 and st["lifted"] > 1.5:
            st["lifted"] = 0.0
    if h.note:
        st["flounce"] = 1.0
    st["shrug"] *= np.exp(-beats / 0.35)
    st["flounce"] *= np.exp(-beats / 0.6)
    st["lifted"] += beats
    st["frill"] += beats * (0.15 + 0.5 * party)
    st["wheel"] += beats * np.pi / 4 * (party > 0.5)

    # --- the stones, and the cross that tries to keep a straight face
    laid = np.clip((st["intro"] / 56 - st["stone"]) * 20, 0, 1) if not st["danced"] else 1.0
    rgb += c["stone"] * (st["ribs"] * laid * (0.55 if not st["danced"] else 0.10 + 0.12 * ear.thump * party) * alive * others)[:, None]
    arms = 0.28 + 0.24 * st["shrug"] * (0.35 + 0.65 * party)
    cross = st["post"] * front * np.clip(1.5 - np.abs(y - arms) / 0.075, 0, 1)
    rgb += c["gold"] * ((cross + st["heart"]) * (0.65 + 0.35 * max(st["shrug"], h.level)) * alive)[:, None]

    # --- the petticoat: scallops along the roof edge, blown about by the choir
    hx, hy = st["hem_x"], st["hem_y"]
    fold = np.abs(np.sin(hx * 7.0 + 2.2 * np.sin(st["frill"] * 1.6)))
    drop = 0.25 + 0.55 * max(st["flounce"], st["shrug"] * party) * (0.4 + 0.6 * party)
    cloth = np.clip((hy - (1 - drop) + 0.45 * fold - 0.1) * 6, 0, 1) * (np.abs(hx) > 0.17)
    edge = np.clip(1.5 - np.abs(hy - (1 - drop) + 0.45 * fold - 0.1) * 5, 0, 1) * (np.abs(hx) > 0.17)
    amount = others * alive * (0.06 + 0.5 * h.level * (0.4 + 0.6 * party) + 0.16 * party)
    rgb[st["hem"]] += c["rose"] * (cloth * amount)[:, None] + c["white"] * (edge * amount * 0.6)[:, None]
    rgb[st["caps"]] += c["gold"] * (0.7 * st["shrug"] * party * alive)

    # --- the legs
    film = st["film"]
    film *= np.exp(-beats / (0.20 + 0.06 * party))
    glass = (c["rose"], c["cobalt"], c["gold"], c["violet"])
    way = -1.0 if st["count"] % 2 else 1.0
    if party < 0.5 and st["count"] // 4 != st["swaps"]:  # change places, a different pair each bar
        st["swaps"] = st["count"] // 4
        i, j = ((0, 1), (2, 3), (1, 2), (0, 3))[st["swaps"] % 4]
        st["order"][i], st["order"][j] = st["order"][j], st["order"][i]
    home = np.array(HIPS) if party > 0.5 else np.array(HIPS)[st["order"]]
    st["spot"] += (home - st["spot"]) * (1 - np.exp(-beats / 0.35))
    for i, hip in enumerate(st["spot"]):
        if party > 0.5:
            late, side, most = 0.0, way, 1.42
            if scene == 1:
                late = 0.14 * (i if way > 0 else 3 - i)
            elif scene == 2:
                side = -1.0 if hip < 0 else 1.0
                most = 1.42 if (st["count"] + i) % 2 else 0.75
            t = float(np.clip((st["phase"] - late) / 0.85, 0, 1))
            angle = side * most * np.sin(np.pi * t) ** 0.8 * (0.75 + 0.25 * party)
            if scene == 3:
                angle = st["wheel"] + i * np.pi / 2
            stone, bright = 0.0, 1.0
        else:
            t = float(np.clip(st["phase"] / 0.85, 0, 1))
            if st["danced"]:  # holding the splits, swaying
                angle = (-1.0 if hip < 0 else 1.0) * (0.95 + 0.25 * np.sin(st["frill"] * 3 + i))
                stone, bright = 0.0, 0.8
            else:  # each one taps in turn, and its neighbour answers a little
                tap = 1.0 if st["count"] % 4 == i else 0.3 if (st["count"] + 2) % 4 == i else 0.0
                angle = 0.95 * tap * np.sin(np.pi * t) * (-1 if hip < 0 else 1)
                stone, bright = 0.35 * (tap < 1), (0.55 + 0.45 * tap) * others
        if scene == 3 and party > 0.5:  # cartwheels turn about the middle, not the roof
            vx, vy = x, y
        else:
            vx, vy = x - hip, y - 0.96
        sx, sy = np.sin(angle), -np.cos(angle)
        off = np.abs(vx * sy - vy * sx)
        leg = np.clip((0.10 - off) / 0.03, 0, 1) * (vx * sx + vy * sy > 0.35) * st["stage"] * bright * alive
        tint = glass[i] + (c["stone"] - glass[i]) * stone
        np.maximum(film, tint * leg[:, None], out=film)
    # --- and all the way up the front: the same four stockings, as big as the cube
    st["march"] += beats * (1.0 + st["hitch"])
    if party > 0.5:
        paint, big = np.array(glass), st["hitch"]
        t = float(np.clip(st["phase"] / 0.95, 0, 1))
        swing = np.sin(np.pi * t) ** 0.7
        if scene == 3 and big < 0.5:  # cartwheels: four legs turning round the whole front
            turn = (st["round"] - st["wheel"] / (np.pi / 2)) % 4
            cover, which = st["ring"] * (turn % 1 < 0.55), turn.astype(int) % 4
        elif scene == 2 and big < 0.5:  # the splits: down the middle, out along the floor and up both posts
            slide = 2.6 * np.sin(np.pi * np.clip((st["count"] % 4 + min(st["phase"], 1.0)) / 4, 0, 1)) ** 0.6
            cover = st["sill"] * (np.abs(x) < slide) + st["fronts"] * (y + 1 < slide - 0.9)
            which = (np.abs(x) * 2 + st["sill"] * 0 + (y + 1) * 2 * st["fronts"]).astype(int) % 4
        else:
            kick = x * way > 0
            late = np.clip(swing * 2.2 - 0.25 * (y + 1) * (scene == 1), 0, 2.2)
            cover = st["fronts"] * (y + 1 < np.maximum(np.where(kick, late, 0.35), 2.2 * big))
            cover = cover + st["sill"] * np.clip(big + 0.6 * (np.abs(x * way - 0.5) < 0.3), 0, 1)
            which = np.floor((y + 1) * 2 - st["march"] + 2 * (x > 0) + x * st["sill"] * 2).astype(int) % 4
        glow = (0.62 + 0.38 * max(swing, big)) * (0.75 + 0.25 * big) * alive
        np.maximum(film, paint[which] * (np.clip(cover, 0, 1) * glow)[:, None], out=film)
    rgb *= 1 - 0.7 * film.max(axis=1, keepdims=True)
    rgb += film
    np.minimum(rgb, 1.0, out=rgb)
