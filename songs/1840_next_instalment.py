"""Scheherazade and the next instalment. By night a curved steel blade hangs from the roof on one thread and
sinks a notch a bar, over a little rosewater lamp on the floor that is still talking: every word runs out from
the lamp along the floor and up the posts, and stops where it meets the steel. Before it lands an apricot line is
drawn round the floor, and up it goes for another night. When everything has gone silent the blade comes back as a
bare edge, and three bars later a false dawn breaks: a sun on the floor turns its apricot rays up the front. When the long tense
stretch comes, the blade goes right down to the floor, the steel goes out and only the lamp is left. Then the song
lands: morning. No steel and no words, only huge apricot and rose petals bursting over the whole frame. The tales
she tells by day are a golden scimitar turning on the snares, and petals blown round the cube in two wide ribbons.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "N.E.X.T E.P.I.S.O.D.E", "artist": "Phibes", "bpm": 174, "seconds": 274}
SWATCHES = {"steel": "#5f86b8", "edge": "#e6f3ff", "rose": "#ff2468", "apricot": "#ff8a2a", "gold": "#ffd890"}
R2 = np.float32(np.sqrt(0.5))
PETALS = 9
NIGHT = 64  # beats from one dusk to the next
ALONG = np.array([-0.85, 0.05, 0.9, -0.4, 0.55, 0.3, -0.7, 0.8, -0.2], np.float32)  # along its face
FACE = np.array([0, 0, 0, 0, 0, 1, 1, 2, 3])  # front, right, left, back
HIGH = np.array([0.75, 1.1, 0.35, -0.95, -1.0, 0.9, -0.6, 0.2, 0.6], np.float32)


class Dawn:
    """Hears the one landing that counts: the weight coming back after a long tense stretch with no low end."""

    def __init__(self):
        self.usual = self.loud = 1e-3
        self.clear()

    def clear(self):
        self.low = self.lows = self.mids = self.tense = self.heard = 0.0
        self.recent = []
        self.near = self.norm = self.hush = 0.0
        self.back = 99.0  # beats since the sound came back from a silence

    def hear(self, wave, dt, beats):
        if wave is None or len(wave) < 64 or dt <= 0:
            return False
        mono = np.asarray(wave).mean(axis=1)
        spec = np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) / len(mono))
        low, mid = float(np.sqrt(spec[1:6].sum())), float(np.sqrt(spec[7:80].sum()))
        self.heard += dt
        loud = float(np.sqrt(np.square(mono).mean()))
        self.near += (loud - self.near) * (1 - np.exp(-dt / 0.15))
        self.back = min(99.0, self.back + beats)
        if self.heard > 4 and self.near < 0.42 * self.norm:
            self.hush += beats
        else:
            self.norm += (loud - self.norm) * (1 - np.exp(-dt / (6 if self.heard > 4 else 1)))
            if self.near > 0.60 * self.norm:
                if self.hush > 1.5:
                    self.back = 0.0
                self.hush = 0.0
        self.low += (low - self.low) * (1 - np.exp(-dt / 0.12))
        self.lows += (low - self.lows) * (1 - np.exp(-dt / 1.2))
        self.mids += (mid - self.mids) * (1 - np.exp(-dt / 1.2))
        self.usual += (mid - self.usual) * (1 - np.exp(-dt / (25 if self.heard > 10 else 3)))
        self.loud = max(self.loud * np.exp(-dt / 300), self.lows)
        thin = self.lows < 0.72 * self.loud and self.mids > 0.6 * self.usual and self.lows < 0.45 * (self.lows + self.mids)
        self.tense = min(60.0, self.tense + beats) if thin else max(0.0, self.tense - 3 * beats)
        self.recent.append((self.heard, self.low))
        while self.recent[0][0] < self.heard - 2:
            self.recent.pop(0)
        before = max((v for at, v in self.recent if at < self.heard - 0.2), default=9.0)
        yes = self.tense > 14 and self.low > 1.2 * before and self.low > 0.6 * self.loud
        if yes:
            self.tense = 0.0
        return yes


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    floor = y < -0.95
    # How far a word has walked from the lamp: along two floor edges, then up the posts at their ends
    walk = np.full(cube.n, -9.0, np.float32)
    a = floor & (z > 0.95)
    b = floor & (x > 0.95) & (z <= 0.95)
    walk[a], walk[b] = 1.3 - x[a], 1.3 - z[b]
    for side in ((x < -0.95) & (z > 0.95), (x > 0.95) & (z < -0.95)):
        up = side & (y > -0.95)
        walk[up] = 2.6 + y[up] + 1.3
    talk = np.flatnonzero(walk > -1)
    lamp = np.sqrt((x - 1.15) ** 2 + (y + 1.15) ** 2 + (z - 1.15) ** 2)
    near = np.flatnonzero((x > 0.95) & (z > 0.95) & (y < 0.2))
    line = np.flatnonzero(y < -1.2)
    # For each face, where the lights are: along it, and how far behind it
    faces = [(np.flatnonzero(d > 0.55), a, (d - 1.15) / 0.62) for a, d in ((x, z), (z, x), (z, -x), (x, -z))]
    faces = [(i, a[i], y[i], np.square(d[i])) for i, a, d in faces]
    return {
        "voice": Hero("voice", 300, 1500), "score": Score(fade=False), "dawn": Dawn(), "x": x, "y": y, "z": z,
        "u": (x - z) * R2, "talk": talk, "walk": walk[talk], "near": near, "lamp": lamp[near], "line": line, "false": 99.0, "slim": 1.0,
        "front": np.flatnonzero(z > 0.60), "ray": np.arctan2(x, y + 1.35)[z > 0.60] * 7 / np.pi,
        "climb": np.hypot(x, y + 1.35)[z > 0.60],
        "far": ((2.6 - x - z) / 5.2)[line], "thread": (x > 1.3) & (z > 1.2) & (np.abs(y) < 0.94), "faces": faces,
        "helix": (at.around + 0.42 * at.up).astype(np.float32), "deep": (1.3 - z) * 0.35,
        "high": HIGH.copy(), "spin": cube.rng.random(PETALS) * 6.28, "pace": 0.75 + 0.5 * cube.rng.random(PETALS),
        "words": [], "night": 0.0, "beats": 0.0, "blade": 0.75, "aim": 0.0, "sweep": 0.0, "glint": 9.0,
        "day": 999.0, "mornings": 0, "flinch": 0.0, "blown": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["dawn"].clear()
        st["words"].clear()
        st.update(night=0.0, beats=0.0, blade=0.75, day=999.0, flinch=0.0, slim=1.0)
        st["false"] = 99.0
    step = 0.0 if f.freeze else min(f.dt / s.span, 0.5)
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    ease = lambda beats: 1 - np.exp(-step / beats)
    st["beats"] += step

    landed = st["dawn"].hear(f.audio.wave, f.dt, f.dt / s.span)
    if not landed and not st["mornings"] and s.opened > 260:
        landed = True  # joined halfway, and it has been going long enough
    if landed:
        st["mornings"] += 1
        st["day"], st["high"][:] = 0.0, HIGH
        st["words"].clear()
    elif st["day"] < 900:
        st["day"] += step
        if st["day"] > 48 and s.calm > 6:  # it all goes quiet: dusk
            st.update(day=999.0, night=0.0, blade=1.2)
    if st["day"] < 900:
        morning(f, rgb, st, s, step * way, alive, ease)
    else:
        night(f, rgb, st, s, h, step, alive, ease)
    np.clip(rgb, 0, 1, out=rgb)


def night(f, rgb, st, s, h, step, alive, ease):
    c, ear, y, u, tense = f.colour, s.ear, st["y"], st["u"], st["dawn"].tense
    alone = tense > 22  # only the lamp, still talking
    hear = st["dawn"]
    st["false"] += step
    if 10.5 < hear.back < 14 and ear.beat and st["false"] > 16:
        st["false"], st["flinch"] = 0.0, 0.45
    held = hear.hush > 1 or hear.back < 14 and st["false"] > 12  # after a silence the blade is only a bare edge
    st["slim"] += ((0.18 if held else 1.0) - st["slim"]) * ease(0.25)
    sun = st["false"]
    if sun < 12:
        reach = 3.1 * min(1.0, sun / 1.2) * float(np.clip((12 - sun) / 3, 0, 1))
        width = 0.62 + 0.14 * ear.thump
        rays = np.clip((width - (st["ray"] + 0.25 * sun) % 1.0) * 12, 0, 1) * np.clip((reach - st["climb"]) * 12, 0, 1)
        tone = np.where((st["climb"] < 0.75)[:, None], c["gold"], c["apricot"])
        rgb[st["front"]] += tone * (rays * (0.80 + 0.20 * ear.thump) * alive)[:, None]
    if s.drop:
        st["flinch"] = 0.3
    st["flinch"] *= np.exp(-step / 3)
    if tense > 3:
        goal, st["night"] = 0.6 - 1.75 * min(1.0, (tense - 3) / 16), 0.0
    else:
        st["night"] = (st["night"] + step) % NIGHT
        bar = np.floor(st["night"] / 4)
        goal = 0.78 - 1.5 * bar / 13 if bar < 14 else 0.78
    st["blade"] += (goal - st["blade"]) * ease(0.35)
    swing = 0.13 * np.sin(st["beats"] * np.pi / 8) * (tense < 3)
    height = st["blade"] + st["flinch"] + 0.012 * ear.thump * np.sin(40 * f.t) + 0.17 * u * u + swing * u
    d = y - height
    if not alone:
        thick = 0.78 * st["slim"] * (1 - np.square(u / 2.15))
        if ear.snap:
            st["glint"] = -2.0
        st["glint"] += 4.5 * step
        i = np.flatnonzero((d > -0.05) & (d < thick))
        e = d[i]
        keen = np.clip(1.5 - np.abs(e - 0.07) / 0.07, 0, 1)
        shine = np.clip(1.6 - np.abs(u[i] + 0.5 * e - st["glint"]) / 0.16, 0, 1)
        rgb[i] += c["steel"] * ((e > 0) * (0.24 + 0.34 * ear.thump) * alive)[:, None]
        rgb[i] += c["edge"] * ((keen * (0.85 + 0.15 * ear.thump) + 0.6 * shine + 0.5 * ear.crack * (e > 0)) * alive)[:, None]
        i = np.flatnonzero(st["thread"] & (d > thick))
        rgb[i] += c["steel"] * (0.45 * alive)
    # The thin line of dawn, drawn round the floor from the lamp, which sends the blade back up
    dawn = np.clip((st["night"] - 50) / 6, 0, 1)
    if dawn > 0 and not alone:
        i = st["line"][st["far"] < dawn * 1.05]
        rgb[i] += c["apricot"] * float(alive * np.clip((NIGHT - st["night"]) / 2, 0, 1))
    # The lamp and what it says
    if (h.note or ear.kick) and not alone:
        st["words"] = st["words"][-9:] + [[0.0, (0.12 + 0.18 * h.pitch) * (0.5 + 0.5 * st["slim"])]]
    for w in st["words"]:
        w[0] += step * 0.95
    st["words"] = [w for w in st["words"] if w[0] < 5.4]
    if st["words"] and not alone:
        walk, said = st["walk"], np.zeros(len(st["walk"]), np.float32)
        for at, long in st["words"]:
            a = np.abs(walk - at) < long
            said[a] = np.maximum(said[a], 1 - 0.11 * at)
        said *= d[st["talk"]] < 0  # the steel cuts a sentence short
        rgb[st["talk"]] += c["rose"] * (said * (0.75 * alive))[:, None]
    i, talk = st["near"], max(h.level, 0.35)
    flicker = 0.85 + 0.15 * np.sin(23 * f.t)
    bulb = np.clip(((0.45 if alone else 0.26) + 0.16 * talk * flicker - st["lamp"]) * 14, 0, 1)
    rgb[i] = rgb[i] * (1 - bulb)[:, None] + c["rose"] * (bulb * (0.5 + 0.5 * talk) * alive)[:, None]
    rgb[i] += c["edge"] * (bulb * h.level * 0.35 * alive)[:, None]


def morning(f, rgb, st, s, step, alive, ease):
    c, ear, y, day = f.colour, s.ear, st["y"], st["day"]
    order = (0, 1, 2, 0) if st["mornings"] % 2 else (2, 0, 1, 2)
    tale = order[int(day // 32) % 4]
    glow = (0.85 + 0.15 * ear.thump) * alive
    if tale == 0:  # great petals, thrown up out of the broken blade, then falling slowly
        burst = float(np.exp(-day / 2.5))
        open_ = 1 - float(np.exp(-day / 0.35))
        st["high"] -= (0.05 + 0.10 * ear.thump) * step * st["pace"]
        low = st["high"] < -1.9
        st["high"][low] += 3.8
        st["spin"] += step * (0.16 + 0.9 * ear.crack) * st["pace"]  # a snare is a gust
        best = np.zeros(len(y), np.float32)
        for k in range(PETALS):
            i, a, up, deep = st["faces"][FACE[k]]
            turn = 0.9 * np.sin(st["spin"][k])
            co, si = np.float32(np.cos(turn)), np.float32(np.sin(turn))
            da = a - np.float32(ALONG[k] * open_ + 0.12 * np.sin(st["spin"][k] * 1.7))
            dy = up - np.float32(-1.1 + (st["high"][k] + 1.1) * open_)
            grow = (0.35 + 0.65 * open_) * (1 + 0.45 * burst + 0.16 * ear.thump)
            p, q = da * co + dy * si, dy * co - da * si
            size = np.square(p / (0.68 * grow)) + np.square(q / (0.36 * grow * (1 + 0.25 * p))) + deep
            inside = np.clip((1.1 - size) * 6, 0, 1)
            j = np.flatnonzero(inside > best[i])
            best[i[j]] = inside[j]
            tone = c["apricot"] if k % 2 else c["rose"]
            vein = 1 - 0.65 * (np.abs(q[j]) < 0.035)
            rgb[i[j]] = tone * (inside[j] * vein * glow)[:, None]
    elif tale == 1:  # the scimitar in the story: one golden crescent as big as the frame, turned by the snares
        if ear.snap:
            st["aim"] += 0.7854 * (1 if step >= 0 else -1)
        st["sweep"] += (st["aim"] - st["sweep"]) * ease(0.25)
        turn = st["sweep"] + st["deep"]
        co, si = np.cos(turn), np.sin(turn)
        p, q = st["x"] * co + y * si, y * co - st["x"] * si
        hollow = np.square(p - 0.85) + q * q
        i = np.flatnonzero(hollow > 3.3)
        keen = hollow[i] < 3.75
        rgb[i] = np.where(keen[:, None], c["gold"], c["apricot"] * 0.85) * glow
    else:  # petals blown round the cube: two wide ribbons, and gaps of night between them
        st["blown"] += step * (0.045 + 0.05 * ear.thump)
        q = (2 * (st["helix"] - st["blown"])) % 1.0
        many = 0.60 + 0.12 * ear.rumble
        torn = q < many * (0.86 + 0.14 * np.sin(9 * y + 3 * st["blown"]))
        i = np.flatnonzero(torn)
        rgb[i] = np.where((q[i] < 0.34)[:, None], c["rose"], c["apricot"]) * glow
        i = np.flatnonzero(np.abs(q - 0.34) < 0.03)
        rgb[i] = 0
