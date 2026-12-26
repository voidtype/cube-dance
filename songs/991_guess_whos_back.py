"""A chalk outline gets up. It lies along the floor under the tape, one arm twitching on the snare, until the bass
comes in. Then it stands on one front post: shoe, leg, chest and a talking head, with gaps between them. It stamps there for
a bar and walks to the other post in the next, its footprints crossing the floor while its head goes over the roof.
Every eight bars someone else owns the front: the strut under the photographer's flash, yellow tape winding round
everything but the figure, a red one and a blue one shoving each other along the bars, and the police beacon sweeping.
Each time the hook comes round all goes dark but the head, then the figure bursts its tape: yellow and black strips
tear out from the middle of the front, round the sides and off the back, again and again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Guess Whos Back", "artist": "Eminem", "bpm": 112.23, "seconds": 293}
SWATCHES = {"chalk": "#fff8ea", "tape": "#ffc400", "red": "#ff1020", "blue": "#1030ff", "flash": "#cfe4ff"}

# Seconds of warning, how sure it must be, and the sound of the run-up
MOMENTS_BPM = (112.23,)
MOMENTS = {
    "verse": (4.2, 0.72, "IDCCQNMKNIJKHMONEKLJOOLMQQMKOLLOIHNOHONOIKLODGHKGJNOGLNMHNOLYRNLVNMOTTSTTQOQWTQO"),
    "hook1": (7.0, 0.83, "LENHQIGALLCKLPLTHKQLTOMGKIMPKRSWJKDJVRKCMINOJXUVIPMRQVONOHCHKORRLMRUJFCGQMSJKJXP"),
    "hook2": (2.8, 0.79, "IDBDUMQGKIJOJQRYILMUYRLMMGPLJVVVJJQNTUPGOKJLJXMQGQMSHKJPSJOHIGOMJMMQKOCJVNRCMEGH"),
    "hook3": (4.1, 0.81, "INQNJMNKTJKGLEHFJPLOIILPXOMMMGPMIURRJJEGYUNKOLNOJYVVKIKMKNIMQGMMJNQOGPONHKNHTLEP"),
}


class Recall:
    """Knows a few moments of this song by ear. Each is the shape of the five seconds of sound before it, in four
    bands of pitch. When it hears one it counts down to the moment, and keeps the beat from there."""
    CUT = ((1, 6), (6, 18), (18, 44), (44, 97))

    def __init__(self, bpm, **moments):
        self.bpm, self.names = bpm, list(moments)
        self.lead, self.need = (np.array([m[k] for m in moments.values()], float) for k in (0, 1))
        shape = np.array([[ord(c) - 77 for c in m[2]] for m in moments.values()], float).reshape(len(moments), 20, 4)
        shape -= shape.mean(axis=1, keepdims=True)
        self.shape = shape / np.sqrt(np.square(shape).sum(axis=(1, 2), keepdims=True))
        self.window = np.hanning(192)
        self.clear()

    def clear(self):
        self.now, self.power, self.pos = 0.0, np.zeros(4), 0.0
        self.when, self.what = np.linspace(-20, -10, 640), np.full((640, 4), -4.0)
        self.left, self.best = np.full(len(self.names), np.inf), np.zeros(len(self.names))
        self.beat, self.span, self.hits = False, 60 / self.bpm, ()

    def hear(self, f, hit=False):
        if f.discontinuity:
            self.clear()
        rate = getattr(f.track, "rate", 0) if f.track else 0
        if not 0.7 < (rate or 0) < 1.4:
            near = [r for r in ((f.audio.bpm or 0) * m / self.bpm for m in (1, 2, 0.5)) if 0.92 < r < 1.08]
            rate = near[0] if near and abs(near[0] - 1) > 0.02 else 1.0
        self.span = 60 / self.bpm / rate
        dt = f.dt * rate
        self.hits, self.beat = (), False
        if dt <= 0:
            return self
        self.now += dt
        before = np.floor(self.pos)
        self.pos += f.dt / self.span
        if hit:  # lean towards the hits that land near a beat
            off = self.pos - np.rint(self.pos)
            self.pos -= 0.12 * off if abs(off) < 0.22 else 0.0
        was, self.left = self.left, self.left - dt
        wave = f.audio.wave
        if wave is not None and len(wave) == 192:
            spec = np.square(np.abs(np.fft.rfft(np.asarray(wave).mean(axis=1) * self.window)))
            self.power += (np.array([spec[a:b].sum() for a, b in self.CUT]) - self.power) * (1 - np.exp(-dt / 0.12))
            if self.now - self.when[-1] > 0.012:
                self.when[:-1], self.what[:-1] = self.when[1:].copy(), self.what[1:].copy()
                self.when[-1], self.what[-1] = self.now, np.log10(self.power + 1e-4)
            at = self.now - 0.25 * np.arange(19, -1, -1)
            heard = np.stack([np.interp(at, self.when, self.what[:, b]) for b in range(4)], 1)
            heard -= heard.mean(axis=0)
            np.maximum(heard, -1.5, out=heard)
            score = (self.shape * heard).sum(axis=(1, 2)) / (np.sqrt(np.square(heard).sum()) + 0.15)
            sure = (score > self.need) & (score > self.best)
            self.best[sure], self.left[sure] = score[sure], self.lead[sure]
        self.hits = tuple(n for n, a, b in zip(self.names, was, self.left) if a > 0 >= b)
        old = self.left < -6
        self.left[old], self.best[old] = np.inf, 0.0
        if self.hits:
            self.pos = 0.0
        self.beat = bool(self.hits) or np.floor(self.pos) > before
        return self

    def togo(self, *names):
        """Beats until the nearest of these, 99 when none is coming."""
        left = [t for n, t in zip(self.names, self.left) if n in names and 0 < t < 90]
        return min(left) * self.bpm / 60 if left else 99.0


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    front = z > 0.65
    post = (np.abs(x) > 0.75) & (np.abs(z) > 0.65)
    side = ~front & (np.abs(x) > 0.75)
    # How far it is from the middle of the front, going round: 1 at the front posts, 3 at the back ones
    out = np.where(front, np.abs(x), np.where(side, 1 + (1 - z), 3 + (1 - np.abs(x)))).astype(np.float32)
    # Along the bars and slantwise up the posts, for the stripes on the tape
    run = np.where(post, y, np.where(side, z, x))
    return {
        "hero": Hero("voice", 260, 1500), "score": Score(fade=False), "mind": Recall(*MOMENTS_BPM, **MOMENTS),
        "x": x, "y": y, "z": z, "front": front, "side": side, "post": post, "out": out, "run": run.astype(np.float32),
        "low": y < -0.62, "high": y > 0.62, "around": at.around.astype(np.float32),
        "legs": [front & (x * s > 0.72) for s in (-1, 1)], "floor": front & (y < -0.62), "roof": front & (y > 0.62),
        "lens": [np.clip(1.5 - at.gaps[:, k] / 0.24, 0, 1).astype(np.float32)
                 for k in np.argsort(-np.asarray(cube.corner_xyz)[:, 2], kind="stable")[:4]],
        "spin": (np.arctan2(y, x) / (2 * np.pi) % 1.0).astype(np.float32),
        "stamp": 0.0, "shot": 0.0, "where": 0, "arm": 0.0, "mouth": 0.0, "since": 999.0, "hooks": 0, "up": 0.0,
        "shove": 0.0, "scroll": 0.0, "bright": 1.0,
    }


def block(v, middle, half, sharp=26.0):
    return np.clip((half - np.abs(v - middle)) * sharp + 0.5, 0, 1)


def standing(s, which, foot, arm, mouth, up=1.0):
    """The figure on one front post: shoe, leg, chest and head, a third of the front at most."""
    x, y, legs = s["x"], s["y"], s["legs"][which]
    sign = 1 if which else -1
    leg = block(y, -0.56 + 0.5 * foot, 0.27)
    chest = block(y, 0.13 + 0.10 * foot + 0.16 * arm, 0.25)
    head = np.clip((y - 0.62) * 26, 0, 1) * (np.abs(y - 0.82) > 0.16 * mouth - 0.02)
    body = np.maximum(np.maximum(leg, chest), head) * legs * (y < -1.05 + 2.2 * up)
    shoe = s["floor"] * block(x * sign, 0.72, 0.24) * (foot < 0.12)
    reach = s["roof"] * block(x * sign, 0.62, 0.16) * (arm > 0.3)
    return np.maximum(np.maximum(body, shoe), reach)


def render(f, rgb):
    s, c, h = f.state, f.colour, f.state["hero"]
    score = s["score"].follow(f, h)
    ear = score.ear
    mind = s["mind"].hear(f, ear.kick or ear.snap)
    beats = f.dt / mind.span
    if f.discontinuity:
        s.update(since=999.0, hooks=0, up=0.0, stamp=0.0, shot=0.0)
    x, y, z, front = s["x"], s["y"], s["z"], s["front"]
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, over):
        s[name] += (to - s[name]) * (1 - np.exp(-beats / over))

    # --- what the sounds do ---------------------------------------------------------------
    s["since"] += beats
    if "verse" in mind.hits:
        mind.pos = 8.0  # it came in two bars before this
    hook = [n for n in mind.hits if n != "verse"]
    if hook or score.drop and s["since"] > 100:
        s["since"], s["hooks"] = 0.0, s["hooks"] + 1
        mind.pos = 0.0
    s["stamp"] *= np.exp(-beats / 0.4)
    s["shot"] *= np.exp(-beats / 0.35)
    s["arm"] *= np.exp(-beats / 0.45)
    if mind.beat:
        s["stamp"] = 1.0
    if ear.snap and s["shot"] < 0.3:
        s["shot"], s["arm"], s["where"] = 1.0, 1.0, (s["where"] + 1) % 4
    if ear.kick:
        s["shove"] = 1.0
    s["shove"] *= np.exp(-beats / 0.5)
    ease("mouth", h.level if h.on else 0.0, 0.07)
    ease("up", 1.0 if s["up"] > 0.5 or ear.rumble > 0.15 and f.energy > 0.25 else 0.0, 3.0)
    s["scroll"] += beats * (0.16 + 0.25 * s["shove"])
    since, pos, mouth, arm = s["since"], mind.pos, s["mouth"], s["arm"]
    togo = mind.togo("hook1", "hook2", "hook3")
    ease("bright", 1.0 if ear.drive > 0.45 or s["since"] < 34 else 0.45, 0.3)

    bursting = since < 32
    lying = s["up"] < 0.12 and not bursting
    scene = -1 if bursting or lying else (int(pos // 32) - (s["hooks"] > 0) + s["hooks"]) % 4
    beat, part = int(pos) % 8, pos % 1.0
    lift = np.sin(np.pi * min(1.0, part * 1.3)) * (part < 0.77)
    man = np.zeros(f.cube.n, np.float32)
    flash = s["shot"] ** 1.3

    # --- the figure: a bar stamping on one post, a bar walking to the other -----------------
    if scene in (0, 1, 3):
        here = int(pos // 8) % 2
        sign = 1 if here else -1
        if beat < 4 or s["up"] < 0.9:
            foot = 0.5 * lift if beat % 2 else 0.0
            man = standing(s, here, foot, arm, mouth, min(1.0, 1.3 * s["up"]))
        else:
            step = beat - 4
            for k in range(step + 1):  # the footprints it leaves on the floor
                print_ = s["floor"] * block(x, sign * (0.72 - 0.48 * k), 0.17)
                man = np.maximum(man, print_ * (1.0 if k == step else 0.45))
            at = sign * (0.72 - 0.48 * (step + part))
            skull = s["roof"] * block(x, at, 0.23) * (np.abs(x - at) > 0.09 * mouth - 0.01)
            man = np.maximum(man, skull)
            trail = s["legs"][here if step < 2 else 1 - here] * block(y, -0.45, 0.30)  # the leg behind, then the leg in front
            man = np.maximum(man, trail * (step in (0, 3)))
    stripes = (s["run"] / 0.70 - s["scroll"]) % 1.0 < 0.62
    hot = 0.80 + 0.20 * s["shove"]

    if lying:  # flat on the floor under the tape
        flat = np.maximum(block(x, -0.72, 0.20) * (np.abs(x + 0.72) > 0.10 * mouth - 0.01), block(x, -0.18, 0.24))
        flat = np.maximum(flat, block(x, 0.52, 0.32))
        man = s["floor"] * flat
        man = np.maximum(man, s["legs"][1] * (y < -1.0 + 1.1 * arm) * 1.0)
        rgb += c["tape"] * (s["roof"] * stripes * 0.9)[:, None]
    elif scene == 0:  # the strut, with the tape strung round behind it and the photographer
        behind = ~front & ~s["post"] & (s["high"] | s["low"])
        rgb += c["tape"] * (behind * stripes * hot)[:, None]
        rgb += c["flash"] * (s["lens"][s["where"]] * flash)[:, None]
    elif scene == 1:  # tape winding round the whole frame, and a clean gap where the figure is
        turn = (0.42 * y + s["around"] * 2 - pos / 8 - 0.06 * s["shove"]) % 1.0
        wound = (turn < 0.74) & stripes
        rgb += c["tape"] * (wound * hot * np.where(front, 1.0, np.where(z > -0.5, 0.8, 0.08)))[:, None]
        rgb *= (1 - np.clip(3 * man, 0, 1))[:, None]
        man = man * (y > 0.60)  # only its head shows
    elif scene == 2:  # the quarrel: red on the left, blue on the right, and the line between them is shoved about
        turn = int(pos // 4) % 2
        push = min(1.0, 2.5 * (pos % 4) / 4)
        line = (0.62 if turn == 0 else -0.62) * (2 * push - 1) + 0.10 * s["shove"] * (1 if turn == 0 else -1)
        teeth = np.abs((s["run"] / 0.40) % 1.0 - 0.5) * 0.24
        red = x < line - 0.05 - teeth
        blue = x > line + 0.05 + teeth
        bars = front & ~s["post"]
        for k, (mine, colour) in enumerate(((red, c["red"]), (blue, c["blue"]))):
            loud = 1.0 if turn == k else 0.45
            fig = standing(s, k, 0.45 * lift if turn == k and beat % 2 else 0.0, arm if turn == k else 0.0, mouth if turn == k else 0.0)
            glow = np.maximum(bars * mine * (0.45 + 0.55 * s["shove"]) * loud, fig * (1.0 if turn == k else 0.55))
            glow = np.maximum(glow, s["side"] * ~s["post"] * s["low"] * (x * (2 * k - 1) > 0) * (z > -0.1) * loud * 0.6)
            rgb += colour * glow[:, None]
        words = s["legs"][turn] * s["high"] * mouth  # whoever is shouting goes white in the face
        rgb += c["chalk"] * (0.7 * words)[:, None]
    elif scene == 3:  # the beacon: a red and a blue beam sweep the front, and spill down the sides
        angle = (s["spin"] - pos / 8 + 0.05 * (1 - z)) % 1.0
        fade = np.where(front, 1.0, np.where(s["side"], 0.55, 0.05))
        flick = 0.75 + 0.25 * s["stamp"]
        for k, colour in enumerate((c["red"], c["blue"])):
            beam = np.clip((0.105 - np.abs((angle - 0.5 * k + 0.5) % 1.0 - 0.5)) * 40, 0, 1)
            rgb += colour * (beam * fade * flick)[:, None]
        rgb *= (1 - np.clip(3 * man, 0, 1))[:, None]
        man = man * 0.9
    elif bursting:  # tape tearing outwards from the middle of the front, a new rip every bar
        bar, into = int(since // 4), since % 4
        kind = (s["hooks"] - 1) % 3
        out = s["out"] + (0.30 * np.sign(x) * y if kind == 1 else 0.12 * y * y)
        reach = 5.4 * (1 - np.exp(-into * 0.75)) if bar % 2 == 0 or bar == 0 else 1.75 * into
        left = max(0.0, into - 2.0) * 0.75  # it clears off the front only just before the next rip
        torn = (out < reach) & (out > left)
        rag = (out - 1.1 * since * (1 if kind != 1 else 0.7) + 0.22 * np.where(y > 0, 1, -1)) / 0.62
        strip = rag % 1.0 < 0.62
        light = torn * strip * np.where(out > 2.4, 0.1, 1.0) if since > 4 else torn * strip
        other = (np.floor(rag) % 3 == 0) if kind == 2 else np.zeros(f.cube.n, bool)
        rgb += c["tape"] * (light * ~other * 1.0)[:, None]
        rgb += np.where(x < 0, 1, 0)[:, None] * c["red"] * (light * other)[:, None]
        rgb += np.where(x >= 0, 1, 0)[:, None] * c["blue"] * (light * other)[:, None]
        lip = np.clip(1.4 - np.abs(out - reach) / 0.16, 0, 1) * (into < 3)
        rgb += c["chalk"] * lip[:, None]
        # the figure stands with a foot on each side of it, stamping, and both arms go up on the snare
        wide = 1 if bar % 2 else 0
        for k in (0, 1):
            fig = standing(s, k, 0.45 * lift if beat % 2 == k and since > 1 else 0.0, arm, mouth)
            strong = 1.0 if since < 1.5 else (1.0 if k == wide else 0.0)
            man = np.maximum(man, fig * strong)
        rgb *= (1 - np.clip(3 * man, 0, 1))[:, None]
    rgb *= s["bright"]
    if togo < 1.9:  # all dark but the head, which knows what's coming
        rgb *= 0.03
        man = s["roof"] * block(x, 0.0, 0.20) * (np.abs(x) > 0.08 * mouth) * 0.55
    rgb += c["chalk"] * (man * (0.85 + 0.15 * s["stamp"]))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= alive
