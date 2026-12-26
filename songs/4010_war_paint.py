"""War paint. The frame is a face in the dark by a low fire. Two unseen fingers, a mirrored pair, drag wet
stripes over it a syllable at a time: ochre along the brow, bone down the cheeks, ochre over the temples, bone
round the jaw. A black bar is always left across the posts where the eyes should be. Between strokes it breathes.

When the weight lands the eyes snap open in the bar, ember red, the brow and jaw bare into teeth and the head
lunges from the back of the cube to the front on every kick. Later scenes stamp and snarl. In the second war the
head also turns to stare out of another side every eight beats. A breakdown wipes the face and paints it again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02-the_prodigy-warriors_dance_(album_version)", "artist": "", "bpm": 137.0, "seconds": 315}
SWATCHES = {"ochre": "#f08a10", "bone": "#fff0d8", "ember": "#ff1a06", "coal": "#7a1a02"}


class Weight:
    """This song's drops are jumps in loudness after a long, even, quieter stretch."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.slow = self.peak = self.last = 0.0
        self.beats = self.low = self.high = 0.0
        self.war = self.drop = False
        self.wars, self.since = 0, 99.0

    def hear(self, f, span):
        if f.discontinuity:
            self.clear()
        self.drop = False
        wave, dt = f.audio.wave, f.dt
        if wave is None or len(wave) < 32 or dt <= 0:
            return self
        now, beats = float(np.sqrt(np.square(np.asarray(wave)).mean())), dt / span
        self.beats = self.beats + beats if now > 0.004 else self.beats
        self.since = min(999.0, self.since + beats)
        self.fast += (now - self.fast) * (1 - np.exp(-beats / 1.2))
        rate = 1.0 if self.beats < 6 else 14.0
        self.slow += (now - self.slow) * (1 - np.exp(-beats / rate))
        self.peak = max(self.slow, self.peak * np.exp(-beats / 700))
        self.high = self.high + beats if self.fast > max(0.2, 0.72 * self.peak) else 0.0
        self.low = self.low + beats if self.fast < 0.52 * self.peak else 0.0
        slam = min(now, self.last) > max(0.34, 2.2 * self.slow, 1.6 * self.peak)  # two frames far above all that came before
        self.last = now
        if self.war and self.low > 4:
            self.war = False
        elif not self.war and self.beats > 24 and (slam or self.fast > max(0.17, 1.85 * self.slow, 0.6 * self.peak)):
            self.war = self.drop = True
            self.since = 0.0
            self.wars += 1
        elif not self.war and self.high > 8:
            self.war = True  # joined in the middle of it
            self.wars = max(1, self.wars)
        return self


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    faces = []
    for u, d in ((at.x, at.z), (at.z, at.x), (at.x, -at.z), (at.z, -at.x)):  # the head turned four ways
        level = axis == (0 if u is at.x else 2)
        front, post, side = d > 0, axis == 1, (axis != 1) & ~level
        rag = 0.07 * (at.lane - 0.5)  # bristles don't all stop together
        parts = [(level & front & (at.y > 0), np.abs(u), 0), (post & front, (1 - at.y) / 2, 1),
                 (side & (at.y > 0), (1 - d) / 2, 0), (level & front & (at.y < 0), 1 - np.abs(u), 1),
                 (post & ~front, (1 - at.y) / 2, 0)]
        keep = at.lane < 0.75  # bare skin between the bristle marks
        strokes = [(np.flatnonzero(m & keep), (p + rag)[m & keep].astype(np.float32), c) for m, p, c in parts]
        jaws = np.flatnonzero(level & front)
        faces.append({"strokes": strokes, "jaws": jaws, "u": u[jaws], "upper": at.y[jaws] > 0,
                      "eyes": np.flatnonzero(post & front), "rails": np.flatnonzero(side), "d": d[side],
                      "cheek": np.flatnonzero(post & front & (at.y < 0.05)), "feet": np.flatnonzero((at.y < -0.72) & post),
                      "left": (u[(at.y < -0.72) & post] * d[(at.y < -0.72) & post]) > 0})
    return {"at": at, "faces": faces, "hero": Hero("voice", 300, 1500), "score": Score(fade=False), "weight": Weight(),
            "bar": np.flatnonzero(post & (np.abs(at.y - 0.42) < 0.27)), "low": np.flatnonzero(at.y < -0.45),
            "paint": np.zeros(5), "goal": 0.0, "rest": 0.0, "lunge": 9.0, "snarl": 0.0, "slide": 0, "steps": 0, "lid": 0.0,
            "fire": 0.0, "was": False, "wet": 0.0}


def render(f, rgb):
    S, c, at = f.state, f.colour, f.state["at"]
    h = S["hero"]
    s = S["score"].follow(f, h)
    ear, span = s.ear, s.span
    w = S["weight"].hear(f, span)
    beats = f.dt / span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity or S["was"] and not w.war:  # wipe the face
        S["paint"][:], S["goal"], S["rest"] = 0, 0.0, 0.0
    S["was"] = w.war
    S["fire"] += beats * 0.9
    scene = int(w.since // 32) % 3 if w.war else 0
    turn = int(w.since // 8) % 4 if w.war and w.wars >= 2 else 0
    face = S["faces"][turn]

    # A low fire, only on the ground and licking up the posts
    low = S["low"]
    y, x, z = at.y[low], at.x[low], at.z[low]
    lick = 0.5 + 0.28 * np.sin(5 * x + 2.1 * S["fire"] * 2) + 0.22 * np.sin(7 * z - 3.3 * S["fire"] + 2 * x)
    tall = -0.97 + (0.20 + 0.18 * ear.rumble) * lick * (0.4 if w.war else 1)
    flame = np.where(y < tall, (0.30 + 0.45 * lick) * (0.25 if w.war else 1), 0)
    rgb[low] += c["coal"] * (flame * alive)[:, None]

    # The fingers: each syllable drags them on, one pair of stripes at a time
    if not w.war:
        if h.note:
            S["goal"] += 0.13
            S["wet"] = 1.0
        S["goal"] += beats * (0.012 + 0.035 * h.level) * (alive > 0.3)
        S["wet"] *= np.exp(-beats / 1.2)
        done = float(S["paint"].sum())
        if done >= 4.99:
            S["rest"] += beats
            if S["rest"] > 12:  # it dries, flakes off, and they start again
                S["paint"][:], S["goal"], S["rest"] = 0, 0.0, 0.0
        else:
            k = int(done + 1e-6)
            S["goal"] = min(S["goal"], done + 0.6)
            S["paint"][k] = min(1.0, S["paint"][k] + max(0.0, S["goal"] - done) * (1 - np.exp(-beats / 0.22)))
            if S["paint"][k] > 0.985:
                S["paint"][k] = 1.0
        breath = 0.5 + 0.5 * np.sin(S["fire"] * 0.87)
        flake = 1 - np.clip((S["rest"] - 8) / 4, 0, 1)
        for i, (idx, p, tone) in enumerate(face["strokes"]):
            far = S["paint"][i]
            if far <= 0:
                continue
            on = (p < far * 1.06) & (at.grain[idx] <= flake)
            glow = on * (0.13 + 0.13 * breath + 0.08 * ear.thump)
            col = c["bone"] if tone else c["ochre"]
            rgb[idx] += col * glow[:, None]
            if far < 1:  # the wet end of the stripe
                tip = np.clip(1 - (far * 1.06 - p) / 0.20, 0, 1) * on
                rgb[idx] += col * (tip * (0.45 + 0.75 * max(S["wet"], h.level * h.shine)))[:, None]
    else:
        # The stripes left on the cheeks, in hard bars
        idx = face["cheek"]
        bars = np.floor((at.y[idx] + 1) * 4.2).astype(int)
        lit = np.where(bars % 2 == 0, 1.0, 0.0)
        rgb[idx] += np.where((bars % 4 == 0)[:, None], c["ochre"], c["bone"]) * (lit * (0.42 + 0.45 * ear.thump))[:, None]

        # As the weight lands all the paint on the head flares at once, and dries black
        flare = np.exp(-w.since / 1.1)
        if flare > 0.03:
            for idx, p, tone in face["strokes"]:
                rgb[idx] += (c["bone"] if tone else c["ochre"]) * (flare * 0.9)

        # It lunges: four hard blocks shoot down the rails from the back of the head to the face
        if ear.kick and S["lunge"] > 0.6 or w.drop:
            S["lunge"] = 0.0
            S["steps"] += 1
        S["lunge"] += beats
        reach = -1.0 + 2.1 * min(1.0, S["lunge"] / 0.38) ** 0.7
        hit = np.exp(-max(0.0, S["lunge"] - 0.25) / 0.40) * (S["lunge"] > 0.2)
        if scene != 1:
            d = face["d"]
            back = reach - d
            block = np.where((back > 0) & (back < 0.75), 1.0, 0.0) * np.exp(-max(0, S["lunge"] - 0.4) / 0.14)
            rgb[face["rails"]] += c["ochre"] * (block * 1.0)[:, None]
        if scene >= 1:  # stamping, one pair of feet and then the other
            mine = face["left"] == (S["steps"] % 2 == 0)
            rgb[face["feet"]] += c["ochre"] * (mine * np.exp(-S["lunge"] / 0.45))[:, None]

        # Teeth. A snare makes them gnash: the gaps and the teeth change places.
        if ear.snap:
            S["snarl"] = 1.0
            S["slide"] ^= 1
        S["snarl"] *= np.exp(-beats / 0.5)
        u, upper = face["u"], face["upper"]
        fang = (u * 3.5 + 0.5 * upper + 0.5 * S["slide"]) % 1.0
        tooth = fang < 0.56
        wide = np.abs(u) < min(1.0, 0.25 + w.since * 0.9)  # the lips pull back from the middle
        bite = 0.48 + 0.55 * hit + 0.25 * S["snarl"]
        rgb[face["jaws"]] += c["bone"] * (tooth * wide * bite)[:, None]

    # Always the black bar, and nothing in it
    rgb[S["bar"]] = 0
    # until the eyes open
    blink = w.war and w.since > 4 and (w.since % 16) > 15.75
    S["lid"] += ((1.0 if w.war and not blink else 0.0) - S["lid"]) * (1 - np.exp(-beats / 0.07))
    if S["lid"] > 0.02:
        idx = face["eyes"]
        glare = np.exp(-w.since / 1.5)
        tall = (0.17 + 0.05 * h.level + 0.06 * glare) * S["lid"]
        gap = np.abs(at.y[idx] - 0.42)
        eye = np.clip((tall - gap) / 0.02, 0, 1)
        rgb[idx] += c["ember"] * (eye * (0.85 + 0.4 * h.level))[:, None]
        core = np.clip((0.035 + 0.05 * glare - gap) / 0.02, 0, 1) * S["lid"]
        rgb[idx] += c["ochre"] * (core * (0.4 + 0.6 * h.level))[:, None]
