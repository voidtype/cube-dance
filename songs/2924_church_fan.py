"""A paper fan in a hot Sunday church. One big fan is pinned at the middle of the front bottom edge,
its lemon and cobalt pleats spread over the roof and down both posts. The kick throws it open one way
and the snare folds it back the other, and its pink ribs show when the chords sing. With the bass gone it folds to a few
sticks; the drop snaps it open with a clack. Later two fans, one in each bottom corner, answer each
other, then it hangs from the roof, then the pleats go right round as a paper wheel.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "07-rudimental_feat._john_newman-feel_the_love_(fred_v_grafix_instrumental)", "artist": "",
        "bpm": 174, "seconds": 288}
SWATCHES = {"lemon": "#ffd814", "cobalt": "#1440ff", "rib": "#ff3488", "breath": "#d8f0ff"}


class Weight:
    """How loud and how low it really is, and the moment the bass lands, even if no deck says so."""

    def __init__(self):
        self.peak, self.top, self.low, self.slow, self.fast = 0.5, 0.10, 0.0, 0.05, 0.0
        self.amp, self.held, self.since = 0.3, 0.0, 0.0
        self.slam = False

    def hear(self, f, span):
        wave, dt = f.audio.wave, f.dt
        self.since += dt / span
        self.slam = False
        if wave is None or len(wave) < 64 or dt <= 0:
            self.amp += (min(1.0, f.energy) - self.amp) * 0.2
            self.low = f.audio.bass
            return self
        mono = np.asarray(wave).mean(axis=1)
        loud = float(np.sqrt(np.square(mono).mean()))
        total = np.cumsum(mono)
        n = max(2, len(mono) // 12)
        low = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
        self.fast += (low - self.fast) * (1 - np.exp(-dt / 0.05))
        self.top = max(self.fast, self.top * np.exp(-dt / 200))
        self.held = self.held + dt if self.fast > 0.5 * self.top else 0.0
        self.slam = self.held > 0.12 and self.slow < 0.32 * self.top and self.since > 24
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 1.6))
        self.peak = max(0.3, self.peak * np.exp(-dt / 200), self.peak + (loud - self.peak) * (1 - np.exp(-dt / 0.4)))
        self.amp += (min(1.0, loud / self.peak) - self.amp) * (1 - np.exp(-dt / 0.35))
        self.low = min(1.0, self.fast / self.top)
        if self.slam:
            self.since = 0.0
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    def pin(px, py, up=1):  # the angle of every light seen from the pin, 0 straight up (or down)
        return np.arctan2(x - px, (y - py) * up).astype(np.float32), np.hypot(x - px, y - py) > 0.3
    return {
        "hero": Hero("stab", 300, 2000), "score": Score(), "ears": Weight(), "x": x, "y": y, "z": z,
        "floor": (pin(0, -1.14)[0], (y > -0.86) | (np.abs(x) > 0.86)), "left": pin(-1.08, -1.14), "right": pin(1.08, -1.14), "roof": (pin(0, 1.14, -1)[0], (y < 0.86) | (np.abs(x) > 0.86)), "hub": pin(0, 0),
        "near": 0.45 + 0.55 * np.clip(z + 0.6, 0, 1), "low": (y < -0.86) & (z > 0.5),
        "lean": 0.0, "to": 0.12, "open": 0.15, "speed": 0.0, "two": np.array([0.3, 0.3]), "want": np.array([0.3, 0.3]),
        "spin": 0.0, "turn": 0.0, "puff": 9.0, "ribs": 0.0, "since": 999.0, "drops": 0, "beats": 0, "clack": 0.0, "wide": 1.0, "front": np.clip((z + 0.72) * 6, 0, 1)
    }


def leaf(q, count):
    """Pleats across a fan. q counts them from the middle. Returns paper one, paper two and the ribs."""
    fold = np.floor(q + 0.5)
    part = q + 0.5 - fold
    kind = fold % 4  # every other pleat is turned away from us, and dark
    inside = np.clip((0.5 * count - np.abs(q)) * 12, 0, 1)
    sheet = np.clip((0.47 - np.abs(part - 0.5)) * 12, 0, 1) * inside
    rib = np.clip(1.6 - np.minimum(part, 1 - part) * 18, 0, 1) * inside
    return sheet * (kind == 0), sheet * (kind == 2), rib


def render(f, rgb):
    s, c = f.state, f.colour
    score = s["score"].follow(f, s["hero"])
    hero, ear, span = s["hero"], score.ear, score.span
    w, beats = s["ears"].hear(f, span), f.dt / span
    if f.discontinuity:
        s.update(since=999.0, drops=0, puff=9.0)
    s["since"] += beats
    heavy = float(np.clip((w.slow / w.top - 0.12) / 0.3, 0, 1))
    if (score.drop or w.slam) and s["since"] > 20:
        s["since"], s["beats"], w.since = 0.0, 0, 0.0
        s["drops"] += 1
        s["open"], s["speed"], s["clack"] = 0.10, 0.0, 1.0
    since = s["since"]
    if since < 10:
        heavy = 1.0
    s["beats"] += ear.beat
    loud = w.amp ** 1.2
    act = (s["beats"] // 32 + (s["drops"] > 1)) % 4 if heavy > 0.5 else 0
    if since < 32 and s["drops"] < 2:
        act = 0
    s["clack"] *= np.exp(-beats / 1.2)
    s["ribs"] += (hero.level * hero.on - s["ribs"]) * (1 - np.exp(-beats / 0.35))

    # The hand: the kick sends it one way, the snare brings it back. A slow waft when there's neither.
    if ear.kick:
        s["to"], s["puff"], s["wide"] = 0.30, 0.0, 1.0
        s["want"][:] = 1.35, 0.22
    elif ear.snap:
        s["to"], s["wide"] = -0.30, 0.0
        s["want"][:] = 0.22, 1.35
    elif ear.beat and heavy < 0.4 and s["beats"] % 2 == 0:
        s["to"] = -s["to"]
    reach = 0.35 + 0.65 * heavy
    s["lean"] += (s["to"] * reach - s["lean"]) * (1 - np.exp(-beats / (0.28 if heavy > 0.4 else 1.0)))
    s["two"] += (s["want"] - s["two"]) * (1 - np.exp(-beats / 0.22))
    s["puff"] += beats
    # How far it's open. It has a spring in it, so the drop overshoots.
    goal = 0.16 + 0.42 * loud * (1 - heavy) + (1.38 if since < 2 else 0.72 + 0.62 * s["wide"]) * heavy + 0.10 * s["ribs"]
    if score.togo < 6 and since > 20:
        goal = 0.12
    step = min(beats, 0.12)
    s["speed"] += step * (60 * (goal - s["open"]) - 7.5 * s["speed"])
    s["open"] = float(np.clip(s["open"] + step * s["speed"], 0.06, 1.9))
    s["spin"] += ear.beat * (1 if act == 3 else 0)
    s["turn"] += (s["spin"] - s["turn"]) * (1 - np.exp(-beats / 0.18))

    z, near = s["z"], s["near"]
    lean = s["lean"] * (0.35 + 0.65 * z)  # the paper bends, so the back of the frame trails
    if act == 1:  # two fans, one from each bottom corner
        one = [leaf((a - 0.5 * o) / (0.5 * o + 1e-3) * 2.5, 5.0) for (a, _), o in
               ((s["left"], s["two"][0]), ((-s["right"][0], 0), s["two"][1]))]
        lemon = one[0][0] + one[1][1]
        cobalt = one[0][1] * 1.0
        rose = one[1][0]
        rib = np.maximum(one[0][2], one[1][2])
        away = 1.0
    else:
        name = ("floor", "", "roof", "hub")[act]
        angle, away = s[name]
        if act == 3:
            count = 8
            q = (angle / (2 * np.pi)) * count + s["turn"] + 0.35 * z
            lemon, cobalt, rib = leaf(q, 99)
        else:
            count = 9 if heavy > 0.5 else 5
            lemon, cobalt, rib = leaf((angle - lean) / s["open"] * 0.5 * count, count)
        rose = 0.0
    paper = (0.28 + 0.72 * loud) * near * away * s["front"]  # bare sticks at the back
    cobalt = cobalt * paper
    bones = rib * near * away * min(1.0, 0.10 + 0.75 * s["ribs"] * (1 - 0.4 * heavy) + 0.5 * ear.crack * heavy + s["clack"])
    warm = (lemon * paper)[:, None] * c["lemon"]
    rgb += warm + cobalt[:, None] * c["cobalt"]
    if act == 1:
        rgb += (rose * paper)[:, None] * c["rib"]
    rgb *= (1 - 0.8 * bones)[:, None]
    rgb += bones[:, None] * c["rib"]
    # The air it moves: a puff runs out along the front floor edge from the pin
    if s["puff"] < 2 and act != 1:
        gust = np.clip(1.5 - np.abs(np.abs(s["x"]) - 0.15 - 0.95 * min(1.0, s["puff"])) / 0.10, 0, 1) * s["low"]
        rgb += (gust * max(0.0, 1 - 0.5 * s["puff"]) * (0.3 + 0.7 * loud))[:, None] * c["breath"]
    if act == 0:  # the brass pin
        rgb += (s["low"] * np.clip(1.5 - np.abs(s["x"]) / 0.1, 0, 1) * (0.35 + 0.5 * s["ribs"]))[:, None] * c["rib"]
    np.clip(rgb, 0, 1, out=rgb)
    rgb *= score.light
