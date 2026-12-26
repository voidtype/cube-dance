"""Two follow spots that want the same dancer. A scarlet and a cobalt ellipse hunt round the front of the
cube. They close in on one corner until their rims touch, and every word sung makes them shy apart and
pick another corner. When the weight lands they are finally on top of one another: the overlap burns
white and stands up as a pillar, and both beams are dragged round it like skirts, narrow at the waist and
wide at the hem, one each way. Every two beats they pass through each other and the dancer stands up
again on the other side. Every eight bars she turns: upright, spinning to face you, then lying down."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Desire (Sub Focus & Dimension)", "artist": "Sub Focus/Dimension", "bpm": 174, "seconds": 215}
SWATCHES = {"scarlet": "#ff1408", "cobalt": "#0838ff", "white": "#fff4e6"}
KNOBS = {"spot": Knob(1.0, 0.6, 1.5), "spin": Knob(1.0, 0.0, 2.0)}
PADS = {"together": Pad("hold", "white")}


class Weight:
    """The sub under this song comes and goes at once. ``land`` is True on the hit that brings it back."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.full, self.quick, self.slow = 0.45, 0.0, 0.0
        self.heavy = self.land = False
        self.light_for, self.near = 9.0, 9.0

    def hear(self, f, ear, beats):
        a, dt = f.audio, f.dt
        low = 0.3 * a.bass
        if a.wave is not None and len(a.wave) >= 32:
            total = np.cumsum(np.mean(a.wave, axis=1, dtype=np.float64))
            n = len(total) // 16
            low = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self.quick += (low - self.quick) * (1 - np.exp(-dt / 0.03))
        self.slow += (low - self.slow) * (1 - np.exp(-dt / 0.35))
        self.full = max(0.45, self.slow, self.full * np.exp(-dt / 300))
        self.land = False
        self.near = 0.0 if ear.beat or ear.kick else self.near + beats
        if not self.heavy:
            self.light_for += beats
            hit = self.quick > 0.8 * self.full and self.near < 0.4 and self.light_for > 7
            if hit or self.slow > 0.72 * self.full:
                self.land = self.light_for > 7
                self.heavy, self.light_for = True, 0.0
                self.slow = max(self.slow, 0.7 * self.full)
        elif self.slow < 0.42 * self.full:
            self.heavy, self.light_for = False, 0.0
        return self


def setup(cube):
    around, along, bar = [], [], []
    p = cube.xyz / np.abs(cube.xyz).max(axis=0)
    for k in (1, 2, 0):  # the way the dancer stands: up, then pointing at the crowd, then lying down
        i, j = [v for v in range(3) if v != k]
        around.append((np.arctan2(p[:, j], p[:, i]) / TAU % 1.0).astype(np.float32))
        along.append(cube.xyz01[:, k].astype(np.float32))
        bar.append((np.abs(p[:, i]) > 0.76) & (np.abs(p[:, j]) > 0.76))
    return {"hero": Hero("voice", 330, 1300), "score": Score(fade=False), "at": Place(cube), "weight": Weight(),
            "around": around, "along": along, "bar": bar, "x": cube.xyz[:, 0].astype(np.float32),
            "y": cube.xyz[:, 1].astype(np.float32),
            # the front catches the spots whole, what goes through to the back is dimmer
            "deep": (0.35 + 0.65 * np.clip(cube.xyz01[:, 2] * 2 - 0.6, 0, 1)).astype(np.float32),
            "spots": np.array([[-1.2, -0.4], [1.2, 0.4]], np.float32), "side": np.array([-1.0, -1.0], np.float32),
            "swap": 0, "shy": 1.0, "rest": 0.0, "hot": 0.0, "spin": 0.0, "lands": -1, "since": 99.0, "wander": 0.0}


def render(f, rgb):
    st, c, ear_dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, ear_dt / s.span
    if f.discontinuity:
        st["weight"].clear()
        st.update(hot=0.0, lands=-1, since=99.0)
    w = st["weight"].hear(f, ear, beats)
    alive = min(1.0, 4 * f.energy)
    st["since"] += beats
    if w.land or f.pad["together"].pressed:
        st["lands"] += 1
        st.update(since=0.0, spin=0.0, hot=1.0)
    together = 1.0 if w.heavy or f.pad["together"].held else 0.0
    st["hot"] += (together - st["hot"]) * (1 - np.exp(-beats / 0.5))
    hot = st["hot"]
    white = c["white"]

    ink = np.zeros((f.cube.n, 3), np.float32)  # how much scarlet, cobalt and white each light gets

    # --- the hunt ------------------------------------------------------------------
    st["rest"] += beats
    st["wander"] += beats
    if hot < 0.5 and (h.note and st["rest"] > 1.8 or ear.beat and st["rest"] > 7.5):
        st["rest"], st["shy"] = 0.0, 1.0
        st["side"][int(f.cube.rng.integers(2))] *= -1  # the dancer runs one edge on
        st["swap"] ^= 1
    st["shy"] *= np.exp(-beats / 2.0)
    last = 1.0
    if s.togo < 6 and hot < 0.5:
        last = float(np.clip((s.togo - 1) / 4, 0, 1))  # before a chorus the lamps almost close
    if hot < 0.98:
        wide = np.exp(-max(0.0, s.since - 16) / 8) if s.since < 60 else 0.0  # and open right up when it comes
        size = float(f.knob["spot"] * (0.74 + 0.32 * wide + 0.10 * ear.thump + 0.12 * h.level) * (0.35 + 0.65 * last))
        corner = 1.2 * st["side"]
        shape = []
        for k in (0, 1):
            ax = k ^ st["swap"]  # one comes along the rail, the other along the post
            goal = corner.copy()
            sway = 0.16 * np.sin(TAU * st["wander"] / 8 + 2.1 * k)
            goal[ax] -= np.sign(corner[ax]) * (0.80 * size + 1.0 * st["shy"] + sway)
            st["spots"][k] += (goal - st["spots"][k]) * (1 - np.exp(-beats / 0.45))
            u, v = (st[q] - float(st["spots"][k][j]) for j, q in enumerate("xy"))
            d = np.sqrt(u * u + (1.25 * v) ** 2) - size
            fill = np.clip(0.5 - d / 0.03, 0, 1) * st["deep"]
            rim = fill * np.clip(1 + d / 0.13, 0, 1)
            shape.append(fill)
            power = (0.62 + 0.38 * h.level + 0.3 * ear.thump) * alive * (1 - hot) * (0.2 + 0.8 * last)
            rim *= float((0.35 + 0.35 * h.shine + 0.5 * ear.crack) * power)
            ink[:, k] += fill * float(power) + 0.45 * rim
            ink[:, 2] += 0.55 * rim
        ink[:, 2] += np.minimum(shape[0], shape[1]) * float(0.9 * alive * last * (1 - hot))

    # --- together ------------------------------------------------------------------
    if hot > 0.02:
        st["spin"] += (0 if f.freeze else -1 if f.reverse else 1) * beats * f.knob["spin"] / 8
        phi, act = float(st["spin"]), int(st["since"] // 32) if st["since"] < 900 else 0
        way = (max(st["lands"], 0) + act) % 3
        around, along, bar = st["around"][way], st["along"][way], st["bar"][way]
        if way == 1 or act % 2 and way == 0:
            along = 1 - along  # hems in the air, or the waist nearest the crowd
        theta = 0.125
        half = 0.032 + 0.082 * (1 - along) * (1 + 0.35 * ear.thump)
        if way == 1:
            half = 0.075 + 0.025 * ear.thump + 0.02 * along
        sway = 0.035 * np.sin(TAU * (along * 1.2 - 2 * phi))  # cloth lags behind the waist
        cloth = []
        for k in (0, 1):
            sign = 1 - 2 * k
            gap = (around - theta - sign * phi + sign * sway + 0.25) % 0.5 - 0.25  # each beam has two ends
            lit = np.clip((half - np.abs(gap)) * 60, 0, 1)
            lead = lit * np.clip(1 - (half - sign * gap) * 28, 0, 1)
            pleat = 0.75 + 0.25 * np.cos(TAU * 3 * gap / half)
            cloth.append(lit)
            lead *= float(hot * (0.18 + 0.25 * ear.crack))
            ink[:, k] += lit * pleat * float(hot * (0.85 + 0.3 * ear.thump)) + lead
            ink[:, 2] += lead
        meet = cloth[0] * cloth[1]
        ink *= (1 - 0.7 * meet)[:, None]
        ink[:, 2] += meet * float(hot)
        # She stands where they last crossed, which is always one front post and the back one across from it
        quarter = int(np.floor(4 * abs(phi) + 1e-6))
        since = (4 * abs(phi) - quarter) * 2  # beats
        spot = theta + 0.25 * (quarter % 2)
        mine = bar & (np.abs((around - spot + 0.25) % 0.5 - 0.25) < 0.125)
        tall = np.clip((1.15 * min(1.0, since / 0.5 + 0.25) - along) * 20, 0, 1)
        glow = (0.35 + 0.65 * np.exp(-since / 0.8) + 0.35 * h.level) * hot
        ink[mine] *= 0.15
        ink[:, 2] += mine * tall * float(min(glow, 1.0))
    rgb += ink @ np.stack((c["scarlet"], c["cobalt"], white))
    f.light("together", white, 0.3 + 0.7 * hot)
