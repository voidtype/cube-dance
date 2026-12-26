"""A trampoline. The floor square is a stretched fuchsia sheet that sloshes and creaks with the bass; a fat
cream ball, half of it tangerine so you can see it spin, lands on one corner, sinks a dark dent into the
sheet and is hurled up the post, over the roof and down the next one, with one more somersault every time.
In a breakdown it only hops on the spot, higher and higher. At the drop the sheet flips over to the roof and
the ball bounces on the ceiling just as happily. The second drop goes on to the walls too, with two balls.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Joi (Extended Mix)", "artist": "Funkin Matt", "bpm": 125, "seconds": 278}
SWATCHES = {"sheet": "#ff1290", "deep": "#6a0bb8", "cream": "#fff0c4", "tangerine": "#ff7a18"}
KNOBS = {"slosh": Knob(1.0, 0, 2.0), "ball": Knob(0.48, 0.25, 0.65)}
PADS = {"flip": Pad("fire", "sheet"), "bounce": Pad("fire", "cream")}
CORNERS = np.array([(-1.3, 1.3), (1.3, 1.3), (1.3, -1.3), (-1.3, -1.3)], np.float32)
H = 1.3


def setup(cube):
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": Place(cube), "clock": 0.0, "from": 0.0, "last": 2.0,
            "post": 0, "over": False, "peak": 0.6, "count": 0, "angle": 0.0, "speed": 0.0, "goal": 0.0, "turns": 0,
            "hit": 9.0, "hits": 0, "slosh": 0.0, "roll": 0.0, "square": 0, "dent": 0.0}


def flight(st, tau, post):
    """Where the ball is, in the sheet's own upright, and which way it's going."""
    a, b = CORNERS[post % 4], CORNERS[(post + 1) % 4]
    if not st["over"]:
        return np.array([a[0], -H + 0.2 + st["peak"] * 4 * tau * (1 - tau), a[1]]), 1
    v = 2 * tau - 1
    way = 1.5 + 1.5 * np.sign(v) * abs(v)**1.7          # quick off the sheet, slow over the top
    if way < 1:
        return np.array([a[0], -H + 0.2 + (2 * H - 0.2) * way, a[1]]), 1
    if way < 2:
        m = a + (b - a) * (way - 1)
        return np.array([m[0], H, m[1]]), 0
    return np.array([b[0], H - (2 * H - 0.2) * (way - 2), b[1]]), 1


def render(f, rgb):
    st, c, k, xyz = f.state, f.colour, f.knob, f.cube.xyz
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, second = s.storm if s.drops else 0.0, s.drops >= 2

    # a clock in beats that leans on the music's own beat, so landings are on it
    st["clock"] += beats
    phase = f.audio.beat
    st["clock"] = float(st["clock"] + 0.15 * (np.round(st["clock"] - phase) + phase - st["clock"]))

    # --- which way up the sheet is: a springy turn that overshoots and wobbles
    square = int(s.since // (8 if second else 16)) if s.drops and storm > 0.4 else -1
    if s.drop:
        st["goal"] += np.pi
    elif square != st["square"] and square > 0 or f.pad["flip"].pressed:
        st["goal"] += np.pi / 2 if second else np.pi
    elif storm < 0.2 and st["goal"] % (2 * np.pi) > 0.1 and s.since > 8:
        st["goal"] = np.ceil(st["goal"] / (2 * np.pi) - 0.01) * 2 * np.pi   # back down for the breakdown
    st["square"] = square
    for _ in range(3):
        st["speed"] += (np.clip(st["goal"] - st["angle"], -1.8, 1.8) * 9.0 - st["speed"] * 3.4) * beats / 3
        st["angle"] += st["speed"] * beats / 3
    ca, sa = float(np.cos(st["angle"])), float(np.sin(st["angle"]))
    qy = xyz[:, 1] * ca + xyz[:, 0] * sa                 # the sheet's own upright
    qx = -xyz[:, 1] * sa + xyz[:, 0] * ca
    qz = xyz[:, 2]

    # --- the ball
    long = 2.0
    tau = (st["clock"] - st["from"]) / st["last"]
    land = False
    if tau >= 1 or s.drop or f.pad["bounce"].pressed or tau < -0.5:
        land = tau >= 1 or s.drop
        if st["over"]:
            st["post"] = (st["post"] + 1) % 4
        st["from"], st["last"] = float(np.round(st["clock"])), long
        st["over"] = s.drive > 0.5 and (s.opened > 12 or storm > 0.3) or s.drop
        st["peak"] = 0.45 + 1.5 * s.ear.lift + 0.5 * f.energy + 0.12 * (st["count"] % 4)
        st["count"] = 0 if s.drop else st["count"] + 1
        tau = (st["clock"] - st["from"]) / st["last"]
        if land:
            st["hit"] = 0.0
    st["hit"] += beats
    st["slosh"] = 1.25 * np.exp(-st["hit"] / 1.3) if st["over"] or st["hit"] > 2 else 0.5 * np.exp(-st["hit"] / 1.1)
    st["slosh"] = float(st["slosh"])
    tau = float(np.clip(tau, 0, 1))
    level, dip = float(h.level), float(0.95 * np.exp(-st["hit"] / 0.35))
    size = float(k["ball"] * f.size**0.5 * (1 + 0.12 * h.level))
    balls = [(st["post"], tau)] + ([(st["post"] + 2, tau)] if second and storm > 0.2 else [])
    flips = (st["count"] % 4 + 1) if st["over"] else 0.5

    # --- the sheet: fuchsia to a sloshing edge, dented dark where the ball sits
    at = CORNERS[st["post"] % 4]
    d = np.hypot(qx - at[0], qz - at[1])
    if len(balls) > 1:
        d = np.minimum(d, np.hypot(qx + at[0], qz + at[1]))
    wave = np.cos(2.6 * d - 3.6 * st["hit"])             # out from where it was hit
    top = -H + 0.17 + k["slosh"] * (st["slosh"] * np.maximum(wave, -0.15) * np.exp(-0.25 * d)
                                    + 0.16 * level * np.cos(5.0 * qx + 4.0 * qz + 2.0 * st["clock"]))
    under = np.clip((top - qy) * 30, 0, 1)
    lip = np.clip(1.4 - np.abs(top - qy - 0.05) / 0.06, 0, 1)
    weave = 0.35 + 0.65 * (np.sin(9.0 * d - 6.0 * st["hit"]) > -0.2)     # ripples across the weave
    dent = np.clip((d - dip) * 12, 0, 1)
    glow = under * weave * dent * alive * (0.75 + 0.45 * level)
    low = np.clip((top - qy) * 1.6, 0, 1)
    rgb += c["sheet"] * (glow * (1 - 0.7 * low))[:, None] + c["deep"] * (glow * low)[:, None]
    rgb += c["sheet"] * (lip * dent * alive * 1.2)[:, None]
    # the rim of the dent, stretched bright
    rim = np.clip(1.3 - np.abs(d - dip - 0.05) / 0.07, 0, 1) * (qy < -1.0)
    rgb += c["cream"] * (rim * np.exp(-st["hit"] / 0.4) * alive * 0.8)[:, None]

    rgb *= s.light
    # --- the ball, last and brightest, with a gap of dark round it
    for post, t in balls:
        there, up = flight(st, t, post)
        there = there.astype(np.float32)
        off = np.stack((qx - there[0], qy - there[1], qz - there[2]), 1)
        a, b = CORNERS[post % 4], CORNERS[(post + 1) % 4]
        fwd = off @ np.array([(b - a)[0] / 2.6, 0, (b - a)[1] / 2.6], np.float32)
        squash = float(0.45 * np.exp(-min(t, 1 - t) / 0.05))    # flat on the sheet
        fast = 0.35 * abs(2 * t - 1) * st["over"] * (1 - squash * 2)
        tall = 1 - squash + fast if up else 1.0
        gap = np.sqrt((off[:, 1] / tall)**2 + off[:, 0]**2 + off[:, 2]**2 if up else (off * off).sum(1))
        rgb *= np.clip((gap - size) * 9, 0, 1)[:, None]
        i = np.flatnonzero(gap < size)
        spin = 6.283 * flips * t
        half = np.sin(np.arctan2(off[i, 1], fwd[i] + 0.02) - spin) > 0
        edge = np.clip((size - gap[i]) * 30, 0, 1) * s.hero_light * alive
        rgb[i] += np.where(half[:, None], c["cream"] * 1.3, c["tangerine"] * 0.9) * edge[:, None]
        # puffs left behind on the way, one for each beat of a somersault
        if st["over"]:
            for j in range(1, 4):
                if t - 0.075 * j > 0:
                    was, _ = flight(st, t - 0.075 * j, post)
                    n = np.flatnonzero((np.abs(qy - float(was[1])) < 0.21) & (gap > size + 0.06))
                    r = np.sqrt((qx[n] - was[0])**2 + (qy[n] - was[1])**2 + (qz[n] - was[2])**2)
                    puff = np.clip((0.15 - 0.03 * j - np.abs(r - 0.05)) * 25, 0, 1)
                    rgb[n] += c["tangerine"] * (puff * (0.8 - 0.2 * j) * alive * s.hero_light)[:, None]
    f.light("flip", c["sheet"], 0.3 + 0.7 * h.level)
