"""An out-of-season seaside promenade at dusk. Twenty bulbs hang along the top of the frame, and the
organ tune strolls along them: each note lights the next one and its twin across the way, forwards when the tune goes up and back
when it goes down, with a broken reflection in the wet floor underneath.

Two people stand at neighbouring posts and nod, one a beat behind the other. The tide is clockwork: a tilted
waterline that ticks round and up a notch on every beat, then ticks back out. When it's quiet the
people leave and one small gull glides over the sea. The first chorus switches on the illuminations bulb
by bulb while a giant gull flaps through the cube, a V of two wings lit only where they cut the frame.
The second is a slatted sun standing in the sea, clicking from one side of the pier to the next.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, turned

API = 1
SONG = {"title": "The Look", "artist": "Metronomy", "bpm": 169.98, "seconds": 277}
SWATCHES = {"bulb": "#ffc35c", "sea": "#008f9c", "deep": "#123a9c", "coral": "#ff3b30",
            "foam": "#c8fff0", "rose": "#ff5f8f"}
KNOBS = {"bulbs": Knob(1.0, 0, 1.4), "tide": Knob(1.0, 0, 1.4)}
PADS = {"gull": Pad("hold", "foam"), "sun": Pad("hold", "coral"), "lights": Pad("fire", "bulb")}
BULBS = 20


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz
    side = 1.3
    # Five bulbs to a side, going round the top
    along = np.linspace(-0.8, 0.8, 5) * side
    walk = np.concatenate([np.stack((along, np.full(5, side)), 1), np.stack((np.full(5, side), -along), 1),
                           np.stack((-along, np.full(5, -side)), 1), np.stack((np.full(5, -side), along), 1)])
    gap = np.linalg.norm(xyz[:, None, [0, 2]] - walk[None], axis=2)
    which = gap.argmin(axis=1)
    near = gap.min(axis=1)
    dash = np.sin(near * 70) > 0  # a reflection in ripples
    return {"hero": Hero("voice", 320, 1100), "score": Score(fade=False), "at": at,
            "which": which, "bulb": (near < 0.19) & (at.up > 0.88), "wire": (near < 0.035) & (at.up > 0.93),
            "wet": (near < 0.21) & (at.up < 0.07) & dash,
            "glow": np.zeros(BULBS), "place": 0, "was": 0.5, "nod": np.zeros(2),
            "ticks": 0, "tide": 0.1, "turn": 0.0, "flap": 0.0, "wing": 0.8, "swim": 0.0,
            "people": 0.0, "gull": 0.0, "sun": 0.0, "side": 0.0, "lit": 99.0}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats, up = s.ear, f.dt / s.span, g.up
    if f.discontinuity:
        m["glow"][:] = 0
        m["nod"][:] = 0
        m["lit"] = 99.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, length):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / length))

    playing = s.drive > 0.45 and s.opened > 24
    chorus = s.since < 32 or s.storm > 0.7 and s.drops > 0
    # What's on the front tonight: a gull, the sun, or both in turn
    sunny = s.drops > 1 and s.scene % 3 != 2
    ease("gull", float(chorus and not sunny or f.pad["gull"].held), 0.7)
    ease("sun", float(chorus and sunny or f.pad["sun"].held), 0.7)
    ease("people", float(playing and not (chorus and s.scene % 2 == 0)), 1.5)
    if s.drop or f.pad["lights"].pressed:
        m["lit"] = 0.0
    m["lit"] += beats

    # --- the clockwork tide ---
    if ear.beat:
        m["ticks"] += 1
        m["nod"][m["ticks"] % 2] = 1.0
    n = m["ticks"]
    m["nod"] *= np.exp(-beats / 0.75)
    m["swim"] += beats / 32
    if playing:
        high, turn, quick = 0.06 + 0.46 * (1 - abs(n % 48 / 24 - 1)), n / 16, 0.10
    else:
        high, turn, quick = 0.16 + 0.08 * np.sin(m["swim"] * 6.283), m["turn"] + beats / 64, 3.0
    high = high + (0.40 - high) * m["sun"]
    ease("tide", high, quick)
    ease("turn", turn, quick)
    lean = 0.16 * (1 - m["sun"])
    a = 6.283 * m["turn"]
    level = m["tide"] + lean * (g.x * np.cos(a) + g.z * np.sin(a))
    depth = level - up
    clear = alive * f.knob["tide"] * (1 - 0.85 * m["gull"])
    rgb += c["foam"] * ((np.abs(depth) < 0.03) * 0.95 * clear)[:, None]
    ripple = (depth > 0.05) & ((depth * 11 + 0.15 * np.sin(5 * g.x + 4 * g.z)) % 1.0 < 0.30)
    rgb += c["sea"] * (ripple * (0.5 + 0.35 * ear.thump) * clear * (1 - 0.6 * m["sun"]))[:, None]

    # --- two people nodding ---
    for i, tint in enumerate((c["coral"], c["sea"])):
        if m["people"] < 0.02:
            break
        who = g.post & (g.quarter == i)
        head = 0.74 - 0.17 * m["nod"][i]
        rgb[who] *= 1 - m["people"]
        body = who & (up < 0.52) & (up > 0.12)
        rgb += tint * (body * 0.40 * m["people"] * alive)[:, None]
        rgb += tint * (who & (np.abs(up - head) < 0.075))[:, None] * (1.1 * m["people"] * alive)

    # --- gulls: one far off when it's quiet, one enormous in the chorus ---
    if ear.beat and n % 4 == 0:
        m["flap"] = 1.0
    m["flap"] *= np.exp(-beats / 1.1)
    far = (1 - s.drive) * (s.calm > 4) * (1 - m["gull"]) * alive
    if m["gull"] > 0.01:
        ease("wing", 0.92 - 1.60 * m["flap"], 0.22)
        rise = 1 - np.exp(-s.since / 1.2) if s.since < 32 else 1.0
        yaw = 0.785 + 0.19635 * (n // 4)  # it banks a notch every bar
        p = turned(f.cube.xyz, yaw=yaw, at=(0, -1.9 + 1.5 * rise + 0.35 * m["flap"], 0))
        wide = np.abs(p[:, 0])
        gap = p[:, 1] - m["wing"] * wide
        tip = wide > 1.25
        wing = np.abs(gap) < 0.30
        under = (gap < -0.42) & (gap > -0.66)
        rgb += np.where(tip[:, None], c["coral"], c["foam"]) * (wing * 0.95 * m["gull"] * alive)[:, None]
        rgb += c["deep"] * (under * 0.9 * m["gull"] * alive)[:, None]
    if far > 0.02:
        way = m["swim"] * 1.0 % 1.0
        body = np.abs((g.around - way + 0.5) % 1.0 - 0.5)
        wing = 0.66 + (0.9 + 0.7 * np.sin(m["swim"] * 6.283 * 6)) * body
        rgb += c["foam"] * ((body < 0.17) & (np.abs(up - wing) < 0.035))[:, None] * (0.8 * far)

    # --- a slatted sun, standing in the sea ---
    if m["sun"] > 0.01:
        ease("side", n // 8, 0.25)
        b = 1.5708 * m["side"]
        rise = min(1.0, s.since / 4) if s.since < 32 else 1.0
        middle = (1.3 * np.cos(b), -1.3 + 1.75 * rise, 1.3 * np.sin(b))
        d = ball(turned(f.cube.xyz, at=middle), 1.52 + 0.10 * ear.thump)
        slats = (up * 9 + m["swim"] * 4) % 1.0 < 0.70
        above = (d < 0) & (depth < -0.03) & slats
        below = (d < 0.15) & ripple
        mix = np.clip((up - 0.4) * 2, 0, 1)[:, None]
        rgb += (c["rose"] * (1 - mix) + c["coral"] * mix) * (above * 0.85 * m["sun"] * alive)[:, None]
        rgb += c["coral"] * (below * 0.6 * m["sun"] * alive)[:, None]

    # --- the organ, out for a walk along the bulbs ---
    glow = m["glow"]
    glow *= np.exp(-beats / 1.4)
    if h.note:
        step = -1 if h.pitch < m["was"] - 0.04 else 1
        m["was"] = h.pitch
        m["place"] = (m["place"] + (-step if f.reverse else step)) % BULBS
    spots = m["place"] + (np.arange(4) * 5 if chorus else np.arange(2) * 10)
    if h.on or h.note:
        glow[spots % BULBS] = np.maximum(glow[spots % BULBS], 0.75 + 0.25 * h.level)
    shown = glow.copy()
    # The illuminations come on one after another, then go off the same way
    order = np.arange(BULBS) / BULBS
    front = m["lit"] / 4
    shown = np.maximum(shown, 0.85 * ((front > order) & (front - 2 < order)))
    light = shown[m["which"]] * alive * f.knob["bulbs"]
    on = m["bulb"]
    rgb[on] *= (1 - 0.9 * np.minimum(1, h.shine + shown[m["which"][on]]))[:, None]
    warm = c["bulb"] + 0.35 * np.clip(light - 0.6, 0, 1)[:, None]
    rgb += warm * (on * light * 1.35)[:, None]
    rgb += c["bulb"] * (m["wire"] * 0.22 * alive)[:, None]
    rgb += c["bulb"] * (m["wet"] * light * 0.65)[:, None]
    f.light("lights", c["bulb"], 0.3 + 0.7 * h.level)
