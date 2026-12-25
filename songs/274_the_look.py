"""An out-of-season seaside promenade at dusk. Twenty bulbs hang along the top of the frame, and the
organ tune strolls along them: each note lights the next one and its twin across the way, forwards when the tune goes up and back
when it goes down, with a broken reflection in the wet floor underneath.

At first there are only the bulbs. With the beat come two people at neighbouring posts, nodding one a beat
behind the other, who move on to other posts every eight bars, and a clockwork tide: a tilted waterline that
ticks round and up a notch on every beat, then ticks back out. When it's quiet one of them goes home and
the other stays to look at the sea, now only a bright line of foam round the pier, and two small gulls glide along
opposite sides of the frame, over the top, down a post and along the water, each with a patch of moonlit sea
under it; after the first chorus their wings are wider. Before a chorus the tide draws right out and the power fails for a beat.

The first chorus is a giant gull flapping through the cube, a V of two wings lit only where they cut the
frame. The second is a slatted sun that bursts out of the sea and clicks from one side of the pier to the
next, a notch of its slats for each organ note. In the last the gull flies across the sun, gold where they meet.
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
    # The small gull's way round: along the top, down a post, along the floor, up a post
    k = 1.2
    stops = np.array([(k, k, k), (-k, k, k), (-k, -k, k), (-k, -k, -k), (-k, k, -k), (k, k, -k), (k, -k, -k), (k, -k, k)])
    way, off = np.zeros(cube.n), np.full(cube.n, 9.0)
    for i in range(8):
        a, b = stops[i], stops[(i + 1) % 8]
        t = np.clip((xyz - a) @ (b - a) / np.square(b - a).sum(), 0, 1)
        d = np.linalg.norm(xyz - a - t[:, None] * (b - a), axis=1)
        way = np.where(d < off, i + t, way)
        off = np.minimum(off, d)
    return {"hero": Hero("voice", 320, 1100), "score": Score(), "at": at,
            "which": which, "bulb": (near < 0.19) & (at.up > 0.88), "wire": (near < 0.035) & (at.up > 0.93),
            "wet": (near < 0.21) & (at.up < 0.07) & dash,
            "near": near, "way": way, "lane": off < 0.24, "stops": stops, "here": 0.0,
            "hit": 0.0, "sea": 0.0, "still": 0.0, "slat": 0.0, "step": 0,
            "glow": np.zeros(BULBS), "place": 0, "was": 0.5, "nod": np.zeros(2),
            "ticks": 0, "tide": 0.1, "turn": 0.0, "flap": 0.0, "wing": 0.8, "swim": 0.0,
            "people": np.zeros(2), "gull": 0.0, "sun": 0.0, "side": 0.0, "lit": 99.0}


def render(f, rgb):
    m, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = m["score"].follow(f, h)
    ear, beats, up = s.ear, f.dt / s.span, g.up
    if f.discontinuity:
        m["glow"][:] = 0
        m["nod"][:] = 0
        m["hit"] = 0.0
        m["lit"] = 99.0
        if f.track:
            m["here"] = 0.0
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, length):
        m[name] += (to - m[name]) * (1 - np.exp(-beats / length))

    # Well into the song already? The deck knows, even just after a jump. Without one, count what's been heard
    gone = getattr(f.track, "elapsed", None) if f.track else None
    m["here"] += beats
    past = m["here"] > 48 if gone is None else gone > 40 * s.span
    playing = s.drive > 0.45 and (s.opened > 24 or past)
    named = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    chorus = s.since < 32 or (s.storm > 0.7 or named) and s.drops > 0
    act, scene = s.drops, s.scene
    if not f.track and not s.drops:  # no deck to say where the choruses are, so take turns
        act, scene = s.opened // 128 + 1, 0
        chorus = playing and s.opened // 32 % 4 == 3
    # What's on the front tonight: a gull, then the sun, then the gull across the sun
    show = "gull" if act < 2 else ("sun", "sun", "gull", "both")[(scene if act == 2 else scene + 3) % 4]
    gull = float(chorus and show != "sun" or f.pad["gull"].held)
    sun = float(chorus and show != "gull" or f.pad["sun"].held)
    # A drop opens on its first beat, half as wide on the second, then goes on
    burst = 1.0 if s.since < 1 else 0.5 if s.since < 2 else 0.0
    if s.drop:
        m["gull"], m["sun"], m["still"], m["flap"], m["wing"] = gull, sun, 0.0, 0.0, 0.92
        m["people"][:] = 0
        m["side"] = float(m["step"])
    ease("gull", gull, 0.5)
    ease("sun", sun, 0.5)
    met = s.opened >= 32 or s.drops > 0 or past  # only the bulbs until there's a beat
    ease("sea", float(met), 1.0)
    ease("still", float(met and s.calm > 4 and not chorus), 1.5)
    quiet = met and s.calm > 4 and not chorus
    ease("people", np.array([quiet or met and playing, met and playing]) * float(not (chorus and scene % 2 == 0)), 1.0)
    out = float(np.clip((s.togo - 1) / 12, 0, 1))  # the tide draws out before a chorus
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
    high = high * (0.15 + 0.85 * out)
    high = high + (0.40 - high) * m["sun"]
    ease("tide", high, quick)
    ease("turn", turn, quick)
    lean = 0.16 * (1 - m["sun"])
    a = 6.283 * m["turn"]
    level = m["tide"] + lean * (g.x * np.cos(a) + g.z * np.sin(a))
    depth = level - up
    # The small gull, and the moonlit patch under it
    fly = m["swim"] * 6 % 8
    flock = (fly, (fly + 4) % 8)  # always one on your side
    clear = alive * f.knob["tide"] * (1 - 0.85 * m["gull"]) * m["sea"]
    line = clear
    if m["still"] > 0.02:
        moon = np.zeros(len(up), bool)
        for at in flock:
            i = int(at)
            bird = m["stops"][i] + (m["stops"][(i + 1) % 8] - m["stops"][i]) * (at - i)
            moon |= np.square(f.cube.xyz[:, 0] - bird[0]) + np.square(f.cube.xyz[:, 2] - bird[2]) < 1.3
        clear = clear * np.where(moon, 1.0, 1 - m["still"])
    rgb += c["foam"] * ((np.abs(depth) < 0.03) * 0.95 * line)[:, None]
    ripple = (depth > 0.05) & ((depth * 11 + 0.15 * np.sin(5 * g.x + 4 * g.z)) % 1.0 < 0.30)
    rgb += c["sea"] * (ripple * (0.5 + 0.35 * ear.thump) * clear * (1 - 0.6 * m["sun"]))[:, None]

    # --- two people nodding ---
    for i, tint in enumerate((c["coral"], c["sea"])):
        here = m["people"][i]
        if here < 0.02:
            continue
        who = g.post & (g.quarter == (i + max(0, scene)) % 4)
        head = 0.74 - 0.17 * m["nod"][i]
        rgb[who] *= 1 - here
        body = who & (up < 0.52) & (up > 0.12)
        rgb += tint * (body * (0.32 + 0.38 * m["still"]) * here * alive)[:, None]
        rgb += tint * (who & (np.abs(up - head) < 0.075))[:, None] * (1.1 * here * alive)

    # --- gulls: one far off when it's quiet, one enormous in the chorus ---
    if ear.beat and n % 4 == 0:
        m["flap"] = 1.0
    m["flap"] *= np.exp(-beats / 1.1)
    far = m["still"] * (1 - m["gull"]) * (1 - m["sun"]) * alive
    wing = None
    if m["gull"] > 0.01:
        ease("wing", 0.92 - 1.60 * m["flap"], 0.22)
        yaw = 0.785 + 0.19635 * (n // 4)  # it banks a notch every bar
        p = turned(f.cube.xyz, yaw=yaw, at=(0, -0.4 + 0.35 * m["flap"], 0))
        wide = np.abs(p[:, 0])
        gap = p[:, 1] - m["wing"] * wide
        tip = wide > 1.25
        wing = np.abs(gap) < 0.30 + 0.32 * burst
        under = (gap < -0.42 - 0.32 * burst) & (gap > -0.66 - 0.32 * burst)
        rgb += np.where(tip[:, None], c["coral"], c["foam"]) * (wing * 0.95 * m["gull"] * alive)[:, None]
        rgb += c["deep"] * (under * 0.9 * m["gull"] * alive)[:, None]
    if far > 0.02:
        reach = (0.38 if s.drops else 0.30) + 0.22 * np.sin(m["swim"] * 6.283 * 8)  # wings out, wings in
        for at in flock:
            ahead = np.abs((m["way"] - at + 4) % 8 - 4)
            rgb += c["foam"] * (m["lane"] & (ahead < reach) & (ahead > 0.05))[:, None] * (0.95 * far)

    # --- a slatted sun, standing in the sea ---
    if m["sun"] > 0.01:
        if ear.beat and n % (4 if scene % 2 else 8) == 0:
            m["step"] += 1
        ease("side", m["step"], 0.25)
        b = 1.5708 * m["side"]
        middle = (1.3 * np.cos(b), 0.45, 1.3 * np.sin(b))
        d = ball(turned(f.cube.xyz, at=middle), 1.52 + 0.10 * ear.thump + 0.42 * burst)
        slats = (up * 9 + m["slat"]) % 1.0 < 0.70
        above = (d < 0) & ((depth < -0.03) & slats | (burst > 0))
        below = (d < 0.15) & ripple
        mix = np.clip((up - 0.4) * 2, 0, 1)[:, None]
        paint = c["rose"] * (1 - mix) + c["coral"] * mix
        if burst:
            paint = np.where((d < -0.30)[:, None], c["bulb"], c["coral"])
        if wing is not None:  # the gull in front of the sun
            meet = wing & (d < 0) & (m["gull"] > 0.5)
            rgb[meet] = 0
            rgb += c["bulb"] * (meet * 1.1 * m["sun"] * alive)[:, None]
            above = above & ~meet
        rgb += paint * (above * (0.85 + 0.15 * burst) * m["sun"] * alive)[:, None]
        rgb += c["coral"] * (below * 0.6 * m["sun"] * alive)[:, None]

    # The power fails before a chorus and is back on its first beat
    rgb *= 1.0 if burst else s.light

    # --- the organ, out for a walk along the bulbs ---
    glow = m["glow"]
    glow *= np.exp(-beats / 1.1)
    m["hit"] *= np.exp(-beats / 0.6)
    if h.note:
        step = -1 if h.pitch < m["was"] - 0.04 else 1
        m["was"] = h.pitch
        m["hit"] = 1.0
        m["slat"] += 0.25
        m["place"] = (m["place"] + (-step if f.reverse else step)) % BULBS
    spots = m["place"] + (np.arange(4) * 5 if chorus else np.arange(2) * 10)
    if h.on or h.note:
        glow[spots % BULBS] = np.maximum(glow[spots % BULBS], 0.75 + 0.25 * h.level)
    shown = glow.copy()
    # The illuminations come on one after another, then go off the same way
    order = np.arange(BULBS) / BULBS
    front = m["lit"] / 4
    shown = np.maximum(shown, 0.85 * ((front > order) & (front - 2 < order)))
    light = shown[m["which"]] * alive * f.knob["bulbs"] * (1.0 if burst else s.hero_light)
    # The newest bulb flares out to its neighbours as the note starts
    now = np.zeros(BULBS, bool)
    now[spots % BULBS] = m["hit"] > 0.35
    on = m["bulb"] | (m["near"] < 0.25) & (up > 0.88) & now[m["which"]]
    rgb[on] *= (1 - 0.9 * np.minimum(1, h.shine + shown[m["which"][on]]))[:, None]
    warm = c["bulb"] + 0.35 * np.clip(light - 0.6, 0, 1)[:, None]
    rgb += warm * (on * light * 1.35)[:, None]
    rgb += c["bulb"] * (m["wire"] * 0.22 * alive)[:, None]
    rgb += c["bulb"] * (m["wet"] * light * 0.65)[:, None]
    f.light("lights", c["bulb"], 0.3 + 0.7 * h.level)
