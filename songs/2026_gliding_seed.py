"""A gliding seed, the kind with one paper-thin wing. Cream with a gold heart, it slips off the roof and swoops,
stalls, dips and swoops again, banking round the cube on its way down while its indigo shadow climbs from the floor
to meet it. Every phrase the choir sings lets another one go. The only other thing alight is a thin line of ground.
At the drop the ground cracks open from the middle of each side and is gone, the shadows peel off into the
hole, and the wings that were falling go up instead: a loose thermal, then a V like geese, then two flocks
winding through each other. The second drop does it at dawn, with coral burning behind the wings."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Falling Feels Like Flying (ft Kabusa Oriental Choir)", "artist": "ANOTR", "bpm": 128, "seconds": 196}
SWATCHES = {"paper": "#ffe9c0", "heart": "#ff9d0a", "shadow": "#2a22c8", "coral": "#ff3f38", "earth": "#7a3208"}
KNOBS = {"wings": Knob(1.0, 0.3, 1.5), "tails": Knob(0.7, 0, 1.2)}
PADS = {"let go": Pad("fire", "paper"), "no floor": Pad("hold", "shadow")}
SEEDS = 7


def setup(cube):
    at = Place(cube)
    at.around, at.y, at.arm = (v.astype(np.float32) for v in (at.around, at.y, at.arm))
    return {"hero": Hero("voice", 240, 1000), "score": Score(), "at": at,
            "floor": np.flatnonzero(at.y < -0.93), "tail": np.zeros(cube.n, np.float32),
            "u": np.arange(SEEDS) * 0.31 % 1.0, "base": np.full(SEEDS, -9.0), "ph": np.arange(SEEDS) * 1.7,
            "way": np.where(np.arange(SEEDS) % 2, -1.0, 1.0), "born": np.full(SEEDS, 9.0), "next": 1, "last_u": 0.1,
            "gone": 0.0, "wind": 0.0, "wait": 0.0}


def wing(at, u, v, bank, span, chord):
    """A crescent wrapped round the cube: u in turns, v is height. Returns its light and how near the heart is."""
    du = (at.around - u + 0.5) % 1.0 - 0.5
    out = np.abs(du) / span
    lift = at.y - v - bank * du + 0.16 * out * out
    thick = chord * np.clip(1 - out * out, 0, 1)
    return np.clip((thick - np.abs(lift)) * 14, 0, 1), np.clip(1.4 - np.abs(du) / 0.045, 0, 1)


def render(f, rgb):
    s, h, at, c = f.state, f.state["hero"], f.state["at"], f.colour
    sc = s["score"].follow(f, h)
    beats = f.dt / sc.span
    if f.discontinuity:
        s["tail"][:] = 0
        s["base"][:] = -9.0
        s["gone"] = 0.0
    up = sc.storm > 0.5 or f.pad["no floor"].held
    s["gone"] = float(np.clip(s["gone"] + (beats if up else -beats / 6), 0, 1.6))
    s["wind"] += beats * (0.75 + 0.5 * sc.ear.thump)
    base, u, ph = s["base"], s["u"], s["ph"]
    s["born"] += beats
    s["wait"] -= beats
    scene = sc.scene % 3 if up else -1

    # One seed is always in the air. The others wait for a voice.
    let_go = f.pad["let go"].pressed or (h.note and s["wait"] <= 0)
    if sc.drop:
        for i in range(SEEDS):
            base[i] = -0.95 + 0.27 * i
            s["born"][i] = 0.2 * i
    if not up:
        if base[0] < -1.0:
            s["last_u"] = (s["last_u"] + 0.375) % 1
            base[0], u[0], ph[0], s["born"][0] = 0.97, s["last_u"], 0.0, 0.0
        if let_go:
            i = s["next"]
            if base[i] < -1.0:
                s["last_u"] = (s["last_u"] + 0.25) % 1
                base[i], u[i], ph[i], s["born"][i] = 0.97, s["last_u"], 0.0, 0.0
                s["next"] = i % (SEEDS - 1) + 1
                s["wait"] = 1.5
        base -= np.where(base > -5, beats * 0.115 * np.clip(s["born"] / 1.5, 0.05, 1), 0)
    else:
        base += beats * (0.2 + 0.2 * sc.ear.thump)
        low = base > 1.35
        base[low] = -1.25
        base[base < -5] = -1.25
        if let_go:
            s["born"][int(np.argmin(np.abs(base + 0.2)))] = 0.0
            s["wait"] = 0.5
    ph += beats * (np.pi / 4)

    # The ground, a line that cracks from the middle of each side
    fl = s["floor"]
    ground = (at.arm[fl] < 1.05 - s["gone"] * 1.1) * np.clip(1.1 - s["gone"], 0, 1)
    rgb[fl] += c["earth"] * (0.5 * ground * (1 - 0.5 * h.shine))[:, None]
    crack = np.clip(1 - np.abs(at.arm[fl] - 1.05 + s["gone"] * 1.1) * 9, 0, 1) * (0 < s["gone"] < 1.1)
    rgb[fl] += c["heart"] * (crack * up)[:, None]

    light = np.zeros(at.n, np.float32)
    gold = np.zeros(at.n, np.float32)
    shade = np.zeros(at.n, np.float32)
    flap = 0.04 * sc.ear.thump * sc.drive
    for i in range(SEEDS):
        if base[i] < -1.6:
            continue
        # Swoop, stall, dip: quick at the bottom of each swing and nearly still at the top
        swing, steep = np.cos(ph[i]), -np.sin(ph[i])
        fall = min(1.0, s["born"][i] / 3)
        if scene == 1:                                   # a V, all one way
            k = i - 3
            spot = (s["wind"] * 0.055 + 0.055 * k) % 1
            high = ((s["wind"] * 0.26 - 0.17 * abs(k) + 1.3) % 2.7) - 1.3
            bank, span, chord = -2.2 * np.sign(k), 0.10, 0.20
            s["u"][i] = spot
        elif scene == 2:                                 # two flocks winding through each other
            u[i] = (u[i] + s["way"][i] * beats * 0.075) % 1
            spot, high, bank, span, chord = u[i], base[i], 2.4 * s["way"][i], 0.15, 0.17
        else:
            u[i] = (u[i] + s["way"][i] * beats * (0.045 - 0.03 * swing)) % 1
            spot, high = u[i], base[i] + (0.24 * (swing - 1) * fall if not up else 0.16 * swing)
            bank, span, chord = 2.0 * steep * fall * s["way"][i], 0.17 + 0.03 * up, 0.17 + 0.05 * up
        lit, near = wing(at, spot, high, bank, span * f.size, chord + flap)
        fresh = np.exp(-s["born"][i] / 1.2)
        amount = lit * (0.62 + 0.38 * max(h.level * h.shine, fresh)) * (1.0 if i == 0 or up else 0.7)
        np.maximum(light, amount, out=light)
        np.maximum(gold, near * lit, out=gold)
        # Its shadow starts on the floor and rises to meet it, or drops through where the floor was
        if s["gone"] < 1.6 and high > -1.0:
            deep = -0.97 + 0.42 * np.clip(0.97 - base[i], 0, 1.3) - 1.2 * s["gone"] * up
            if deep < high - 0.1:
                dark, _ = wing(at, spot, deep, -bank * 0.5, 0.13, 0.13)
                np.maximum(shade, dark, out=shade)

    if up:                                               # nothing lands where the floor was
        light[fl] *= 1 - 0.85 * min(1.0, s["gone"])
    s["tail"] *= np.exp(-beats / (0.9 + 0.8 * up))
    np.maximum(s["tail"], light * 0.8, out=s["tail"])
    dawn = min(1.0, sc.storm * (1.0 if sc.drops > 1 else 0.6))
    tail_colour = c["heart"] * (1 - dawn) + c["coral"] * dawn
    rgb += c["shadow"] * (shade * 0.8)[:, None]
    behind = s["tail"] * np.sqrt(s["tail"]) * (1 - light) * f.knob["tails"]
    rgb += tail_colour * (behind * (0.5 + 0.75 * up))[:, None]
    rgb *= sc.light
    seen = light * f.knob["wings"] * max(sc.hero_light, 0.0)
    rgb *= (1 - np.clip(seen, 0, 1))[:, None]
    rgb += (c["paper"] * (1 - gold)[:, None] + c["heart"] * gold[:, None]) * seen[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("let go", c["paper"], 0.3 + 0.7 * h.level)
