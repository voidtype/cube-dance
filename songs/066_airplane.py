"""A window seat, and the cube is the aircraft: red wingtip on the left, green on the right.

It starts on the ground at night. Only the wing lights blink, then runway lights stream past
underneath and torn scraps of cloud go by, lit by the wing lights. The drop breaks out of the top of
the weather: a hard ring of sunlight opens from the nose and leaves black air behind it, with an amber
blade of horizon banking through the frame, a sun cut out like a disc, and blue sky seen only through
two round cabin windows, cut off where the horizon crosses them. Later scenes hang on a wingtip with
other aircraft crawling by, roll right over as two crossed blades, or sweep three hard sunbeams.
The hero is a pair of white contrails, one down each side, that loop the loop: a note is a stroke.
The second drop is the same air at sunset and starts with the roll. The outro lands.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Airplane - Culture Shock Remix", "artist": "Sub Focus/Culture Shock", "bpm": 174, "seconds": 264}
SWATCHES = {"sky": "#0a4dff", "dusk": "#5a10b8", "cloud": "#6fa0e0", "rose": "#ff4a6a", "sun": "#ffb020",
            "vapour": "#f4fbff", "port": "#ff1010", "starboard": "#00ff50", "runway": "#ff8a1a"}
KNOBS = {"contrails": Knob(1.0, 0, 1.5), "cloud": Knob(1.0, 0.2, 1.5), "bank": Knob(1.0, 0, 1.6)}
PADS = {"burst": Pad("fire", "sun"), "strobe": Pad("fire", "vapour")}
TAU = 2 * np.pi
FOLD = 256


def _weather(rng):
    """Lumps of cloud that wrap both ways, every level equally common, 0 to 1."""
    noise = np.fft.rfft2(rng.standard_normal((FOLD, FOLD)))
    fy, fx = np.fft.fftfreq(FOLD)[:, None] * FOLD, np.fft.rfftfreq(FOLD)[None] * FOLD
    r = np.hypot(fx, fy)
    tex = np.fft.irfft2(noise * (np.exp(-np.square(r / 5)) + 0.18 * np.exp(-np.square(r / 16))))
    order = np.argsort(np.argsort(tex.ravel())).reshape(tex.shape)
    return (order / tex.size).astype(np.float32)


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # The loop: up the nose, back along the roof, down the tail, forward along the belly
    side = np.abs(at.x) > 0.8
    legs = np.stack((np.where(at.z > 0.8, (at.y + 1) / 2, 9), np.where(at.y > 0.8, 1 + (1 - at.z) / 2, 9),
                     np.where(at.z < -0.8, 2 + (1 - at.y) / 2, 9), np.where(at.y < -0.8, 3 + (at.z + 1) / 2, 9)))
    # How far along its edge from the middle of a wing's four sides, where the wing light blooms from
    tip = np.minimum(np.abs(at.y), np.abs(at.z)) + 3 * (1 - np.abs(at.x))
    return {"hero": Hero("lead", 340, 900), "score": Score(), "at": at, "weather": _weather(cube.rng),
            "side": side, "loop": np.where(side, legs.min(axis=0), 99).astype(np.float32),
            "tip": tip, "row": (at.y * 46 + at.x * 61).astype(int),
            "strokes": [], "leg": 0, "fly": 0.0, "roll": 0.0, "bob": 0.0, "burst": 9.0, "blink": np.zeros(2),
            "strobe": 9.0, "ripples": [], "murk": 0.0, "runway": 0.0, "glare": 0.0, "rise": 0.0, "flown": 999.0, "climbs": 0,
            "traffic": Walkers(cube, 4), "window": np.hypot(at.y, at.z) < 1.03,
            "left": (at.x < 0)[:, None]}


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.4) / 0.5, 0, 1))  # clear sky only when the song is wide open
    if f.discontinuity:
        q["strokes"].clear(), q["ripples"].clear()
        q.update(burst=9.0, strobe=9.0, roll=0.0, flown=999.0, climbs=0)

    def ease(name, to, up, down=None):  # in beats
        q[name] += (to - q[name]) * (1 - np.exp(-dt / s.span / (up if to > q[name] else down or up)))

    # Only a proper descent earns another burst
    q["flown"] = min(999.0, q["flown"] + dt / s.span)
    out = s.drop and q["flown"] > 120
    if out:
        q["flown"] = 0.0
        q["climbs"] += 1
    late = q["climbs"] >= 2
    act = min(3, s.opened // 32) if not s.drops else 3
    floating = 1 - s.drive
    build = float(max(ear.lift, np.clip((s.calm - 16) / 48, 0, 1)) * floating)
    landing = bool(late and s.since > 100 and storm < 0.3)
    if out or f.pad["burst"].pressed:
        q["burst"] = 0.0
        q["roll"] = np.pi if late else 0.0
    q["burst"] += dt / s.span
    burst = q["burst"]
    q["fly"] += beats * (0.05 + 0.06 * s.drive + 0.13 * storm)

    ease("murk", (1 - storm) * (0.0 if act == 0 or landing else 0.45 if act == 1 else 1.0), 6, 1.0)
    ease("runway", (1 - storm) * s.drive * (landing or act == 1), 3, 5)
    ease("glare", 0.3 * build + storm, 2.5, 3)

    # --- attitude: which way up are we? ---------------------------------------------
    scene = s.scene % 4 if storm > 0.3 else 0
    if late:
        scene = (2, 0, 3, 1)[scene]
    if scene == 2:  # a barrel roll, once every four bars
        q["roll"] += beats * TAU / 16
    else:
        q["bob"] += beats * TAU / 32  # wing to wing over eight bars, or hung on a wingtip
        goal = np.sin(q["bob"]) * (0.95 if scene == 1 else 0.55) * k["bank"]
        off = (q["roll"] - goal + np.pi) % TAU - np.pi
        q["roll"] = goal + off * np.exp(-dt / s.span / 2.5)
    roll = q["roll"] = float(q["roll"] % TAU)
    cos, sin = float(np.cos(roll)), float(np.sin(roll))
    ease("rise", 0.0 if burst < 64 or storm > 0.4 else 0.25, 6)
    # Metres above the cloud tops. At the burst they fall from the roof to the waist.
    sink = float(-0.12 + 1.3 * np.exp(-burst / 0.9) + q["rise"])
    above = g.y * cos - g.x * sin - 0.16 * g.z - sink

    lump = q["weather"][(q["row"] + int(9 * q["fly"])) % FOLD, ((g.z * 26 + q["fly"] * 150).astype(int)) % FOLD]
    puff = np.clip((lump - 0.80) * 14, 0, 1)  # torn scraps with hard sides

    # --- wing lights ------------------------------------------------------------------
    q["blink"] *= np.exp(-dt / s.span / 0.55)
    q["strobe"] += dt / s.span
    if ear.beat:
        q["blink"][ear.beats % 2] = 1.0
        if ear.beats % 8 == 0 and storm < 0.5:
            q["strobe"] = 0.0
    if f.pad["strobe"].pressed:
        q["strobe"] = 0.0
    flash = float(np.exp(-q["strobe"] / 0.35))
    wing = np.where(q["left"][:, 0], *q["blink"].astype(np.float32))
    lamp = np.clip((0.12 + 0.42 * wing - q["tip"]) * 9, 0, 1)  # a bar that snaps out and shrinks back
    reach = np.clip((0.95 - q["tip"]) * 3, 0, 1) * puff * q["murk"]  # the scraps close to a wing catch its light
    glow = (lamp * (0.15 + 1.2 * wing) + reach * wing * 0.7) * alive * (1 - 0.85 * storm)
    rgb += np.where(q["left"], c["port"], c["starboard"] * 0.8) * glow[:, None]
    tail = np.clip((-0.80 - g.z) * 14, 0, 1)
    rgb += c["vapour"] * (tail * flash * alive * (1 - storm))[:, None]

    # --- the runway: lamps streaming under us ---------------------------------------------
    if q["runway"] > 0.01:
        lamps = np.clip((0.15 - np.abs((g.z + q["fly"] * 7) % 1.0 - 0.5)) * 14, 0, 1)
        ground = np.clip((-0.80 - g.y) * 8, 0, 1) * (np.abs(g.x) > 0.8)
        rgb += c["runway"] * (ground * lamps * q["runway"] * alive * 1.2)[:, None]

    # --- inside the cloud ---------------------------------------------------------------
    if q["murk"] > 0.01:
        thick = puff * q["murk"] * k["cloud"] * alive
        breath = 0.10 + 0.10 * floating + 0.14 * ear.rumble * s.drive + 0.30 * build
        rgb += c["cloud"] * (thick * breath)[:, None]

    # --- above the weather: black air, and a few things with hard sides ------------------------
    sunny = c["sun"] * 0.6 + c["rose"] * 0.4 if late else c["sun"]
    glare = float(q["glare"] * alive)
    lift = -0.55 + 0.75 * min(1.0, glare) if storm < 0.3 else 0.75
    sx, sy = -float(lift) * sin, float(lift) * cos
    px, py = g.x - sx, g.y - sy
    gap = np.sqrt(px * px + py * py + np.square(0.9 * (g.z - 1)))
    if storm > 0.01:
        front = 0.75 + 0.85 * burst  # nothing exists yet ahead of the ring of light
        seen = np.clip((front - gap) * 12, 0, 1) * storm
        sky_side, sea_side = np.clip(above * 14, 0, 1), np.clip(-above * 14, 0, 1)
        high_wing = (g.x * sin < 0) if scene == 1 else True
        high = c["dusk"] * 1.2 if late else c["sky"]
        if scene < 2:  # sky, only where the cabin windows and the air above the horizon overlap
            rgb += high * (q["window"] * sky_side * high_wing * seen * 0.9)[:, None]
        # A kick is a gust: one sheet of cloud going by from nose to tail, under the horizon
        if ear.beat and s.drive > 0.4:
            q["ripples"] = q["ripples"][-1:] + [0.0]
        gust = np.zeros(g.n, np.float32)
        for i, gone in enumerate(q["ripples"]):
            q["ripples"][i] = gone = gone + dt / s.span
            gust = np.maximum(gust, np.clip((0.17 - np.abs(1.1 - 1.3 * gone - g.z)) * 14, 0, 1) * (1 - 0.3 * gone))
        if scene != 2:
            scraps = np.maximum(0.45 * puff * (scene != 3), gust)
            rgb += (c["rose"] if late else c["cloud"]) * (scraps * sea_side * seen * min(1.0, k["cloud"]))[:, None]
        # The horizon, a blade right through the cube
        blade = np.clip((0.085 + 0.05 * ear.thump - np.abs(above)) * 20, 0, 1) * seen
        rgb *= (1 - blade)[:, None]
        rgb += sunny * (blade * (0.8 + 0.2 * ear.thump))[:, None]
        if scene == 2:  # rolling: the wing crosses the horizon, red half and green half
            lean = g.x * cos + g.y * sin
            wingspan = np.clip((0.15 + 0.10 * ear.thump - np.abs(lean)) * 20, 0, 1) * seen
            rgb += np.where((above > 0)[:, None], c["port"], c["starboard"] * 0.85) * wingspan[:, None]
        if scene in (1, 3):  # other aircraft, red and green, crawling along the frame
            q["traffic"].move(abs(beats) / 4)
            dots = q["traffic"].light(0.24)
            rgb += np.outer(dots[:, :2].max(axis=1) * storm, c["port"])
            rgb += np.outer(dots[:, 2:].max(axis=1) * storm, c["starboard"])

    # --- the sun, over the nose ------------------------------------------------------------
    if glare > 0.01:
        size = 0.62 + 0.12 * ear.thump if storm > 0.3 else 0.25 + 1.3 * glare
        disc = np.clip((size - gap) * 12, 0, 1)
        rgb *= (1 - disc * min(1.0, 2 * glare))[:, None]
        rgb += sunny * (disc * min(1.0, 0.25 + glare))[:, None]
        if storm > 0.01 and scene == 3:  # three beams with straight sides
            beam = np.cos(3 * np.arctan2(py, px) + float(q["fly"] * 5)) > 0.80
            rgb += sunny * (beam * (gap > size + 0.12) * seen * (0.45 + 0.4 * ear.crack))[:, None]
        if burst < 5:  # the moment we come out of the top
            ring = np.clip((0.24 - np.abs(gap - 0.75 - 0.85 * burst)) * 12, 0, 1)
            rgb += (sunny * 0.75 + c["vapour"] * 0.25) * (ring * float(np.exp(-burst / 5)))[:, None]

    rgb *= (1 - (0.45 + 0.15 * floating) * h.shine * min(1.0, k["contrails"])) * s.light

    # --- the contrails ----------------------------------------------------------------------
    if h.note:
        q["strokes"] = q["strokes"][-2:] + [[0.0, q["leg"], 0.0]]
        q["leg"] = (q["leg"] + (3 if f.reverse else 1)) % 4
    body = 0.22 + 0.5 * storm  # on the ground it's a spark. Up here it leaves a trail.
    for one in q["strokes"]:
        one[0] += dt / s.span
        held = one is q["strokes"][-1] and h.on
        one[2] += 0.0 if held else dt / s.span
        fade = float(np.exp(-one[2] / (0.35 + 0.35 * storm)))
        if fade < 0.10:
            continue
        head = min(1.12, one[0] / 0.45)  # a side in under half a beat
        along = q["loop"] - one[1]
        drawn = np.clip((head - along) * 14, 0, 1) * (along > -0.02) * (along <= 1.02)
        nose = np.exp(-np.square((along - head) / 0.10)) * (head < 1.1)
        wisp = 1 - (1 - fade) * (1 - puff)  # it breaks up into cloud as it ages
        shine = (drawn * fade * wisp * (body + 0.35 * h.level * held) + nose) * k["contrails"] * alive * s.hero_light
        old = min(1.0, one[2] / 1.5)
        rgb += (c["vapour"] * (1 - 0.5 * old) + c["cloud"] * 0.2 * old) * (shine * 1.15)[:, None]
    f.light("burst", c["sun"], 0.2 + 0.8 * glare)
