"""A window seat, and the cube is the aircraft: red wingtip on the left, green on the right.

It starts on the ground at night: wing lights, then runway lamps streaming past, then torn scraps of
cloud lit by the wings. Then it climbs. Hard flat layers of cloud drop past, one step a beat, and a
searchlight turns them white where it cuts them. Gold is saved for the drops, and each one is its own
event. The first breaks out of the weather: a slab of gold falls from the roof and thins into the
horizon, with blue sky only in two round cabin windows above it. The second is a sonic boom, two hard
cones of sunset one after the other from nose to tail, and then a roll. In the third two wings open
like scissors, red one way and green the other, and go gold each time they close. In the breakdown the
engines stop: a crescent moon climbs one post and fills out, while two far off aircraft crawl by.
After a chorus the moon rises on a new post every four bars, as if we circled: its corner is white,
the red wing and then the green one glow for a bar each, and one blue deck of cloud sinks past.
The hero is a pair of white contrails, one down each side, that loop the loop: a note is a stroke.
After the second drop they fly opposite ways round. The outro lands.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, cone, inside, turned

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


def _dots(q, which):
    """The brightest of some of the other aircraft at every light."""
    x, y, z = q["cols"]
    near = np.full(len(x), 9, np.float32)
    for a, b, c in q["traffic"].at[which].astype(np.float32):
        near = np.minimum(near, np.square(x - a) + np.square(y - b) + np.square(z - c))
    return np.clip(1.6 - near * 28, 0, 1)


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # The loop: up the nose, back along the roof, down the tail, forward along the belly
    side = np.abs(at.x) > 0.8
    legs = np.stack((np.where(at.z > 0.8, (at.y + 1) / 2, 9), np.where(at.y > 0.8, 1 + (1 - at.z) / 2, 9),
                     np.where(at.z < -0.8, 2 + (1 - at.y) / 2, 9), np.where(at.y < -0.8, 3 + (at.z + 1) / 2, 9)))
    # How far along its edge from the middle of a wing's four sides, where the wing light blooms from
    tip = np.minimum(np.abs(at.y), np.abs(at.z)) + 3 * (1 - np.abs(at.x))
    loop = np.where(side, legs.min(axis=0), 99).astype(np.float32)
    return {"xyz": cube.xyz.astype(np.float32), "cols": cube.xyz.T.astype(np.float32).copy(), "mirror": np.where(side & (at.x > 0), 4 - loop, loop),
            "chevron": (1 - at.z + 1.5 * (np.hypot(at.x, at.y) - 1)).astype(np.float32),
            "verse": 0.0, "step": 0.0, "climb": 0.0, "moon": 0.0, "hero": Hero("lead", 340, 900), "score": Score(), "at": at, "weather": _weather(cube.rng),
            "side": side, "loop": loop,
            "tip": tip, "row": (at.y * 46 + at.x * 61).astype(int),
            "strokes": [], "leg": 0, "fly": 0.0, "fall": 0.0, "roll": 0.0, "bob": 0.0, "burst": 99.0, "blink": np.zeros(2),
            "strobe": 9.0, "zap": 0.0, "ripples": [], "murk": 0.0, "runway": 0.0, "glare": 0.0, "rise": 0.0, "flown": 999.0, "climbs": 0,
            "traffic": Walkers(cube, 4), "window": np.hypot(at.y, at.z) < 0.98,
            "left": (at.x < 0)[:, None]}


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span * (0 if f.freeze else -1 if f.reverse else 1)
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.57) / 0.28, 0, 1))  # clear sky only when the song is wide open
    if f.discontinuity:
        q["strokes"].clear(), q["ripples"].clear()
        q.update(burst=99.0, strobe=9.0, roll=0.0, flown=999.0, climbs=0, verse=0.0, moon=0.0)

    def ease(name, to, up, down=None):  # in beats
        q[name] += (to - q[name]) * (1 - np.exp(-dt / s.span / (up if to > q[name] else down or up)))

    # Only a proper descent earns another burst
    q["flown"] = min(999.0, q["flown"] + dt / s.span)
    out = s.drop and q["flown"] > 120
    if out:
        q["flown"] = 0.0
        q["climbs"] += 1
    late = q["climbs"] >= 2
    floating = 1 - s.drive
    landing = bool(late and s.since > 28 and storm < 0.3 and s.togo > 90)
    # How far into a climb we are. After a chorus it picks up in the layers, not back on the ground.
    q["verse"] = 128.0 if storm > 0.5 else q["verse"] + dt / s.span
    act = int(q["verse"] // 32)
    if s.togo < 33:
        act = max(act, 6)
    if out or f.pad["burst"].pressed:
        q.update(burst=0.0, climb=0.0, moon=0.0, murk=0.0)
        q["roll"] = np.pi if late else 0.0
    q["burst"] += dt / s.span
    burst = q["burst"]
    storm = max(storm, float(np.clip((8 - burst) / 2, 0, 1)))
    kind = max(0, q["climbs"] - 1) % 3  # breakout, sonic boom, crossed wings
    if burst < 8:
        storm = max(storm, float(np.exp(-burst / 4)))
    q["fly"] += beats * (0.05 + 0.06 * s.drive + 0.13 * storm)

    ease("murk", (1 - storm) * (act in (1, 2, 3)) * (0.45 if act == 1 else 1.0), 6, 1.0)
    ease("runway", (1 - storm) * (1.0 if landing else s.drive * (act == 1)), 3, 5)
    ease("climb", (1 - storm) * s.drive * (act >= 4 and not landing), 4, 1.0)
    ease("moon", (1 - storm) * floating * (s.calm > 3 and not landing), 5, 1.0)
    ease("glare", storm, 0.3 if burst < 4 else 2.5, 2)

    # --- attitude: which way up are we? ---------------------------------------------
    scene = s.scene % 4 if storm > 0.3 else 0
    if late:
        scene = (2, 0, 3, 1)[scene]
    wings = kind == 2 and burst < 32 and storm > 0.3
    if wings:
        scene = 4
    if scene == 4:  # the pair of wings leans over one diagonal
        q["roll"] = np.pi / 4 + burst * TAU / 128
    elif scene == 2:  # a barrel roll, once every four bars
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
            q.update(strobe=0.0, zap=0.0)
    if f.pad["strobe"].pressed:
        q.update(strobe=0.0, zap=1.0)  # the pad shows above the weather too
    flash = float(np.exp(-q["strobe"] / 0.35))
    wing = np.where(q["left"][:, 0], *q["blink"].astype(np.float32))
    lamp = np.clip((0.12 + 0.42 * wing - q["tip"]) * 9, 0, 1)  # a bar that snaps out and shrinks back
    reach = np.clip((0.95 - q["tip"]) * 3, 0, 1) * puff * q["murk"]  # the scraps close to a wing catch its light
    glow = (lamp * (0.15 + 1.2 * wing) + reach * wing * 0.7) * alive * (1 - 0.85 * storm) * (1 - 0.7 * q["moon"])
    rgb += np.where(q["left"], c["port"], c["starboard"] * 0.8) * glow[:, None]
    tail = np.clip((-0.80 - g.z) * 14, 0, 1)
    rgb += c["vapour"] * (tail * flash * alive * max(1 - storm, q["zap"]))[:, None]

    # --- the runway: lamps streaming under us ---------------------------------------------
    if q["runway"] > 0.01:
        lamps = np.clip((0.15 - np.abs((g.z + q["fly"] * 7) % 1.0 - 0.5)) * 14, 0, 1)
        ground = np.clip((-0.80 - g.y) * 8, 0, 1) * (np.abs(g.x) > 0.8)
        rgb += c["runway"] * (ground * lamps * q["runway"] * (min(1.0, 8 * f.energy) if landing else alive) * 1.2)[:, None]

    # --- inside the cloud ---------------------------------------------------------------
    if q["murk"] > 0.01:
        thick = np.clip((lump - 0.86) * 40, 0, 1) * q["murk"] * k["cloud"] * alive
        breath = 0.24 + 0.22 * ear.rumble * s.drive
        rgb += c["cloud"] * (thick * breath)[:, None]

    # --- the climb: flat layers of cloud drop past us, a step for each beat ------------------------
    if ear.beat:
        q["step"] += 1.0
    q["fall"] += (q["step"] - q["fall"]) * (1 - np.exp(-dt / s.span / 0.22))
    if q["climb"] > 0.01:
        steep = act >= 6
        level = g.y * cos - g.x * sin + (0.45 if steep else 0.2) * g.z
        gone = (level + q["fall"] * (0.5 if steep else 0.25)) % (1.0 if steep else 1.5)
        layer = np.clip((0.15 + 0.06 * ear.thump - np.abs(gone - 0.5)) * 24, 0, 1) * q["climb"] * alive
        tone = c["cloud"] * 0.35 + c["dusk"] * 0.7 if q["climbs"] else c["cloud"] * 0.75
        rgb += tone * (layer * min(1.0, k["cloud"]) * (0.6 + 0.12 * min(3, act - 4)))[:, None]
        if steep:  # the searchlight, seen only in the cloud it cuts and on its own hard rim
            swing = float(np.sin(q["fly"] * 5))
            lit = cone(turned(q["xyz"], 0.7 * swing, np.pi / 2 - 0.25, 0.0, (0.0, -0.5, -2.2)), 0.42)
            beam = inside(lit) * q["climb"] * alive
            rgb *= (1 - beam * (layer > 0.3))[:, None]
            rgb += c["vapour"] * (beam * (0.75 * layer + 0.05))[:, None]

    # --- the breakdown: engines off, a moon coming up one post -------------------------------------
    if q["moon"] > 0.01:
        up, px, pz, low = float(np.clip(s.calm / 44, 0, 1)), 1.15, 1.15, -0.9
        if q["climbs"]:  # circling: each moonrise is on the next post round
            turn = int(s.calm // 16)
            up, low = float(s.calm % 16) / 16, -0.5
            px, pz = ((1.15, 1.15), (-1.15, 1.15), (-1.15, -1.15), (1.15, -1.15))[turn % 4]
            # One flat deck of blue cloud, sinking a step every other beat
            deck = 1.2 - 2.4 * ((q["step"] // 2) % 8) / 7
            sheet = np.clip((0.22 - np.abs(g.y + 0.22 * g.z - deck)) * 24, 0, 1)
            rgb *= (1 - sheet * q["moon"])[:, None]
            rgb += (c["sky"] * 0.75 + c["cloud"] * 0.15) * (sheet * q["moon"] * alive)[:, None]
            # Red wing for a bar, then green for a bar, as long solid bars
            hand = (g.x < -0.8) if (q["step"] // 4) % 2 == 0 else (g.x > 0.8)
            bar = np.clip((0.62 - q["tip"]) * 14, 0, 1) * hand * (1 - sheet) * q["moon"] * alive
            rgb += np.where(q["left"], c["port"], c["starboard"] * 0.8) * (bar * 0.85)[:, None]
        at_ = np.array((px, low + (0.9 - low) * up, pz), np.float32)
        full = ball(q["xyz"] - at_, 0.95)
        bite = ball(q["xyz"] - at_ - np.array((-0.35 * px, 0.75 + 1.4 * up, -0.35 * pz), np.float32), 0.95)
        moon = inside(np.maximum(full, -bite)) * q["moon"]
        rgb *= (1 - moon)[:, None]
        rgb += (c["vapour"] * 0.85 + c["cloud"] * 0.3) * (moon * alive)[:, None]
        q["traffic"].move(abs(beats) / 8)
        rgb += c["port"] * (_dots(q, slice(0, 1)) * q["moon"])[:, None]
        rgb += c["starboard"] * (_dots(q, slice(2, 3)) * q["moon"])[:, None]

    # --- above the weather: black air, and a few things with hard sides ------------------------
    sunny = c["sun"] * 0.6 + c["rose"] * 0.4 if late else c["sun"]
    glare = float(q["glare"] * alive)
    lift = 0.75
    sx, sy = -float(lift) * sin, float(lift) * cos
    px, py = g.x - sx, g.y - sy
    gap = np.sqrt(px * px + py * py + np.square(0.9 * (g.z - 1))) if storm > 0.01 or glare > 0.01 else g.z
    if storm > 0.01:
        front = 0.75 + 0.85 * burst  # nothing exists yet ahead of the ring of light
        seen = np.clip((front - gap) * 12, 0, 1) * storm
        sky_side, sea_side = np.clip(above * 14, 0, 1), np.clip(-above * 14, 0, 1)
        high_wing = (g.x * sin < 0) if scene == 1 else True
        high = c["dusk"] * 1.2 if late else c["sky"]
        if scene < 2:  # sky, only where the cabin windows and the air above the horizon overlap
            rgb += high * (q["window"] * sky_side * high_wing * seen * 0.9)[:, None]
        # A kick is a gust: one sheet of cloud going by from nose to tail, under the horizon
        if ear.beat and s.drive > 0.4 and burst > 3.5:
            q["ripples"] = q["ripples"][-1:] + [0.0]
        gust = np.zeros(g.n, np.float32)
        for i, gone in enumerate(q["ripples"]):
            q["ripples"][i] = gone = gone + dt / s.span
            gust = np.maximum(gust, np.clip((0.13 - np.abs(1.1 - 1.3 * gone - g.z)) * 14, 0, 1) * (1 - 0.3 * gone))
        if scene not in (2, 4):
            scraps = np.maximum(0.55 * np.clip((lump - 0.87) * 40, 0, 1) * (scene != 3), gust)
            rgb += (c["rose"] if late else c["cloud"]) * (scraps * sea_side * seen * min(1.0, k["cloud"]))[:, None]
        # The horizon, a blade right through the cube
        hot = float(np.exp(-burst / 1.5))
        white = sunny * (1 - 0.45 * hot) + c["vapour"] * 0.45 * hot
        if scene == 4:  # two wings on one hinge: they close on the first beat of every other bar
            clap = burst % 8
            half = float(np.pi / 2 * np.sin(np.pi * clap / 8) ** 2) / 2
            thick = 0.36 + 0.08 * ear.thump + (0.6 if burst < 8 else 0.35) * float(np.exp(-clap / 1.2))
            red = inside(np.abs(g.y * np.cos(roll + half) - g.x * np.sin(roll + half)) - thick, 0.025)
            green = inside(np.abs(g.y * np.cos(roll - half) - g.x * np.sin(roll - half)) - thick, 0.025)
            both = red * green
            if half > 0.05:  # sunset, seen only in the gap on one side of the hinge
                over = (g.y * np.cos(roll + half) - g.x * np.sin(roll + half)) < 0
                under = (g.y * np.cos(roll - half) - g.x * np.sin(roll - half)) > 0
                rgb += high * ((over & under) * storm)[:, None]
            rgb *= (1 - np.maximum(red, green) * storm)[:, None]
            rgb += (c["port"] * (red - both)[:, None] + c["starboard"] * 0.85 * (green - both)[:, None]) * storm
            rgb += white * (both * storm)[:, None]
        else:
            # Breaking out, the cloud top is a thick slab of gold that thins as it falls
            slab_ = 0.085 + (0.09 if burst < 16 else 0.05) * ear.thump
            slab_ += 0.82 * float(np.exp(-burst / 1.1)) if kind == 0 else 0.0
            blade = np.clip((slab_ - np.abs(above)) * 20, 0, 1) * (seen if kind or burst > 4 else storm)
            rgb *= (1 - blade)[:, None]
            rgb += white * (blade * (0.8 + 0.2 * max(hot, ear.thump)))[:, None]
        if scene == 2:  # rolling: the wing crosses the horizon, red half and green half
            lean = g.x * cos + g.y * sin
            # One wedge of sky, between the horizon and the wing
            rgb += high * ((above > 0.2) * (lean > 0.45) * seen * 0.9)[:, None]
            wingspan = np.clip((0.15 + 0.10 * ear.thump - np.abs(lean)) * 20, 0, 1) * seen
            rgb += np.where((above > 0)[:, None], c["port"], c["starboard"] * 0.85) * wingspan[:, None]
        if scene in (1, 3):  # other aircraft, red and green, crawling along the frame
            q["traffic"].move(abs(beats) / 4)
            rgb += c["port"] * (_dots(q, slice(0, 2)) * storm)[:, None]
            rgb += c["starboard"] * (_dots(q, slice(2, 4)) * storm)[:, None]

    # --- the sun, over the nose ------------------------------------------------------------
    if glare > 0.01 and scene != 4:
        size = 0.62 + 0.12 * ear.thump if storm > 0.3 else 0.25 + 1.3 * glare
        disc = np.clip((size - gap) * 12, 0, 1)
        rgb *= (1 - disc * min(1.0, 2 * glare))[:, None]
        rgb += sunny * (disc * min(1.0, 0.25 + glare))[:, None]
        if storm > 0.01 and scene == 3:  # three beams with straight sides
            beam = np.cos(3 * np.arctan2(py, px) + float(q["fly"] * 5)) > 0.80
            rgb += sunny * (beam * (gap > size + 0.12) * seen * (0.45 + 0.4 * ear.crack))[:, None]
        if burst < 5 and kind == 0:  # the moment we come out of the top
            ring = np.clip((0.24 - np.abs(gap - 0.75 - 0.85 * burst)) * 12, 0, 1)
            rgb += (sunny * 0.75 + c["vapour"] * 0.25) * (ring * float(np.exp(-burst / 5)))[:, None]

    if kind == 1 and burst % 8 < 5 and burst < 16:  # a sonic boom is always two, and they come round once more
        for late_by, tint in ((0.0, sunny * 0.7 + c["vapour"] * 0.3), (2.0, c["rose"])):
            if burst % 8 >= late_by:
                front = 1.0 + 1.35 * (burst % 8 - late_by)
                shock = np.clip((front - q["chevron"]) * 14, 0, 1) * np.clip((q["chevron"] - front + 1.0) * 14, 0, 1)
                rgb *= (1 - shock)[:, None]
                rgb += tint * shock[:, None]

    if q["zap"] and flash > 0.02:  # the strobe pad cuts through whatever the chorus has drawn on the tail
        rgb *= (1 - tail * flash)[:, None]
        rgb += c["vapour"] * (tail * flash * alive)[:, None]

    bold = 1 - float(np.exp(-burst / 2))  # the first beats of a drop dim for nobody
    rgb *= (1 - (0.45 + 0.15 * floating) * h.shine * bold * min(1.0, k["contrails"])) * s.light

    # --- the contrails ----------------------------------------------------------------------
    if h.note:
        q["strokes"] = q["strokes"][-2:] + [[0.0, q["leg"], 0.0]]
        q["leg"] = (q["leg"] + (3 if f.reverse else 1)) % 4
    hush = s.hero_light * (min(1.0, 1.5 * s.light) if s.calm < 10 else 1.0)  # no light at all just before a drop
    loop = q["mirror"] if late else q["loop"]
    body = 0.22 + 0.5 * storm  # on the ground it's a spark. Up here it leaves a trail.
    for one in q["strokes"]:
        one[0] += dt / s.span
        held = one is q["strokes"][-1] and h.on
        one[2] += 0.0 if held else dt / s.span
        fade = float(np.exp(-one[2] / (0.35 + 0.35 * storm)))
        if fade < 0.10:
            continue
        head = min(1.12, one[0] / 0.45)  # a side in under half a beat
        along = loop - one[1]
        drawn = np.clip((head - along) * 14, 0, 1) * (along > -0.02) * (along <= 1.02)
        nose = np.exp(-np.square((along - head) / 0.10)) * (head < 1.1)
        wisp = 1 - (1 - fade) * (1 - puff)  # it breaks up into cloud as it ages
        shine = (drawn * fade * wisp * (body + 0.35 * h.level * held) + nose) * k["contrails"] * alive * hush
        old = min(1.0, one[2] / 1.5)
        rgb += (c["vapour"] * (1 - 0.5 * old) + c["cloud"] * 0.2 * old) * (shine * 1.15)[:, None]
    f.light("burst", c["sun"], 0.2 + 0.8 * glare)
