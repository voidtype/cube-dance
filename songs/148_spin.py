"""A painted tin top, whipped until its colours mix. Each band of the top carries two paints in
separate stripes. Slow, you can count the stripes. Fast, they smear into one solid hoop of a third
colour (Maxwell's colour top): red and mustard make orange, cobalt and mint make turquoise.

1. The flick. In the intro one stripe hangs on a dark cube and every kick flicks it round. Friction
   stops it again, and the foot of the top wanders the floor as one hot dot.
2. The whip. The drop is a white cord that unwinds up the cube in three turns, and the hoops are
   left spinning behind its tip. Snares knock the axle and the whole top lurches, then rights itself.
3. The growl. The bass (the hero) is a cream hoop round the axle. Each note throws it to a new height
   and a louder growl makes it fatter. The painted hoops duck for it.
4. The wobble. In a breakdown the hoops fall apart into stripes and the top leans over, until one
   thin rim rolls round like a dropped coin.

The first drop is one top: upright hoops, then a coin rolling on its edge, then stripes that seem to
stand still and creep backwards. The second drop is a duel: two tops circle each other, spinning
opposite ways, and jump apart on the snare.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Spin", "artist": "Posij", "bpm": 175, "seconds": 314}
SWATCHES = {"red": "#ff1a08", "mustard": "#ff9a00", "cobalt": "#0a2cff", "mint": "#00d68a", "cream": "#ffe2b0"}
KNOBS = {"growl": Knob(1.0, 0, 1.4), "wobble": Knob(1.0, 0, 2)}
PADS = {"whip": Pad("fire", "cream"), "topple": Pad("hold", "cobalt")}
TAU = 2 * np.pi


def setup(cube):
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "speed": 0.0, "turn": 0.0, "lean": 0.1, "roll": 0.0, "knock": 0.0, "knock_v": 0.0, "whip": 9.0,
            "hoop": 0.0, "side": 1, "orbit": 0.0, "apart": 0.0, "foot": 0.0, "wag": 0.0, "duck": 0.0}


def axle(xyz, lean, roll, foot=(0.0, 0.0, 0.0)):
    """Height along a leaning axle, and the angle round it in turns, for every light."""
    p = xyz - np.asarray(foot, np.float32)
    cl, sl, cr, sr = np.cos(lean), np.sin(lean), np.cos(roll), np.sin(roll)
    n = np.array([sl * cr, cl, sl * sr], np.float32)
    u = np.array([1 + (cl - 1) * cr * cr, -sl * cr, (cl - 1) * cr * sr], np.float32)
    v = np.cross(u, n)
    return p @ n, np.arctan2(p @ v, p @ u) / TAU, p


def paint(angle, count, turn, blur, one, two):
    """Two paints in stripes. Blurred, both cover everything and the colours add up."""
    d = np.abs((angle * count - turn + 0.5) % 1.0 - 0.5)
    a = np.clip((0.19 - d) * 40, 0, 1) * (1 - blur) + 0.6 * blur
    b = np.clip((d - 0.43) * 40, 0, 1) * (1 - blur) + 0.6 * blur
    return a[:, None] * one + b[:, None] * two


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(whip=9.0, knock=0.0, knock_v=0.0, speed=0.0)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    # --- the physics of a top ---------------------------------------------------
    raging = s.storm > 0.6
    calm = min(1.0, s.calm / 24)
    if s.drop or f.pad["whip"].pressed:
        st["whip"], st["speed"] = 0.0, 3.0
    st["whip"] = min(99.0, st["whip"] + beats / 2)
    if ear.beat and not raging:
        st["speed"] = min(0.62, st["speed"] + 0.5)
    ease("speed", 3.0 if raging else 0.07 * alive, 2.0 if raging else 5.0 if s.drops and s.calm < 24 else 1.3)
    if ear.snap:
        st["knock_v"] += 0.9 * st["side"]
        st["side"] = -st["side"]
    st["knock_v"] += (-9 * st["knock"] - 2.2 * st["knock_v"]) * min(beats, 0.2)
    st["knock"] += st["knock_v"] * min(beats, 0.2)
    st["turn"] += way * beats * st["speed"]
    st["wag"] -= way * beats * 0.12
    blur = float(np.clip((st["speed"] - 0.65) / 1.2, 0, 1))
    duel = raging and s.drops >= 2 and s.scene % 3 != 2
    scene = s.scene % 3
    coin = raging and not duel and scene == 1
    still = raging and not duel and scene == 2
    lean = 0.75 if coin else 0.16 if raging else 0.12 + 0.75 * calm
    ease("lean", max(lean, 1.1 * f.pad["topple"].held), 1.5)
    st["roll"] += way * beats * TAU * (1 / 4 if coin else 1 / 8 if raging else 1 / 16)
    tilt = st["lean"] * f.knob["wobble"] + 0.5 * st["knock"]
    ease("duck", float(h.on), 0.15)
    world = 1 - 0.5 * st["duck"]

    along, angle, _ = axle(xyz, tilt, st["roll"])
    # The whip's tip: three turns from the floor to the top, over two beats
    climb = (g.up * 3 - g.around) % 1.0  # how far off the cord each light is
    tip = st["whip"] * 1.25
    made = np.clip((tip - g.up) * 12, 0, 1) if tip < 1.3 else 1.0

    # --- the painted top -----------------------------------------------------------
    red, mustard, cobalt, mint, cream = (c[k] for k in ("red", "mustard", "cobalt", "mint", "cream"))
    if duel:
        st["orbit"] += way * beats / 16
        ease("apart", 0.0, 1.0)
        if ear.snap:
            st["apart"] = 0.35
        for k, (one, two) in enumerate(((red, mustard), (cobalt, mint))):
            a = TAU * (st["orbit"] + k / 2)
            r = 0.72 + st["apart"]
            foot = (r * np.cos(a), -1.45, r * np.sin(a))
            high, ang, p = axle(xyz, 0.22 + 0.4 * abs(st["knock"]), a * 3 + k * np.pi, foot)
            wide = np.sqrt(np.maximum((p * p).sum(1) - high * high, 0))
            body = inside(wide - (0.16 + 0.42 * high)) * np.clip(high * 9, 0, 1)
            # turned rings cut into the tin, spinning opposite ways
            rings = ((high * 1.6 + 0.2) % 1.0 < 0.72)
            colour = paint(ang, 3, (1 - 2 * k) * st["wag"] * 5, 0.45 if scene else 0.8, one, two)
            rgb += colour * (body * rings * made * world)[:, None]
    elif still:
        # Wagon wheel: the hoops freeze into stripes that creep backwards, each half its own way
        top = along > 0
        lit = np.abs(np.abs(along) - 0.95) < 0.5
        both = np.where(top[:, None], paint(angle, 4, st["wag"] * 2, 0, red, mustard),
                        paint(angle, 4, -st["wag"] * 2, 0, cobalt, mint))
        rgb += both * (lit * world * made)[:, None]
    elif coin:
        for mid, half, one, two in ((0.0, 0.22, red, mustard), (0.55, 0.08, cobalt, mint), (-0.55, 0.08, cobalt, mint)):
            rgb += paint(angle, 3, st["turn"], blur, one, two) * (inside(np.abs(along - mid) - half) * made * world)[:, None]
    elif raging:
        for mid, half, one, two, n in ((0.86, 0.24, red, mustard, 3), (0.0, 0.17, cobalt, mint, 4), (-0.86, 0.24, red, mustard, 3)):
            rgb += paint(angle, n, st["turn"], blur, one, two) * (inside(np.abs(along - mid) - half) * made * world)[:, None]
    else:
        # One stripe on a dark top, then a second paint, and in a breakdown the leaning rim
        stage = min(3, s.opened // 32)
        d = np.abs((angle - st["turn"] / 2 + 0.5) % 1.0 - 0.5)
        stripe = np.clip((0.045 + 0.05 * blur - d) * 60, 0, 1) * (1 - 0.75 * calm)
        rgb += (stripe * alive)[:, None] * red
        if stage:
            d2 = np.abs((angle - st["turn"] / 2) % 1.0 - 0.5)
            rgb += (np.clip((0.02 * stage - d2) * 60, 0, 1) * (1 - calm) * alive)[:, None] * mustard
        rim = inside(np.abs(along) - (0.07 + 0.09 * calm)) * max(calm, 0.4 * (stage > 1)) * alive
        rgb += paint(angle, 5, st["turn"], blur, cobalt, mint) * rim[:, None]
        # the foot, a hot dot wandering the floor
        st["foot"] += way * beats / 12
        a = TAU * st["foot"]
        reach = 1.3 / max(abs(np.cos(a)), abs(np.sin(a)))
        spot = np.array([reach * np.cos(a), -1.3, reach * np.sin(a)], np.float32)
        dot = np.clip(1.6 - np.sqrt(np.square(xyz - spot).sum(1)) / (0.22 + 0.14 * ear.thump), 0, 1)
        rgb += (dot * alive)[:, None] * mustard
    rgb *= s.light

    # --- the growl: a cream hoop thrown up and down the axle -----------------------------
    if h.note:
        st["hoop"] = (0.25 + 0.9 * h.pitch) * (1 if st["hoop"] <= 0 else -1)
    if raging and not s.drop:
        gap = np.abs(along - st["hoop"])
        half = 0.03 + 0.10 * h.level
        hoop = inside(gap - half) * h.level * made
        rgb *= (1 - inside(gap - half - 0.12) * h.shine)[:, None]  # a dark groove either side
        rgb += (hoop * s.hero_light * f.knob["growl"])[:, None] * cream
    # The cord itself, on top of everything
    if tip < 1.35:
        near = np.minimum(climb, 1 - climb)
        cord = np.clip((0.09 - near) * 30, 0, 1) * (g.up < tip) * np.clip(1 - (tip - g.up) * 1.6, 0, 1)
        rgb += cord[:, None] * (0.4 + 0.6 * cream)
