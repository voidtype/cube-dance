"""A painted tin top, whipped until its colours mix. Each band of the top carries two paints in
separate stripes. Slow, you can count the stripes. Fast, they smear into one solid hoop of a third
colour (Maxwell's colour top): red and mustard make orange, cobalt and mint make turquoise.

1. The flick. In the intro one stripe hangs on a dark cube and every kick flicks it round. Friction
   stops it again, and the foot of the top wanders the floor as one hot dot.
2. The whip. The first drop slaps two hard blades of red and mustard across opposite corners, and
   on the next beat cobalt and mint take the other two. Then a white cord unwinds up the cube in
   three turns and leaves the hoops spinning behind its tip. Snares knock the axle and the whole top lurches, then rights itself.
3. The growl. The bass (the hero) is a cream hoop round the axle. Each note throws it to a new height
   and a louder growl makes it fatter. The painted hoops duck for it.
4. The wobble. In a breakdown the hoops fall apart into stripes and the top leans over, until one
   thin rim rolls round like a dropped coin: the longer it lasts the flatter it lies and the faster
   the cream spark at its low point races round, dragging a mint tail.

The first drop is one top: upright hoops, a coin on its edge, stripes that stand still and creep
backwards, then a gyroscope, two rings that flare cream where they cross. The second time round the
hoops climb the axle beat by beat and a second coin rolls against the first. The second drop is a
duel: two fat tops, one red and one cobalt, collide with cream where they overlap, are thrown to
opposite corners on the next beat, and circle each other spinning opposite ways.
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
            "hoop": 0.0, "side": 1, "orbit": 0.0, "apart": 0.0, "foot": 0.0, "wag": 0.0, "duck": 0.0,
            "raging": False, "step": 0.0, "hush": False, "skipped": 0, "seen": 0, "calm": 0.0}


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


def tin(angle, count, turn, one, two):
    """Solid tin in one paint with hard stripes of another."""
    return np.where(((angle * count - turn) % 1.0 < 0.3)[:, None], two, one)


def spinning_top(xyz, a, reach, base, spread, lean, roll):
    """A solid top standing on its point, `reach` metres out from the middle in direction `a`."""
    high, ang, p = axle(xyz, lean, roll, (reach * np.cos(a), -1.45, reach * np.sin(a)))
    wide = np.sqrt(np.maximum((p * p).sum(1) - high * high, 0))
    return high, ang, inside(wide - (base + spread * high)) * np.clip(high * 9, 0, 1)


def slap(st, g, xyz, second, c):
    """The first two beats of a drop, before the cord has gone past."""
    late = st["whip"] >= 0.35  # the second beat
    out = np.zeros((len(xyz), 3), np.float32)
    if not second:
        # Two blades on opposite corners, a quarter turn on and in the other paints on beat two
        d = (g.around * 2 + 0.14 * (g.up - 0.5) - 0.25 - 0.5 * late + 0.5) % 1.0 - 0.5
        half = (g.around + 0.07 * (g.up - 0.5) - 0.25 * late) % 1.0 < 0.5
        one, two = (c["cobalt"], c["mint"]) if late else (c["red"], c["mustard"])
        out += np.where(half[:, None], one, two) * (np.abs(d) < 0.23)[:, None]
        out[(np.abs(d) < 0.23) & (d > 0.17)] = c["cream"]
        return out
    # Two fat tops collide, then stand thrown apart in opposite corners
    a = np.pi / 4
    shape = (1.45, 0.2, 0.45) if late else (0.95, 0.3, 0.69)
    left, right = (spinning_top(xyz, a + k * np.pi, *shape, 0.0, 0.0)[2] for k in (0, 1))
    out += left[:, None] * c["red"] + right[:, None] * c["cobalt"]
    out[(left > 0.5) & (right > 0.5)] = c["cream"]
    return out


def render(f, rgb):
    st, c, g, h = f.state, f.colour, f.state["at"], f.state["hero"]
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(whip=9.0, knock=0.0, knock_v=0.0, speed=0.0, hush=False, skipped=0, seen=0, calm=0.0)

    def ease(name, to, length):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / length))

    # --- the physics of a top ---------------------------------------------------
    # A kick that comes back while the deck says the build isn't over only flicks the top
    song = f.track if f.track and f.track.phrase else None
    building = bool(song and song.phrase.kind != "chorus")
    if s.drops < st["seen"] and st["hush"]:  # the score took that drop back, so don't skip it twice
        st["hush"], st["skipped"] = False, max(0, st["skipped"] - 1)
    st["seen"] = s.drops
    if s.drop:
        st["hush"] = building and s.togo > 1
        st["skipped"] += st["hush"]
        if st["hush"]:
            st["speed"] = max(st["speed"], 1.0)
    st["hush"] = st["hush"] and building and (s.since < 20 or s.storm > 0.5)
    hush, drops = st["hush"], max(0, s.drops - st["skipped"])
    st["raging"] = raging = not hush and s.storm > (0.3 if st["raging"] else 0.6)  # a fill doesn't stop the top
    st["calm"] = st["calm"] + beats if not raging and (s.calm > 0 or hush and st["calm"] > 0) else 0.0
    calm = min(1.0, st["calm"] / 24)
    settle = min(1.0, max(0.0, st["calm"] - 24) / 80) if drops else 0.0  # a dropped coin going flat
    if s.drop and not hush or f.pad["whip"].pressed:
        st["whip"], st["speed"] = -0.15, 3.0
    st["whip"] = min(99.0, st["whip"] + beats / 2)
    if ear.beat and not raging:
        st["speed"] = min(0.62, st["speed"] + 0.5)
    ease("speed", 3.0 if raging else 0.07 * alive, 2.0 if raging else 5.0 if drops and st["calm"] < 24 else 1.3)
    if ear.snap:
        st["knock_v"] += 0.9 * st["side"]
        st["side"] = -st["side"]
    st["knock_v"] += (-9 * st["knock"] - 2.2 * st["knock_v"]) * min(beats, 0.2)
    st["knock"] += st["knock_v"] * min(beats, 0.2)
    st["turn"] += way * beats * st["speed"]
    st["wag"] -= way * beats * 0.12
    blur = float(np.clip((st["speed"] - 0.65) / 1.2, 0, 1))
    second = drops >= 2
    acts = ("duel", "gyro", "still", "duel", "coin") if second else ("hoops", "coin", "still", "gyro")
    act = acts[s.scene % len(acts)] if raging else ""
    again = s.scene >= len(acts)  # the second time round each act grows
    coin = act == "coin"
    lean = 0.75 if coin else 0.16 if raging else 0.12 + 0.75 * calm - 0.6 * settle
    ease("lean", max(lean, 1.1 * f.pad["topple"].held), 1.5)
    st["roll"] += way * beats * TAU * (1 / 4 if coin else 1 / 8 if raging else 1 / 16 + settle / 4)
    tilt = st["lean"] * f.knob["wobble"] + 0.5 * st["knock"]
    ease("duck", float(h.on), 0.15)
    world = 1 - 0.5 * st["duck"]

    along, angle, _ = axle(xyz, tilt, st["roll"])
    # The whip's tip: three turns from the floor to the top, over two beats
    climb = (g.up * 3 - g.around) % 1.0  # how far off the cord each light is
    tip = st["whip"] * 1.25
    made = (g.up < tip).astype(np.float32) if tip < 1.3 else 1.0

    # --- the painted top -----------------------------------------------------------
    red, mustard, cobalt, mint, cream = (c[k] for k in ("red", "mustard", "cobalt", "mint", "cream"))
    if act == "duel":
        st["orbit"] += way * beats / (8 if again else 16)
        ease("apart", 0.0, 1.0)
        if ear.snap:
            st["apart"] = 0.35
        bodies = []
        for k, (one, two) in enumerate(((red, mustard), (cobalt, mint))):
            a = TAU * (st["orbit"] + k / 2)
            high, ang, body = spinning_top(xyz, a, 0.72 + st["apart"], 0.3, 0.66 if again else 0.56,
                                           0.22 + 0.4 * abs(st["knock"]), a * 3 + k * np.pi)
            # turned rings cut into the tin, spinning opposite ways
            body = body * ((high * 1.6 + 0.2 - (1 - 2 * k) * st["wag"] * 2 * again) % 1.0 < 0.72)
            rgb += tin(ang + 0.12 * high, 3, (1 - 2 * k) * st["wag"] * 5, one, two) * body[:, None]
            bodies.append(body)
        rgb[(bodies[0] > 0.5) & (bodies[1] > 0.5)] = cream  # tin on tin
    elif act == "still":
        # Wagon wheel: the hoops freeze into stripes that creep backwards, each half its own way
        lit = np.abs(np.abs(along) - 0.95) < 0.5
        rgb += np.where((along > 0)[:, None], paint(angle, 4, st["wag"] * 2, 0, red, mustard),
                        paint(angle, 4, -st["wag"] * 2, 0, cobalt, mint)) * lit[:, None]
    elif act == "gyro":
        # Two fat rings at right angles: one lies, one stands and swings from one pair of opposite
        # posts to the other, resting on each. Cream where they cross
        swing = st["roll"] / (TAU / 4)
        rest = np.clip((swing % 1.0 - 0.75) / 0.25, 0, 1)
        facing = (np.floor(swing) + 0.5 + rest * rest * (3 - 2 * rest)) * TAU / 4
        over, turned, _ = axle(xyz, np.pi / 2 + 0.3 * st["knock"], facing)
        flat, stand = inside(np.abs(along) - 0.26), inside(np.abs(over) - 0.3)
        rgb += tin(angle, 4, st["wag"] * 5, mint, cobalt) * flat[:, None]
        rgb += tin(turned, 4, -st["wag"] * 5, red, mustard) * stand[:, None]
        rgb[(flat > 0.5) & (stand > 0.5)] = cream
    elif coin:
        for mid, half, one, two in ((0.0, 0.22, red, mustard), (0.55, 0.08, cobalt, mint), (-0.55, 0.08, cobalt, mint)):
            if mid == 0 or not (again or second):
                rgb += paint(angle, 3, st["turn"], blur, one, two) * inside(np.abs(along - mid) - half)[:, None]
        if again or second:  # another coin rolls the other way
            over, turned, _ = axle(xyz, tilt, -st["roll"])
            other = inside(np.abs(over) - 0.2)
            rgb += paint(turned, 3, -st["turn"], blur, cobalt, mint) * other[:, None]
            rgb[(other > 0.5) & (np.abs(along) < 0.22)] = cream
    elif act:
        # Three hoops. The second time round they climb the axle, a step on every beat
        if ear.beat:
            st["step"] = (st["step"] + 0.215) % 2.58 if again else 0.0
        for mid, half, one, two, n in ((0.86, 0.24, red, mustard, 3), (0.0, 0.17, cobalt, mint, 4), (-0.86, 0.24, red, mustard, 3)):
            mid = (mid + st["step"] + 1.29) % 2.58 - 1.29
            rgb += paint(angle, n, st["turn"], blur, one, two) * inside(np.abs(along - mid) - half)[:, None]
    else:
        # One stripe on a dark top, then a second paint, and in a breakdown the leaning rim
        stage = min(3, s.opened // 32)
        d = np.abs((angle - st["turn"] / 2 + 0.5) % 1.0 - 0.5)
        stripe = np.clip((0.045 + 0.05 * blur - d) * 60, 0, 1) * (1 - 0.75 * calm * (drops > 0))
        rgb += (stripe * alive)[:, None] * red
        if stage:
            d2 = np.abs((angle - st["turn"] / 2) % 1.0 - 0.5)
            rgb += (np.clip((0.02 * stage - d2) * 60, 0, 1) * (1 - calm) * alive)[:, None] * mustard
        rim = inside(np.abs(along) - (0.07 + 0.11 * calm)) * max(calm, 0.7 * (stage > 1)) * alive
        rgb += (tin(angle, 4, st["turn"], cobalt, mint) if drops else paint(angle, 5, st["turn"], blur, cobalt, mint)) * rim[:, None]
        if drops:
            # The coin comes down on one whole post and leans on the top half of the one across from it
            on = int(st["roll"] / (TAU / 4) % 4)
            prop = min(1.0, st["calm"] / 6) * alive
            rgb[g.post & (g.quarter == on)] = prop * mustard
            rgb[g.post & (g.quarter == (on + 2) % 4) & (g.up > 0.5)] = prop * cobalt
            # and the spark where the rolling rim touches down
            behind = (st["roll"] / TAU - g.around) % 1.0
            edge = inside(np.abs(along) - 0.16) * calm * alive
            rgb += (edge * (behind < 0.22))[:, None] * mint
            rgb += (edge * (behind > 0.93))[:, None] * cream
        # the foot, a hot dot wandering the floor
        st["foot"] += way * beats / 12
        a = TAU * st["foot"]
        reach = 1.3 / max(abs(np.cos(a)), abs(np.sin(a)))
        spot = np.array([reach * np.cos(a), -1.3, reach * np.sin(a)], np.float32)
        dot = np.clip(1.6 - np.sqrt(np.square(xyz - spot).sum(1)) / (0.22 + 0.14 * ear.thump), 0, 1)
        rgb += (dot * alive)[:, None] * mustard
    if f.pad["topple"].held:  # the whole top falls over: one fat cobalt hoop, whatever else is on
        fallen = inside(np.abs(axle(xyz, 0.95, st["roll"])[0]) - 0.3) * f.pad["topple"].held
        rgb *= (1 - 0.8 * f.pad["topple"].held)
        rgb += fallen[:, None] * tin(angle, 4, st["turn"], cobalt, mint)
    if raging:
        rgb *= world
    if tip < 1.3:
        rgb *= made[:, None] if tip > 0 else 0.0
        rgb += slap(st, g, xyz, second, c) * (g.up >= tip)[:, None]
    rgb *= s.light

    # --- the growl: a cream hoop thrown up and down the axle -----------------------------
    if h.note:
        st["hoop"] = (0.25 + 0.9 * h.pitch) * (1 if st["hoop"] <= 0 else -1)
    if raging and tip > 1:
        gap = np.abs(along - st["hoop"])
        half = 0.03 + 0.10 * h.level
        hoop = inside(gap - half) * h.level
        rgb *= (1 - inside(gap - half - 0.12) * h.shine)[:, None]  # a dark groove either side
        rgb += (hoop * s.hero_light * f.knob["growl"])[:, None] * cream
    # The cord itself, on top of everything
    if tip < 1.35:
        near = np.minimum(climb, 1 - climb)
        cord = np.clip((0.09 - near) * 30, 0, 1) * (g.up < tip) * np.clip(1 - (tip - g.up) * 1.6, 0, 1)
        rgb += cord[:, None] * (0.4 + 0.6 * cream)
