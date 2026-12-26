"""One hand that can't quite reach the tenth. A strip of warm lamplight lies along the front top edge and five black
fingertips stand in it: the thumb is nailed to the left corner and every chord drags the little finger a notch
further right, round the corner and down the post, a raspberry tendon pulling tight behind it. Then it slips, shakes
itself out and tries again, while a left hand hops octaves along the floor. The drop makes the stretch: the little
finger flies right round the front and taps its own thumb, and the spread hand strides round the frame.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Piano Hand", "artist": "Chris Lake/Chris Lorenzo", "bpm": 126, "seconds": 266}
SWATCHES = {"lamp": "#ffb12e", "raspberry": "#d30f55", "ivory": "#fff1d6"}
KNOBS = {"lamp": Knob(1.0, 0.3, 1.5), "stretch": Knob(1.0, 0.6, 1.5)}
PADS = {"reach": Pad("fire", "lamp"), "fist": Pad("hold", "raspberry")}
# The keyboard runs clockwise round the front, an edge to each unit: 0 top left, 1 top right, 2 bottom right, 3 bottom left


def setup(cube):
    at = Place(cube)
    x, y = at.x, at.y
    keys = np.where(np.abs(y) >= np.abs(x),
                    np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2),
                    np.where(x > 0, 1 + (1 - y) / 2, 3 + (y + 1) / 2))
    face = np.flatnonzero(np.abs(at.z) > 0.78)                          # the front, and the same behind it
    side = np.flatnonzero((np.abs(at.z) <= 0.78) & (at.z > 0.05))       # light spilling back along the four rails
    corner = np.where(y > 0, np.where(x > 0, 1.0, 0.0), np.where(x > 0, 2.0, 3.0))
    return {"hero": Hero("stab", 300, 1600), "score": Score(),
            "face": face, "keys": np.clip(keys[face], 0, 3.999).astype(np.float32),
            "thin": (at.lane[face] < 0.5), "front": at.z[face] > 0,
            "side": side, "corner": corner[side].astype(np.float32),
            "span": 0.5, "goal": 0.5, "tries": 0, "slip": 9.0, "wait": 9.0, "turn": 0.0, "place": 0.0,
            "pull": 0.0, "press": 0.0, "tap": 0.0, "hop": 0, "octave": 0.0, "off": 0.0, "breath": 0.0}


def hand(keys, thumb, span, wide, swap, flip):
    """What one hand does to the keys: which are lamplit, which hide the tendon, and the rims of its fingertips."""
    k = (keys - thumb) % 4.0
    gap = span / 4
    n = k / gap
    near = np.rint(n)
    off = np.abs(n - near) * gap
    under = (near <= 4) | (span > 3.9)
    tip = np.clip((wide - off) * 90, 0, 1) * under
    on = np.clip((span + 0.5 * wide - k) * 60, 0, 1)
    lit = on * (1 - tip)
    if swap:                                                # every other gap between fingers, trading places
        lamp = lit * ((np.floor(n) + flip) % 2 < 1)
    else:
        lamp = lit
    rim = on * np.clip(1.5 - np.abs(off - wide - 0.02) / 0.02, 0, 1) * under
    return lamp, lit, rim, k


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["span"], st["goal"], st["tap"] = 0.5, 0.5, 0.0
    storm = s.storm if s.drops else 0.0
    made = s.drops > 0 and (s.since < 16 or storm > 0.65)    # it can reach
    fist = max(float(np.clip((8 - s.togo) / 6, 0, 1)), float(f.pad["fist"].held))
    st["breath"] += beats
    st["wait"] += beats
    st["slip"] += beats
    second = made and s.drops >= 2

    # --- the stretch
    furthest = min(1.95, (1.15 + 0.25 * (st["tries"] % 4)) * k["stretch"])
    if made:
        lap = s.since % 32
        full = 2.0 if second else 4.0
        st["goal"] = full
        if s.drop:
            st["span"], st["turn"], st["place"], st["tap"] = 0.55 * full, 0.0, 0.0, 0.0
        elif lap < beats and s.since > 16:
            st["span"] = 0.25 * full                        # it lets go and flings itself round again
        before = st["span"]
        st["span"] += (full * 1.03 - st["span"]) * (1 - np.exp(-beats / 0.45))
        st["span"] = min(full, st["span"])
        if before < full <= st["span"]:
            st["tap"] = 1.0
        if s.ear.beat and lap > 2:
            st["place"] += 1
    else:
        if h.note and st["wait"] > 0.45 or st["wait"] > 2 and s.drive > 0.5 or f.pad["reach"].pressed:
            st["wait"], st["pull"] = 0.0, 1.0
            st["goal"] = max(0.5, st["goal"]) + (0.11 if s.drive > 0.5 else 0.08)
            if st["goal"] > furthest:                       # it slips
                st["goal"], st["slip"], st["tries"] = 0.5, 0.0, st["tries"] + 1
        if st["goal"] > 2:
            st["goal"] = 0.9
        goal = st["goal"] * (1 - fist) + 0.32 * fist
        st["span"] += (goal - st["span"]) * (1 - np.exp(-beats / (0.10 if goal > st["span"] else 0.25)))
        st["place"], st["turn"] = 0.0, 0.0
    st["turn"] += (st["place"] - st["turn"]) * (1 - np.exp(-beats / 0.10))
    st["pull"] *= np.exp(-beats / 0.7)
    st["tap"] *= np.exp(-beats / 0.8)
    if s.ear.beat or s.ear.kick:
        st["press"] = 1.0
        if s.ear.beat:
            st["hop"] += 1
            st["octave"] = 1.0
    if s.ear.snap:
        st["off"] = 1.0
    st["press"] *= np.exp(-beats / 0.35)
    st["octave"] *= np.exp(-beats / 0.6)
    st["off"] *= np.exp(-beats / 0.4)

    # --- the right hand in the lamplight
    keys, face = st["keys"], st["face"]
    span = st["span"]
    shake = 0.05 * np.sin(6.283 * 3 * st["slip"]) * np.exp(-st["slip"] / 0.8) if not made else 0.0
    strain = 0.0 if made else 0.012 * float(np.clip(span - 0.9, 0, 1)) * np.sin(6.283 * 2.3 * st["breath"])
    span = max(0.25, span + strain + shake)
    wide = min(0.12, 0.2 * span / 4) * (1 + 0.35 * st["press"] * s.drive)
    flip = int(st["place"]) % 2
    # A spread hand strides round the frame, half a gap a beat
    thumb = st["turn"] * (0.125 if made else 0.0)
    lamp, lit, rim, far = hand(keys, thumb, span, wide, made and s.since > 2, flip)
    if second:                                              # the other hand makes it as well, from the far corner
        two = hand(keys, thumb + 2.0, span, wide, s.since > 2, flip)
        lamp, lit, rim = (np.maximum(a, b) for a, b in zip((lamp, lit, rim), two))
    level = alive * k["lamp"] * (1 - 0.6 * fist)
    calm = 0.75 + 0.25 * s.drive
    light = c["lamp"] * (lamp * level * s.light * calm * min(1.0, 0.72 + 0.2 * st["press"] * s.drive + 0.1 * storm))[:, None]
    # the tendon: dull along the back of the hand, hot where a chord has just pulled it
    tug = np.clip(1.4 - np.abs(far - span * (1 - st["pull"])) / 0.16, 0, 1) * min(1.0, 2 * st["pull"])
    tendon = (lit - lamp) * (st["thin"] | made) * (1.0 if made else 0.75) + rim * (0.5 + 0.6 * st["off"] * s.drive)
    light += c["raspberry"] * (tendon * level * s.light)[:, None]
    light += c["ivory"] * (lit * tug * level * s.hero_light * (0 if made else 1.1))[:, None]
    if made:                                                # each chord lights the gaps it presses
        light += c["ivory"] * (lamp * level * s.hero_light * 0.18 * h.shine * h.level)[:, None]

    # --- the left hand: octaves hopping along the floor, and the offbeat on the left post
    if not made:
        beat = s.drive * level * s.light
        if beat > 0.02:
            size = 0.15 + 0.13 * s.ear.rumble
            low = np.clip((size - np.abs(keys - (2.80 if st["hop"] % 2 else 2.20))) * 60, 0, 1)
            light += c["raspberry"] * (low * beat * (0.25 + 1.0 * st["octave"]))[:, None]
            if st["off"] > 0.04:
                chop = np.clip((0.20 - np.abs(keys - 3.5)) * 60, 0, 1)
                light += c["ivory"] * (chop * beat * 0.8 * st["off"])[:, None]

    # --- the little finger taps its own thumb
    if st["tap"] > 0.03:
        ring = np.minimum(keys, 4 - keys)
        light += c["ivory"] * (np.clip((0.45 - ring) * 30, 0, 1) * st["tap"] * 1.4 * alive)[:, None]
    light[~st["front"]] *= 0.7
    rgb[face] += light

    # --- light spills back along the rails its fingers have reached
    side, corner = st["side"], st["corner"]
    reached = np.array([float(((i - thumb) % 4.0) < span - 0.04 or i == 0 and not made) for i in range(4)], np.float32)
    if made:
        reached *= np.array([(i + flip) % 2 for i in range(4)]) * 0.6 + 0.4 * (s.since < 2)
    rgb[side] += c["lamp"] * (reached[corner.astype(int)] * level * s.light * calm * (0.35 + 0.45 * st["press"] * s.drive))[:, None]
    f.light("reach", c["lamp"], 0.3 + 0.7 * st["pull"])
