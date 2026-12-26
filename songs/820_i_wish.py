"""A police line-up for somebody who wishes he was a little bit taller. Every post is a height chart in cold
blue ticks. The two front posts are him: an amber body with a gold hat line that goes up on tiptoe with each word
he raps and always sinks back short of the red bar along the top. The back posts are the tall men, who don't care.
Five pairs of feet shuffle along the front floor, and the snare is the mugshot flash in one corner.

Before the drop he crouches. Then he's on springs: the two front posts are gold coils that squash and leap in turn,
one a beat, and each head bangs through the ceiling corner and sends a hot pink shock down the red bar. After that
he gets the car (a candy magenta floor hopping corner by corner on hydraulics) and the ball (a fat orange ball dribbled
between floor and ceiling along the front), eight beats each, then longer springs with the tall men bouncing too.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Wish - Radio Edit", "artist": "Skee-Lo", "bpm": 97.86, "seconds": 251}
SWATCHES = {"chart": "#5aa8ff", "amber": "#ff7a00", "gold": "#ffc21a", "hat": "#fff0b0", "bar": "#ff1430",
            "shock": "#ff2f9a", "tall": "#2a24c8", "candy": "#e6109a", "ball": "#ff5a08"}
# which corner the car lifts on each beat: x tilt, z tilt, height
HOPS = ((-.5, .5, .50), (.5, .5, .50), (0, .62, .52), (0, 0, .12), (.6, 0, .50), (-.6, 0, .50), (0, .62, .62), (0, 0, .12))


def setup(cube):
    g = Place(cube)
    beam = (np.abs(g.x) > .7) & (np.abs(g.z) > .7)
    up = np.clip(cube.xyz[:, 1] / 2.64 + .5, 0, 1).astype(np.float32)
    front = g.z > .7
    lean = ((np.abs(g.x) - .86) / .14 + (np.abs(g.z) - .86) / .14).astype(np.float32)
    return {
        "hero": Hero("voice", 300, 1400), "score": Score(), "at": g, "up": up, "lean": lean,
        "posts": [np.flatnonzero(beam & front & (g.x < 0)), np.flatnonzero(beam & front & (g.x > 0)),
                  np.flatnonzero(beam & ~front & (g.x < 0)), np.flatnonzero(beam & ~front & (g.x > 0))],
        "beam": beam, "fade": np.where(front, 1.0, .35).astype(np.float32), "ticks": (beam & ((up * 9 + .12) % 1 < np.where((up * 9 + .12).astype(int) % 3 == 0, .42, .2))).astype(np.float32),
        "topbar": ((up > .86) & front).astype(np.float32), "roof": (up > .86).astype(np.float32),
        "floor": ((up < .14) & front).astype(np.float32), "ground": (up < .14).astype(np.float32),
        "u": ((g.x + 1) / 2).astype(np.float32),
        "count": 0, "last": 0.0, "h": .5, "v": 0.0, "feet": 0.0, "step": 0, "shock": [9.0, 9.0], "side": 0,
        "flash": 0.0, "flash_at": 0, "car": np.array([0., 0., .3]), "carv": np.zeros(3), "hit": 9.0,
    }


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    g, up, h = st["at"], st["up"], st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["shock"], st["flash"] = [9.0, 9.0], 0.0
    p = float(a.beat)
    tick = p < st["last"] - .5
    st["last"] = p
    st["count"] += tick
    if s.drop:
        st["count"] = 0
    n, storm = st["count"], s.storm
    crouch = float(np.clip((5 - s.togo) / 4, 0, 1)) if s.togo < 90 else 0.0
    on = np.clip((storm - .62) / .2, 0, 1)      # 0 the line-up, 1 the wish come true
    scene = (0, 1, 2)[(s.scene + max(0, s.drops - 2)) % 3]  # springs, car and ball, longer springs. A later drop starts with the car
    if scene == 1 and n % 16 > 7:
        scene = 3
    busy = .45 + .55 * s.drive

    # --- the line-up: chart, tall men, feet
    level = (.5 + .3 * ear.crack) * busy * (1 - .9 * on) * st["fade"]
    above = np.clip((1.02 - .95 * crouch - up) * 20, 0, 1)
    rgb += c["chart"] * (st["ticks"] * above * level)[:, None]
    if on < 1:
        for i, tall in ((2, .86), (3, .97)):
            idx = st["posts"][i]
            nod = tall - .05 * ear.thump - .5 * crouch
            rgb[idx] += c["tall"] * (np.clip((nod - up[idx]) * 30, 0, 1) * ((up[idx] * 18) % 1 < .5) * .3 * busy * (1 - on))[:, None]
    if ear.snap or tick and s.drive < .5:
        st["step"] += 1
    st["feet"] += (st["step"] - st["feet"]) * (1 - np.exp(-dt / .07))
    pair = (st["u"] * 5 - st["feet"] * .5) % 1
    shoes = (np.abs(pair - .3) < .12) | (np.abs(pair - .7) < .12)
    rgb += c["amber"] * (st["floor"] * shoes * (.35 + .5 * ear.thump) * busy * (1 - .6 * on))[:, None]
    rgb += c["bar"] * (st["topbar"] * (.3 + .3 * ear.thump * on) * (1 - crouch))[:, None]
    st["flash"] *= np.exp(-dt / .11)
    if ear.snap and s.drive > .4:
        st["flash"], st["flash_at"] = 1.0, (3, 7)[st["step"] % 2]
    if st["flash"] > .03:
        idx = f.cube.corner[st["flash_at"]]
        rgb[idx] += c["chart"] * (.9 * st["flash"]) + .25 * st["flash"]

    # --- the wish
    heads = []
    st["shock"] = [x + beats for x in st["shock"]]
    if on > 0:
        if scene in (0, 2):
            who = (0, 1, 3, 2)
            for i in who:
                dim = 1.0 if i < 2 or scene == 2 else .4
                q = ((n + p) / 2 + .5 * (i % 2)) % 1            # at 0 the head meets the ceiling
                top = 1.04 - (.74 if scene == 0 else .86) * 4 * q * (1 - q)
                idx = st["posts"][i]
                y = up[idx]
                coil = ((y / top * (5 if scene == 0 else 7) + .16 * st["lean"][idx]) % 1 < .55) & (y < top)
                rgb[idx] += c["amber"] * (coil * (.7 + .5 * (y / top)) * on * dim)[:, None]
                rgb[idx] += c["gold"] * (coil * .5 * on * dim * (.4 + ear.rumble))[:, None]
                if dim == 1:
                    heads.append((idx, top))
            if tick:
                st["shock"][n % 2] = 0.0                       # left on even beats, right on odd
        elif scene == 1:
            goal = np.array(HOPS[n % 8])
            for _ in range(2):                                # a stiff, bouncy spring
                st["carv"] += ((goal - st["car"]) * 520 - st["carv"] * 17) * min(dt, .04) / 2
                st["car"] += st["carv"] * min(dt, .04) / 2
            tx, tz, hh = st["car"]
            gap = up - (hh + .5 * (tx * g.x + tz * g.z))
            deck = np.clip(1 - np.abs(gap) * 9 + .5, 0, 1)
            under = (gap < -.05) & ((up * 12) % 1 < .4) & st["beam"]
            rgb += c["candy"] * (deck * 1.0 * on)[:, None] + c["hat"] * (np.clip(1 - np.abs(gap - .06) * 40, 0, 1) * .8 * on)[:, None]
            rgb += c["gold"] * (under * .5 * on)[:, None]
            rgb += c["candy"] * (st["ground"] * (.18 + .6 * ear.thump) * on)[:, None]
        else:
            m = ((n + p) / 8) % 1
            bx = 1.1 * (1 - 4 * abs(m - .5))                   # across and back in eight beats
            fall = 4 * p * (1 - p)                             # floor on the beat, ceiling between
            by = -1.15 + 2.3 * fall
            far = np.hypot(g.x * 1.35 - bx, g.y * 1.35 - by)
            hide = np.where(g.z > .5, 1.0, .45)
            seam = (np.abs(g.x * 1.35 - bx) < .05) | (np.abs(g.y * 1.35 - by) < .05)
            rgb += c["ball"] * (np.clip((.75 - far) * 14, 0, 1) * ~seam * hide * 1.1 * on)[:, None]
            ring = np.clip(1 - np.abs(far - .8 - 1.5 * p) * 5, 0, 1) * (1 - p)
            rgb += c["gold"] * (ring * hide * .8 * on)[:, None]
            net = st["beam"] & (((up * 9 + st["lean"] * .5) % 1 < .3) | ((up * 9 - st["lean"] * .5) % 1 < .3))
            rgb += c["bar"] * (net * (.3 + .45 * ear.crack) * on)[:, None]
    for i, x in enumerate(st["shock"]):
        if x < 1.9:
            away = (st["u"] if i == 0 else 1 - st["u"]) + 1.2 * (1 - g.z) / 2
            lit = (away < x * 1.3) & (away > x * 1.3 - .55)
            rgb += c["shock"] * (st["roof"] * st["fade"] * lit * 1.3 * np.exp(-x / 1.1) * on)[:, None]
            back = 1 - away + .5 * (1 - g.z)                    # the other one lands: the floor kicks back the other way
            rgb += c["gold"] * (st["floor"] * ((back < x * 1.3) & (back > x * 1.3 - .4)) * np.exp(-x / .8) * on)[:, None]
    rgb *= s.light

    # --- him: every word lifts the hat line, and it never gets there
    rest = .34 + .30 * h.level * (1 - crouch) - .24 * crouch
    if h.note:
        st["v"] += 2.1
    st["v"] += ((rest - st["h"]) * 90 - st["v"] * 9) * min(dt, .04)
    st["h"] = float(np.clip(st["h"] + st["v"] * min(dt, .04), .06, .84))
    for i in (0, 1):
        if on < 1:
            idx = st["posts"][i]
            y = up[idx] - st["h"]
            rgb[idx] += c["amber"] * ((y < 0) * ((up[idx] * 27) % 1 < .6) * (.24 + .3 * ear.thump) * (1 - on) * s.light * busy)[:, None]
            rgb[idx] += (c["gold"] * 1.2 + c["hat"] * .4 * h.level) * (np.clip((.055 - np.abs(y)) * 60, 0, 1) * (1 - on) * s.hero_light)[:, None]
    for idx, top in heads:
        y = up[idx] - top
        rgb[idx] += c["hat"] * (np.clip((.07 - np.abs(y + .05)) * 40, 0, 1) * (.8 + .5 * h.level) * on * s.hero_light)[:, None]
