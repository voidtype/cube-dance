"""A stick man skanking on the front of the cube: four chunky white limbs and a head. One knee comes up as
the other foot stays planted, the far elbow drops across, and it all swaps on the off-beat. Behind him his
shadow copies every step in two tones, half acid green and half violet. At the drop the shadow gets
the step wrong, breaks loose and skanks against him, filling every gap he leaves, over a running ska check.

Kicks stamp the planted foot, snares throw the arms out, and the bass runs the check and fattens the shadow.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03. Calyx & TeeBee - Skank", "artist": "", "bpm": 172.0, "seconds": 275}
SWATCHES = {"white": "#fff6e6", "acid": "#7dff00", "violet": "#7a10ff", "hot": "#ff3c14"}


def setup(cube):
    g = Place(cube)
    front = g.z > .72
    back = g.z < -.72
    sides = ~front & ~back                       # the rails that run front to back
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "front": front, "back": back, "sides": sides,
            "wide": np.abs(g.x), "right": g.x > 0, "post": (np.abs(g.x) > .72),
            "cut": (g.x + g.y) * 3.1 % 1.0 < .60, "top": g.y > .72, "low": g.y < -.72,
            "step": 0, "k": 0.0, "lag": 0.0, "wrong": 0.0, "phase": 0.0, "run": 0.0, "stamp": 0.0, "arms": 0.0,
            "fat": 0.0, "loose": 0.0}


def paint(rgb, light, tone):
    on = np.flatnonzero(light > 0.004)
    rgb[on] += light[on, None] * tone


def man(st, k, fat=0.0, arms=0.0, stamp=0.0):
    """How much of him is on each light. ``k`` is 0 with the left knee up and 1 with the right."""
    g, w = st["at"], st["wide"]
    q = np.where(st["right"], k, 1 - k)          # 1 on the side where the knee is up

    def block(v, lo, hi):
        return np.clip(np.minimum(v - lo, hi - v) * 16 + .5, 0, 1)

    leg = block(g.y, -1.1 + .68 * q, -.50 + .60 * q + fat)
    arm = block(g.y, .20 + .36 * q - fat - .25 * arms, .52 + .60 * q + .2 * arms)
    foot = np.clip((w - (.46 + .67 * q - .25 * stamp * (1 - q))) * 16, 0, 1) * st["low"]
    hand = np.clip((w - (1.15 - .58 * q - .25 * arms)) * 16, 0, 1) * st["top"]
    nod = .30 * (1 - 2 * k)
    head = np.clip((.19 + .4 * fat - np.abs(g.x - nod)) * 16, 0, 1) * st["top"]
    return np.maximum.reduce([leg * st["post"], arm * st["post"], foot, hand, head])


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    way = 0 if f.freeze else -1 if f.reverse else 1
    if f.discontinuity:
        st.update(loose=0.0, wrong=0.0, stamp=0.0, arms=0.0)

    def ease(name, to, up, down=None):
        n = up if to > st[name] else down or up
        st[name] += (to - st[name]) * (1 - np.exp(-beats / n))

    # He swaps feet on the off-beat: every beat at full weight, every other one in a breakdown
    phase = float(f.audio.beat) % 1.0
    if st["phase"] < .5 <= phase and (s.drive > .5 or ear.beats % 2 == 0) and alive > .2:
        st["step"] += 1
    st["phase"] = phase
    foot = st["step"] % 2
    quick = .10 if s.drive > .5 else .35
    ease("k", foot, quick)
    if s.drop:
        st["loose"] = 1.0
    ease("loose", 1.0 if s.storm > .5 else 0.0, .2, 3.0)
    loose = st["loose"]
    ease("lag", foot if loose < .5 else 1 - foot, .45 if loose < .5 else .12)
    st["stamp"] = 1.0 if ear.kick else st["stamp"] * np.exp(-beats / .5)
    st["arms"] = 1.0 if ear.snap else st["arms"] * np.exp(-beats / .6)
    ease("fat", h.level * s.drive, .12, .5)
    st["run"] += way * beats * (.25 + .9 * st["fat"] * s.drive)
    fat, drive = st["fat"], s.drive
    scene = s.scene % 4 if s.drops else 0

    him = man(st, st["k"], 0.0, st["arms"] * drive, st["stamp"] * drive)
    shade = man(st, st["lag"], .07 * fat, .4 * st["arms"] * drive)
    # In the storm they trade places every eight bars, but both always have something on the front
    swapped = loose > .5 and scene % 2 == 1
    tone = np.where((st["right"] ^ (scene >= 2))[:, None], c["violet"], c["acid"])

    # The shadow: behind him at first, then on the front as well, in the gaps he leaves
    behind = shade * st["back"] * (.42 + .3 * fat + .28 * loose)
    beside = shade * st["front"] * loose * (.75 + .25 * fat) * (1 - him) * st["cut"]      # broken up, so he stays the solid one
    if swapped:
        behind = shade * st["back"] * .3
    on = np.flatnonzero(behind + beside > .004)
    rgb[on] += tone[on] * ((behind + beside) * alive)[on, None]

    # It falls along the floor and the roof towards the back as a ska check, and the bass makes it run
    check = (g.z * 2.5 + st["run"] * (1 if scene < 2 else -1) + .5 * ((np.abs(g.y) > .9) ^ st["right"])) % 1.0 < .36
    amount = (.22 + .22 * fat) * drive * (1 - loose) + loose * (.45 + .55 * fat)
    side = st["sides"] * check * amount * alive
    on = np.flatnonzero(side > .004)
    rgb[on] += tone[on] * side[on, None]
    # Kicks stamp the floor under him, from the planted foot inwards
    if drive > .4:
        planted = st["right"] ^ (st["k"] > .5)
        jolt = st["stamp"] * st["low"] * planted * (st["front"] | st["back"]) * drive
        paint(rgb, jolt * (1 - him) * (.35 + .5 * loose) * alive, c["hot"])
    rgb *= s.light

    glow = alive * s.hero_light * (.62 + .38 * max(drive, h.level) + .15 * st["stamp"] * drive)
    where = st["front"] * 1.0
    if swapped:
        where = where + st["back"]                # and he's behind himself too
    paint(rgb, him * where * glow, c["white"])
