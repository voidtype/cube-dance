"""A pair of chopsticks. Two long slim lines, one coral and one bone white, roll round the front of the
cube as one, always the same distance apart: they lie along two rails, tip, glide over the corners and
settle on the two posts. The gap between them glows with the voice, like steam over a bowl.
Kicks move them, snares tap the bone one. Going into the drop the gap closes, for the only time. They
pinch a single glowing grain of rice at the middle of the floor rail, and the drop lifts it, in a blaze
of steam, up to the top corner, where it stays and shines with every word while the sticks open and dance.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Parallel - LSB Remix", "artist": "Technimatic/Zara Kershaw/LSB", "bpm": 174.0, "seconds": 406}
SWATCHES = {"coral": "#ff4a36", "bone": "#ffe9c8", "lacquer": "#a00828", "rice": "#fff6da", "steam": "#ff8c38"}
APART = 0.86          # half the distance between the sticks. It only changes once.
QUARTER = np.pi / 2


def hard(d, soft=0.04):
    """1 where d is below zero, with a hard side."""
    return np.clip(0.5 - d / soft, 0, 1)


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    near = np.where(z > 0.7, 1.0, 0.16 + 0.20 * (z + 1) / 1.7).astype(np.float32)   # the front is the picture
    return {"voice": Hero("voice", 280, 1100), "score": Score(), "x": x, "y": y, "z": z, "near": near,
            "turn": 0.0, "goal": 0.0, "side": 1.0, "slide": 0.0, "tap": 0.0, "knock": 0.0, "wide": APART, "beat": 0,
            "shine": 0.0, "sing": 0.0, "wash": 0.0, "grain": np.array([0.0, -0.86]), "held": 0.0, "steam": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    v = st["voice"]
    s = st["score"].follow(f, v)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st.update(wide=APART, beat=0, held=0.0, slide=0.0, steam=0.0)
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    full = float(np.clip((max(s.storm, s.drive) - 0.3) / 0.4, 0, 1))
    carrying = s.since < 9 and s.drops > 0
    dance = s.scene % 4 if s.storm > 0.4 or s.drops else 3

    # --- how the pair moves. Both sticks always do the same thing ----------------------
    if s.drop:
        st.update(turn=0.0, goal=0.0, slide=0.0, beat=0, held=1.0, steam=1.0)
    if ear.beat:
        st["beat"] += 1
        n = st["beat"]
        if n % 32 == 0:
            st["side"] = -st["side"]
        if not carrying and full > 0.4:
            if dance == 0 and n % 2 == 0:                       # an eighth of a turn at a time, round and round
                st["goal"] += st["side"] * QUARTER / 2
            elif dance == 1 and n % 4 == 0:                     # a whole quarter, flopping from rails to posts
                st["goal"] += st["side"] * QUARTER
            elif dance == 2:                                    # see-saw, one end then the other
                st["goal"] = np.round(st["goal"] / QUARTER) * QUARTER + (0.42 if n % 2 else -0.42)
            elif dance == 3 and n % 8 < 4:                      # four steps of a spin, then rest
                st["goal"] += st["side"] * QUARTER / 2
        elif not carrying and n % 8 == 0:
            st["goal"] = (np.round(st["goal"] / QUARTER) + 0.5 * (n // 8 % 2)) * QUARTER + 0.12
    if full < 0.4 and not carrying:                             # a slow glide in the quiet parts
        st["goal"] += st["side"] * beats * QUARTER / 14
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-beats / (0.32 if full > 0.4 else 1.5)))
    if ear.kick:
        st["knock"] = 1.0
    if ear.snap:
        st["tap"] = 1.0
    st["knock"] *= np.exp(-beats / 0.6)
    st["tap"] *= np.exp(-beats / 0.7)
    ease("sing", v.level, 0.15, 0.6)
    st["steam"] *= np.exp(-beats / 7)
    sway = 0.13 * np.sin(f.t / s.span * np.pi / 8) * (1 - 0.5 * full)

    # --- the gap closes on the grain -----------------------------------------------------
    closing = s.togo < 8 and s.calm > 4
    if carrying:
        lift = smooth((s.since - 0.3) / 6.5)
        where = np.array([0.86 * smooth(lift * 2), -0.86 + 1.72 * smooth(lift * 2 - 1)])   # along the floor, up the post
        st["grain"] = where
        opening = smooth((s.since - 6.8) / 2)
        wide = 0.17 + (APART - 0.17) * opening
        centre = where * (1 - opening)
        turn = QUARTER * smooth((s.since - 3.2) / 1.2) if opening <= 0 else QUARTER
        st["turn"] = st["goal"] = float(turn)
        st["wide"] = wide
    elif closing:
        shut = smooth((8 - s.togo) / 6)
        wide = APART + (0.17 - APART) * shut
        centre = np.array([0.0, -0.86 * shut])
        turn = np.round(st["turn"] / np.pi) * np.pi * shut + st["turn"] * (1 - shut)
        st["grain"] = np.array([0.0, -0.86])
        st["wide"] = wide
    else:
        st["wide"] += (APART - st["wide"]) * (1 - np.exp(-beats / 1.0))
        wide, centre, turn = st["wide"], np.array([0.0, 0.0]), st["turn"]
        if s.drops:
            st["grain"] = np.array([0.86, 0.86])
    centre = centre + np.array([-np.sin(turn), np.cos(turn)]) * (sway if not (carrying or closing) else 0.0)

    # --- draw them -------------------------------------------------------------------------
    nx, ny = -np.sin(turn), np.cos(turn)
    off = (x - centre[0]) * nx + (y - centre[1]) * ny            # from the middle line, across the pair
    along = (x - centre[0]) * ny - (y - centre[1]) * nx
    slim = 0.115 + 0.05 * full
    coral = hard(np.abs(off - wide) - slim - 0.05 * st["knock"] * full)
    bone = hard(np.abs(off + wide) - slim - 0.07 * st["tap"] * full)
    if wide < 0.4:                                               # held close, they stay two
        coral, bone = coral * hard(-off, 0.03), bone * hard(off, 0.03)
    near = st["near"]
    between = hard(np.abs(off) - wide + slim, 0.05)
    ease("wash", full, 0.5, 1.5)
    # steam in the gap: slow wisps along the sticks, thick when she sings
    wisp = 0.5 + 0.5 * np.sin(3.2 * along + 2.1 * z - f.t / s.span * 0.8 + 2.4 * np.sin(2.6 * off + f.t / s.span * 0.35))
    glow = between * near * (0.05 + 0.34 * st["sing"] + 0.10 * st["wash"] * st["knock"]) * wisp
    rgb += c["lacquer"] * (glow * alive * (1.0 + 0.5 * st["wash"]))[:, None]
    # a bead of light runs down each stick, the coral one's on the kick, the bone one's on the snare
    run = 1.5 - 3.0 * (1 - st["knock"])
    tip = 1.5 - 3.0 * (1 - st["tap"])
    bead = np.exp(-np.square((along - run) / 0.35)) * (st["knock"] > 0.02)
    bead2 = np.exp(-np.square((along + tip) / 0.35)) * (st["tap"] > 0.02)
    base = (0.42 + 0.25 * full) * alive * near * (0.62 if wide < 0.4 else 1.0)
    rgb *= (1 - np.maximum(coral, bone))[:, None]
    rgb += c["coral"] * (coral * base * (1 + 0.7 * bead * full))[:, None]
    rgb += c["bone"] * (bone * base * (0.85 + 0.8 * bead2 * full))[:, None]
    rgb *= s.light if not closing else max(s.light, 0.35 * s.hero_light)

    # --- the grain of rice -------------------------------------------------------------------
    if closing or carrying or s.drops:
        gx, gy = st["grain"]
        gap = np.sqrt(np.square(x - gx) + np.square(y - gy) + np.square(0.6 * (z - 0.86)))
        shown = smooth((8 - s.togo) / 4) if closing else 1.0
        big = 0.16 + 0.05 * st["sing"] + 0.12 * min(1.0, 2 * st["steam"])
        power = alive * shown * (s.hero_light if not closing else max(0.25, s.hero_light))
        if st["steam"] > 0.03:                                   # lifted: rings of steam pour off it
            ring = 0.5 + 0.5 * np.sin(8 * gap - f.t / s.span * np.pi)
            cloud = np.clip(1.55 + 0.5 * st["steam"] - gap, 0, 1) * ring * st["steam"] * near ** 0.5
            rgb += c["steam"] * (cloud * 0.95 * power * (1 - 0.7 * np.maximum(coral, bone)))[:, None]
        halo = np.clip(1 - gap / (0.45 + 0.45 * st["sing"]), 0, 1) ** 1.5
        core = hard(gap - big, 0.06)
        rgb += c["steam"] * (halo * power * (0.20 + 0.65 * st["sing"]))[:, None]
        rgb *= (1 - core * shown)[:, None]
        rgb += c["rice"] * (core * power)[:, None]
