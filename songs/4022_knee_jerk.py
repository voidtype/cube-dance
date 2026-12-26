"""The doctor's little rubber hammer. One post is a crossed leg: a coral shin hangs from the knee, halfway up,
under the hem of a mint-green gown. A brick-red hammer swings in along the roof and taps just below the joint, and
each time the foot twitches out along the floor a bit further, and a bit later, than it should. In the breakdown the
leg only dangles while a cuff tightens on the thigh. The drop hits the nerve: the shin kicks right up over the roof,
falls back and slaps the far post, and then all four legs go off without being touched: one after another, in a
chorus line, and in crossed pairs."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Doctor Pressure - Dirty Club Mix", "artist": "Mylo, Miami Sound Machine", "bpm": 129.0, "seconds": 339}
SWATCHES = {"coral": "#ff4f3a", "toe": "#ffd9b8", "mint": "#3dffa6", "brick": "#c81400", "steel": "#dfe8ff"}

FEET = (5, 4, 0, 1)  # the foot of each leg; each one kicks towards the next
SPRING, LOSS = 2.6, 0.17  # a shin swings back and forth in about two and a half beats


def setup(cube):
    at = Place(cube)
    legs = []
    for k, foot in enumerate(FEET):
        far = FEET[(k + 1) % 4]
        # Metres don't matter here: 0 is the knee, 0.5 the floor, then along it, up the far post, back over the roof
        parts = [(cube.route(foot | 2, foot), -0.5), (cube.route(foot, far), 0.5),
                 (cube.route(far, far | 2), 1.5), (cube.route(far | 2, foot | 2), 2.5)]
        legs.append([(idx, along + start) for (idx, along), start in parts])
    # The hammer comes over the roof from the other side and down the thigh: 0 is the tap
    roof, down = cube.route(FEET[3] | 2, FEET[0] | 2), cube.route(FEET[0] | 2, FEET[0])
    hammer = [(down[0], 0.56 - down[1]), (roof[0], 0.56 + 1 - roof[1])]
    return {"hero": Hero("lead", 330, 1250), "score": Score(), "legs": legs, "hammer": hammer, "pleat": at.lane > 0.55,
            "angle": np.zeros(4), "speed": np.zeros(4), "due": [], "count": 0, "tap": 9.0, "taps": 0, "slap": np.full(4, 9.0),
            "toe": np.zeros(4), "next": 0, "wait": 9.0, "sway": 0.0, "hold": 0.0, "loose": False}


def reach(angle):
    """How far along its path the foot is when the shin points this way. Straight down is 0.5."""
    a = min(3.1, max(0.0, angle))
    if a < 1.1071:
        return 0.5 + 0.5 * math.tan(a)
    if a < 2.0344:
        return 2.0 - 1 / math.tan(a)
    return 3.5 - 0.5 * math.tan(math.pi - a)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, phase = s.ear, f.dt / s.span, f.audio.beat % 1.0
    alive = 0.12 + 0.88 * min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["angle"][:] = st["speed"][:] = st["toe"][:] = 0
        st["slap"][:] = 9
        st["due"], st["tap"], st["taps"], st["hold"] = [], 9.0, 0, 0.0
    loose = s.storm > 0.6 and s.drops > 0
    rest = 0.0 if loose else 1 - s.drive
    st["tap"] += beats
    st["wait"] += beats
    st["slap"] += beats
    st["hold"] = max(0.0, st["hold"] - beats)
    st["toe"] *= np.exp(-beats / 0.5)
    if loose and not st["loose"]:
        st["taps"] = 0
    st["loose"] = loose
    kick = lambda leg, far, late=0.0: st["due"].append([late, leg, far * SPRING * 1.25])

    # --- who gets hit ------------------------------------------------------------------------
    every = 4 if s.opened < 16 and not s.drops else 2
    tapping = s.drive > 0.5 and not loose
    if ear.beat:
        st["count"] += 1
        if tapping and st["count"] % every == 0:
            st["tap"] = 0.0
            st["taps"] += 1
            wrong = min(1.0, st["taps"] / 20)  # further, and later, than it should
            kick(0, 0.45 + 0.65 * wrong, 0.10 + 0.40 * wrong)
            if s.drops:  # the one across from it has caught it
                kick(2, 0.35 + 0.4 * wrong, 0.8)
    scene = -1
    if loose:
        order = (0, 1, 2, 3) if s.drops % 2 else (1, 2, 0, 3)
        scene = order[s.scene % 4]
        if s.drop:
            st["due"], st["hold"], st["tap"], st["count"] = [], 3.0, 0.0, 0
            st["angle"][:], st["speed"][:] = 0.0, 0.0
            if s.drops % 2:
                st["speed"][0] = 11.5
            else:  # the second time, a leg and the one across from it
                st["speed"][[0, 2]] = 11.5
        elif s.since > 3.5:
            if scene == 1:  # the chorus line
                if ear.beat and st["count"] % 2 == 0:
                    for leg in range(4):
                        kick(leg, 1.75 if st["count"] % 8 else 2.4)
            elif st["wait"] > (0.45, 0, 1.4, 0.9)[scene] and (h.note or ear.beat and st["wait"] > 1.4):
                st["wait"] = 0.0
                n = st["next"] = st["next"] + 1
                if scene == 0:  # round the cube, one a note
                    kick(n % 4, 1.5)
                elif scene == 2:  # crossed pairs
                    kick(n % 2, 1.9)
                    kick(n % 2 + 2, 1.9)
                else:  # no order to it at all
                    kick(n * 5 % 7 % 4, (1.0, 2.3, 1.5)[n % 3], 0.25 * (n % 2))
    if h.note:
        st["toe"][:] = np.maximum(st["toe"], 1.0 if not loose else 0.6)

    # --- shins are pendulums ----------------------------------------------------------------------
    waiting = []
    for one in st["due"]:
        one[0] -= beats
        if one[0] <= 0:
            st["speed"][one[1]] = max(st["speed"][one[1]], one[2])
            st["toe"][one[1]] = 1.0
        else:
            waiting.append(one)
    st["due"] = waiting
    st["sway"] += beats / 8
    hang = np.zeros(4)
    if st["hold"] > 0:  # the big one comes to rest against the far post, for a moment
        hang[0] = 1.5
        hang[2] = 1.5 * (s.drops % 2 == 0)
    elif rest > 0.3:
        hang[0] = 0.22 * rest * (1 + math.sin(2 * math.pi * st["sway"]))
    was = st["angle"].copy()
    step = min(beats, 0.2)
    st["speed"] += step * (-SPRING ** 2 * (st["angle"] - hang) - 2 * LOSS * SPRING * st["speed"])
    st["angle"] += step * st["speed"]
    st["speed"][st["angle"] > 3.05] *= -0.3
    low = st["angle"] < -0.12  # the calf bumps the table
    st["speed"][low] *= -0.35
    st["angle"] = np.clip(st["angle"], -0.12, 3.05)
    for leg in range(4):  # a slap is the foot meeting the far post, coming back or going out
        if was[leg] > 1.75 >= st["angle"][leg] or was[leg] < 1.45 <= st["angle"][leg] and st["speed"][leg] < 2.5:
            if st["slap"][leg] > 1:
                st["slap"][leg] = 0.0

    # --- draw them ------------------------------------------------------------------------------
    beat = np.exp(-phase / 0.3) * s.drive
    for k, parts in enumerate(st["legs"]):
        swing = float(np.clip(st["angle"][k] / 2.0, 0, 1))
        on = loose or k == 0 or (k == 2 and s.drops > 0)
        if not on:
            continue
        foot = reach(st["angle"][k])
        heel = max(0.0, foot - 0.72)  # still joined at the knee until it really flies
        for j, (idx, q) in enumerate(parts):
            if j == 0:
                hem = -0.02 - 0.26 * swing  # the gown rides up
                gown = q < hem
                cloth = 0.40 * (gown & st["pleat"][idx]) + 0.85 * (gown & (q > hem - 0.045))
                rgb[idx] += c["mint"] * (cloth * (0.55 + 0.25 * beat) * (1 - 0.35 * rest) * alive)[:, None]
                cap = np.abs(q - 0.035) < 0.035
                rgb[idx] += c["toe"] * (cap * (0.30 + 0.9 * np.exp(-st["tap"] / 0.3) * (k == 0)) * alive)[:, None]
            if q[-1] < heel or q[0] > foot:
                continue
            shin = (q > max(heel, 0.08)) & (q < foot)
            toes = shin & (q > foot - 0.13)
            power = (0.50 + 0.30 * swing + 0.12 * beat) * alive * (1 - 0.3 * rest)
            light = c["coral"] * (shin * power)[:, None]
            light[toes] = c["toe"] * (0.55 + 0.6 * st["toe"][k] + 0.2 * swing) * alive * s.hero_light
            rgb[idx] = np.maximum(rgb[idx], light)
        if st["slap"][k] < 1:  # hard white, and it runs up and down the post it hit
            idx, q = parts[2]
            gone = np.abs(q - 2.0) - 0.55 * st["slap"][k]
            rgb[idx] += c["steel"] * ((np.abs(gone) < 0.06) * 1.1 * (1 - st["slap"][k]))[:, None]

    # --- the hammer, and in the breakdown the cuff -------------------------------------------------
    back = None
    if tapping and st["count"] % every == every - 1 and phase > 0.45 and st["tap"] > 0.5:
        back = 1.25 * (1 - ((phase - 0.45) / 0.55) ** 2)
    elif st["tap"] < 0.9:
        back = 1.25 * (st["tap"] / 0.9) ** 0.7
    if back is not None:
        for idx, r in st["hammer"]:
            head = np.abs(r - back) < 0.085
            shaft = (r > back + 0.085) & (r < back + 0.42) & st["pleat"][idx]
            if head.any() or shaft.any():
                rgb[idx[head]] = c["brick"] * 1.15 * alive
                rgb[idx[shaft]] = c["steel"] * 0.35 * alive
    if rest > 0.05:
        idx, q = st["legs"][0][0]
        tight = 0.04 + 0.13 * ear.lift
        cuff = np.abs(q + 0.27) < tight
        pulse = 0.45 + 0.55 * np.exp(-phase / 0.35)
        rgb[idx] = rgb[idx] * (1 - cuff * rest)[:, None] + c["brick"] * (cuff * rest * (0.4 + 0.6 * ear.lift) * pulse * alive)[:, None]
    rgb *= s.light
