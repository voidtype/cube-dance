"""Four lipsticks standing like bullets, one on each post: a gold case, a bright collar and a blunt slanted
tip in coral, plum, brick or shocking pink. Each chord twists one of them up, no two to the same height, and
the snare winds them all down a click. In the intro the caps come off one at a time. In a breakdown one stays
out alone and draws a slow line round the top of the frame. At the drop the four caps shoot up and off, and
every lipstick slashes its signature across the side next to it: loops along the top, then a hard underline
back along the bottom. Every kick is a kiss pressed on the bottom rail, a pair of lips that closes and fades.
Later one hand signs all the way round, then the colours are tried out in swatches.
From the second drop on, two of the lipsticks hang upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Girls", "artist": "Hannah Wants, Chris Lorenzo", "bpm": 126.0, "seconds": 306}
SWATCHES = {"coral": "#ff5533", "plum": "#8a10b8", "brick": "#c81408", "pink": "#ff0a86", "gold": "#ffae2e",
            "gloss": "#fff0e6"}
SHADES = ("coral", "plum", "brick", "pink")
LOW, HIGH = (1, 5, 4, 0), (3, 7, 6, 2)  # the corners going round, on the floor and above
COLLAR = -0.42
TALLEST = np.array([0.98, 0.62, 0.78, 0.30])


def setup(cube):
    sticks, sides = [], []
    for k in range(4):
        idx, _ = cube.route(LOW[k], HIGH[k])
        x, y, z = cube.xyz[idx].T
        # Slanted across the post so the cut of the tip shows from outside
        lean = ((x - np.sign(x) * 1.17) * np.sign(z) - (z - np.sign(z) * 1.17) * np.sign(x)) / 0.36
        sticks.append((idx, y.copy(), lean))
        line = []
        for ring in (HIGH, LOW):
            i, a = cube.route(ring[k], ring[(k + 1) % 4])
            keep = (a > 0.115) & (a < 0.885)
            i, a = i[keep], (a[keep] - 0.115) / 0.77
            line.append((i, a, cube.xyz[i, 1] - np.sign(cube.xyz[i, 1]) * 1.18))
        sides.append(line)
    return {"hero": Hero("stab"), "score": Score(), "sticks": sticks, "sides": sides, "goal": np.full(4, -0.3),
            "tall": np.full(4, -0.42), "twist": np.zeros(4), "next": 0, "pop": np.zeros(4), "thump": 0.0,
            "signed": np.full(4, 99.0), "solo": 1, "kiss": 9.0, "lips": 0, "swatch": 0, "slow": 0.0}


def sign(rgb, side, t, shade, gloss, k, power, stain):
    """A name along the top in three beats, a line under it in the fourth, and then it dries to a stain."""
    dry = power * max(np.clip((9 - t) / 3, 0, 1) * (0.72 + 0.28 * np.exp(-max(t - 4, 0))), stain if t < 90 else 0)
    if dry < 0.02:
        return
    (i, a, off), (j, b, low) = side
    pen = min(t / 3.0, 1.0)
    q = a * (4.6 + 0.5 * k) + 0.55 * np.sin(8 * a + 1.9 * k) + 1.5 * off
    ink = (q % 1.0 < 0.58) & (a < pen)
    ink |= (a < 0.13) & (a < pen)  # a fat first letter
    rgb[i[ink]] = shade * dry
    line = np.clip((t - 3) / 0.6, 0, 1)
    if line > 0:
        rgb[j[(b > 1 - line) & (low > 0)]] = shade * dry
    if t < 3:
        rgb[i[np.abs(a - pen) < 0.03]] = gloss * power
    elif line < 1:
        rgb[j[np.abs(b - 1 + line) < 0.04]] = gloss * power


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    rng = f.cube.rng
    if f.discontinuity:
        st["signed"][:] = 99.0
        st["goal"][:] = -0.3
        st["swatch"] = 0
        st["slow"] = 0.0
    alive = min(1.0, 4 * f.energy)
    raging = s.storm > 0.5
    calm = s.drive < 0.45 and s.calm > 2 and not raging
    late = s.drops >= 2
    scene = s.scene % 3
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.35)
    st["pop"] *= np.exp(-beats / 0.6)
    st["kiss"] = min(9.0, st["kiss"] + beats)
    beating = s.drive > 0.45 or raging
    if ear.beat and beating:
        st["kiss"] = 0.0
        st["lips"] += 1
    capped = np.zeros(4, bool) if s.drops or calm else s.opened < np.array([0, 8, 24, 32])
    if s.drop:
        st["signed"][:] = 0.0
        st["goal"][:] = TALLEST
        st["swatch"] = 0

    # --- winding up and down
    if h.note and not calm:
        for _ in range(4):
            st["next"] = (st["next"] + 1) % 4
            if not capped[st["next"]]:
                break
        k = st["next"]
        st["goal"][k] = min(TALLEST[k], max(st["goal"][k], -0.2) + 0.34 + 0.3 * rng.random())
        st["pop"][k] = 1.0
        if raging:  # the one across from it too, so there's always one at the front
            j = (k + 2) % 4
            st["goal"][j] = min(TALLEST[j], max(st["goal"][j], -0.2) + 0.45)
            st["pop"][j] = 1.0
    if ear.snap:
        st["goal"] = np.maximum(st["goal"] - (0.3 if raging else 0.16), -0.22 + 0.1 * np.arange(4))
    if calm:
        if st["slow"] == 0.0:
            st["solo"] = 1 - st["solo"]  # one of the two at the front
        st["slow"] += beats
        st["goal"][:] = COLLAR
        st["goal"][st["solo"]] = -0.2 + 1.1 * min(1.0, st["slow"] / 32)
    else:
        st["slow"] = 0.0
    goal = np.where(capped, COLLAR, st["goal"])
    step = (goal - st["tall"]) * (1 - np.exp(-beats / (1.0 if calm else 0.09)))
    st["tall"] += step
    st["twist"] += step * 3.0

    # --- the slow line in a breakdown, once round the top in 32 beats
    if calm:
        gone = st["slow"] / 8
        for n in range(4):
            i, a, off = st["sides"][-n % 4 if st["solo"] else n][0]  # the front is always first
            a = 1 - a if st["solo"] else a
            head = gone - n
            if head > 0:
                on = a < head
                rgb[i[on]] = c[SHADES[st["solo"]]] * (0.55 * alive)
                rgb[i[np.abs(a - head) < 0.03]] = c["gloss"] * alive

    # --- a kiss on the bottom rail for each kick
    if st["kiss"] < 2 and beating:
        near = np.clip(s.togo / 16, 0.3, 1)  # a smaller mouth as the drop comes
        wide = (0.40 if raging else 0.28) * near * (0.45 + 0.55 * np.exp(-st["kiss"] / 0.7))
        press = (0.95 if raging else 0.6) * near * np.exp(-st["kiss"] / 0.9) * alive
        for k in range(4):
            j, b, low = st["sides"][k][1]
            away = np.abs(b - 0.5)
            lips = (away < wide) & ((low < 0) | (away > 0.035))  # a dip in the upper lip
            rgb[j[lips]] = c[SHADES[(st["lips"] + k) % 4]] * press

    # --- signatures and swatches
    st["signed"] = np.minimum(st["signed"] + beats, 99.0)
    if beating and not raging and ear.beat and s.opened > 16 and s.togo > 16 and s.opened % 16 == 1:
        st["signed"][0] = st["signed"][2] = 0.0  # practising, front and back
    if raging:
        n = max(0, int(round(s.since)))
        if ear.beat and s.since > 7:
            if scene == 0 and n % 4 == 0:
                turn = (n // 4) % 2
                st["signed"][turn] = st["signed"][turn + 2] = 0.0  # front and back, then the two sides
            elif scene == 1 and n % 2 == 0:
                st["signed"][(n // 2) % 4] = 0.0  # the name runs on from side to side
            elif scene == 2:
                st["swatch"] = (st["swatch"] + 1) % 24
        if scene == 2 and s.since > 7:
            for m in range(min(st["swatch"], 16)):  # one stripe a beat, each colour tried on every side
                side = m % 4 if not late else 3 - m % 4
                for i, a, off in st["sides"][side] if late else st["sides"][side][:1]:
                    q = a + 0.25 * off
                    on = (q > (m // 4) / 4 + 0.02) & (q < (m // 4) / 4 + 0.2)
                    rgb[i[on]] = c[SHADES[(m // 4 + side) % 4]] * (0.95 if m == st["swatch"] - 1 else 0.6)
    stain = 0.0 if calm or not beating or raging and scene == 2 and s.since > 7 else 0.42 if raging else 0.25
    power = 1.0 if s.since < 20 else max(s.storm, 0.7) if raging else 0.65
    for k in range(4):
        ink = (k + (1 if late else 0)) % 4
        sign(rgb, st["sides"][k], st["signed"][k], c[SHADES[ink]], c["gloss"], k, power, stain)

    # --- the lipsticks
    fly = s.since if s.since < 3 else 9.0
    for k, (idx, y, lean) in enumerate(st["sticks"]):
        up = -y if late and k % 2 else y
        tip = st["tall"][k] + 0.17 * lean
        out = np.zeros((len(idx), 3), np.float32)
        ridges = (up * 7 + st["twist"][k] + 0.35 * lean) % 1.0 < 0.5
        case = up < COLLAR - 0.09
        out[case & ridges] = c["gold"] * (0.42 + 0.2 * st["pop"][k])
        collar = (up >= COLLAR - 0.09) & (up < COLLAR)
        out[collar] = c["gold"] * (0.75 + 0.45 * st["thump"] * s.drive)
        if capped[k]:  # shut: only the gold trim shows
            out[case] *= 0.25
            out[np.abs(up - 0.42) < 0.045] = c["gold"] * 0.55
        else:
            bullet = (up >= COLLAR) & (up < tip)
            out[bullet] = c[SHADES[k]] * (0.72 + 0.4 * st["pop"][k])
            cut = bullet & (up > tip - 0.09)
            out[cut] = 0.45 * c[SHADES[k]] + c["gloss"] * (0.45 + 0.5 * st["pop"][k])
        if fly < 3:  # the cap goes, straight up and off
            base = COLLAR + 1.9 * fly * (0.6 + fly)
            cap = (up > base) & (up < base + 0.85)
            out[cap] = c["gold"] * 0.35
            out[cap & ((up < base + 0.1) | (up > base + 0.75))] = c["gloss"]
        shown = alive if not calm or k == st["solo"] else 0.45 * alive
        rgb[idx] = np.maximum(rgb[idx], out * (shown * (0.5 + 0.5 * s.light)))
    rgb *= s.hero_light if s.light < 1 else 1.0
