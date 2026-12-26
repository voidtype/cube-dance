"""A frost crack: the night an old maple gets so cold that its trunk bursts.

Four posts are grey trunks. A thin pink thread of sap climbs inside them, frost creeps along the
rails out of the corners, and in the breakdown the sap slows and stops while the wood ticks and
tightens. The drop splits one trunk from top to bottom with a white bang: splinters fly off along
the rails and raw rose heartwood gapes in the corner. Each sung note sends a flush out through
the wound. New bark curls in from both sides until only a scar is left, and the next drop breaks
a different trunk. Late in a chorus the sap runs again and the crown comes into red leaf.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heartbreak", "artist": "Bonobo/TEED", "bpm": 127.0, "seconds": 265}
SWATCHES = {"trunk": "#5b6b80", "frost": "#1c4cff", "ice": "#a9dcff", "sap": "#ff5a9c", "heart": "#ff1d55",
            "bark": "#c8701e", "bang": "#ffffff", "leaf": "#ff2a08"}
KNOBS = {"wound": Knob(1.0, 0.3, 1.5), "frost": Knob(1.0, 0, 1.5)}
PADS = {"crack": Pad("fire", "bang")}
ORDER = ((1, 1), (-1, 1), (1, -1), (-1, -1))                     # which trunk goes, by drop


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    away = [np.abs(x - 1.3 * a) + np.abs(z - 1.3 * b) for a, b in ORDER]      # level distance from each trunk
    trunk = (np.abs(x) > .98) & (np.abs(z) > .98)
    jag = .10 * np.sin(y * 9) + .07 * np.sin(y * 23 + 1)
    inner = np.zeros(cube.n, bool)                               # one strip in each trunk carries the sap
    for d in away:
        runs = [r for r in cube.runs if trunk[r].all() and np.ptp(y[r]) > 1.2 and d[r].mean() < .6]
        if runs:
            for r in sorted(runs, key=lambda r: d[r].mean())[:2]:
                inner[r] = True
    arm = np.array(away, np.float32).min(0)
    tooth = (.5 + .5 * np.sin((x + z) * 38 + y * 9)).astype(np.float32)
    rail = np.flatnonzero(~trunk & (tooth > .45) & (arm < 1.25))  # where frost can sit
    return {"hero": Hero("voice", 330, 1250), "score": Score(), "y": y, "away": np.array(away, np.float32),
            "trunk": trunk, "ridge": ((y * 1.3 + at.lane * 9) % 1).astype(np.float32), "inner": inner,
            "arm": arm,
            "jag": jag.astype(np.float32),
            "grain": at.grain, "lane": at.lane, "strips": cube.runs, "rng": np.random.default_rng(7),
            "rail": rail, "fern": .3 * tooth[rail] - .2, "tuft": np.sin(arm * 16 + at.lane * 6) > .55,
            "rings": .30 + .70 * (np.sin(np.array(away, np.float32) * 34 - 2) > -.2), "flow": 0.0, "pace": 1.0, "cold": 0.0, "ticks": [], "flush": [], "hit": 99.0, "which": 0, "old": []}


def render(f, rgb):
    s, c, k, dt = f.state, f.colour, f.knob, f.dt
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear, beats = sc.ear, dt / sc.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        s["ticks"].clear(), s["flush"].clear(), s["old"].clear()
        s.update(cold=0.0, hit=99.0, which=0)
    y, away, trunk = s["y"], s["away"], s["trunk"]
    crack = sc.drop or f.pad["crack"].pressed
    if crack:
        if s["hit"] < 99:
            s["old"] = [w for w in s["old"] if w != s["which"]] + [s["which"]]
            s["which"] = (s["which"] + 1) % 4
            s["old"] = [w for w in s["old"] if w != s["which"]]
        s["hit"] = 0.0
        s["flush"].clear()
    elif s["hit"] < 99:
        s["hit"] = min(98.0, s["hit"] + beats)
    hit = s["hit"]
    raw = hit < 98 and (sc.calm < 8 or hit < 20)                  # the wound is showing
    warm = raw and sc.scene % 3 == 2

    # --- the tree in the cold
    s["cold"] = np.clip(s["cold"] + beats * (-.5 if raw else 1 / 44), 0, 1)
    s["pace"] += ((1.0 if raw or sc.drops == 0 else max(0, 1 - sc.calm / 40)) - s["pace"]) * (1 - np.exp(-beats / 2))
    s["flow"] += beats * .30 * s["pace"]
    tight = .40 - .22 * s["cold"]                                 # the ridges draw in
    bark = trunk * np.clip((tight - s["ridge"]) / .03, 0, 1)
    rgb += bark[:, None] * c["trunk"] * (.62 if not raw else .30) * alive * sc.light
    # frost out of the corners
    if s["cold"] > .01:
        reach = 1.15 * s["cold"] + .05 * ear.air
        q = s["rail"]
        arm = s["arm"][q]
        ice = np.clip((reach - arm + s["fern"]) / .05, 0, 1)
        edge = ice * np.clip(1 - np.abs(reach - arm + .1) / .12, 0, 1)
        rgb[q] += (ice[:, None] * c["frost"] * .75 + edge[:, None] * c["ice"] * .5) * k["frost"] * alive * sc.light
    # sap: beads in a thread
    bead = (y / 2.6 + .5 - s["flow"]) % (1 / 3) * 3
    sap = s["inner"] * (.16 + .84 * (bead < .16)) * (.35 + .65 * s["pace"])
    if not raw or warm:
        rgb += sap[:, None] * c["sap"] * (.9 if warm else .6 + .4 * h.level) * alive * sc.hero_light

    # --- creaks: a hairline on one strip, for each sharp hit
    for t in s["ticks"]:
        t[0] += beats
    s["ticks"] = [t for t in s["ticks"] if t[0] < .6]
    if ear.snap and alive > .2:
        s["ticks"].append([0.0, int(s["rng"].integers(len(s["strips"]))), float(s["rng"].uniform(-.8, .8))])
        s["ticks"] = s["ticks"][-4:]
    for age, run, where in s["ticks"]:
        q = s["strips"][run]
        t = np.where(trunk[q], np.clip((.42 - np.abs(y[q] - where)) / .03, 0, 1), s["grain"][q] < .5)
        rgb[q] += t[:, None] * c["ice"] * (1 - age / .6) * alive * sc.light

    # --- the scars that have healed
    for w in s["old"]:
        scar = s["inner"] * (away[w] < .62)
        rgb += scar[:, None] * c["heart"] * .28 * alive * sc.light

    # --- the crack
    if raw:
        d = away[s["which"]]
        side = d < 1.75
        heal = 1 - .86 * np.clip((hit - 6) / 90, 0, 1)
        wide = (1.45 * (1 - np.exp(-hit * 2.2)) * heal + .12 * ear.thump) * k["wound"] + s["jag"]
        front = 1.35 - 6.5 * hit                                  # how far down it has run
        down = np.clip((y - front) / .04, 0, 1)
        gap = np.clip((np.maximum(wide, .10) - d) / .03, 0, 1) * down
        rgb *= 1 - (side * down * np.clip((wide + .3 - d) / .03, 0, 1))[:, None]
        rings = s["rings"][s["which"]]                            # growth rings
        rgb += (gap * rings)[:, None] * c["heart"] * (.55 + .30 * ear.thump) * alive * sc.light
        # new bark, a lip on both sides of it
        lip = np.clip(1 - np.abs(d - wide - .13) / .15, 0, 1) ** .5 * side * down * min(1, hit / 2)
        rgb += lip[:, None] * c["bark"] * (.75 + .25 * ear.crack) * alive * sc.light
        # each note flushes outwards through the raw wood
        if h.note and hit > .5:
            s["flush"].append(0.0)
            s["flush"] = s["flush"][-4:]
        s["flush"] = [a + beats for a in s["flush"] if a < 1.4]
        for a in s["flush"]:
            m = np.clip((.17 - np.abs(d - a * 1.5)) / .04, 0, 1) * (gap > 0) * (1 - a / 1.5)
            rgb += m[:, None] * (.6 * c["sap"] + .4 * c["bang"]) * alive * sc.hero_light
        # the bang
        if hit < 5:
            flash = np.exp(-hit / .55)
            bolt = np.clip((.62 * np.exp(-hit / .9) + s["jag"] * .5 - d) / .04, 0, 1) * down
            rgb += bolt[:, None] * c["bang"] * flash
            fly = hit * 1.25 * np.exp(-hit * .16)
            chip = np.clip((.16 - np.abs((d - fly - s["lane"] * .9))) / .03, 0, 1) * (d > .4) * (hit > .12)
            rgb += chip[:, None] * c["bang"] * np.clip(1 - hit / 4.5, 0, 1)
        if warm:                                                  # the crown comes into leaf
            crown = (y > 1.0) & (d > 1.3)
            part = (s["grain"] * 7 + s["lane"] * 5 + ear.beats * .125) % 1
            rgb += (crown * s["tuft"] * (.45 + .55 * (part < h.level)))[:, None] * c["leaf"] * .8 * alive * sc.light
    f.light("crack", c["bang"], max(.2, 1 - hit / 4))
