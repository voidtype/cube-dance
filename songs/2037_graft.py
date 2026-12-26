"""Grafting fruit trees. The posts are plain grey rootstocks. One is sliced through with a slanting silver
cut and its top slides away; a brighter twig comes down and is slotted on, and white tape goes round the
join turn by turn, one turn a beat. The join glows, takes, and the new colour runs up. Every eight bars
another post gets its better top half.

A breakdown strips it back to four grey stumps and a knife line looking for its place. At the drop all four
cuts flash at once and each tree fruits differently out along the top of the cube: plum in fat ovals, quince
in a few big lumps, cherry in pairs, lime in thin slices, all from the same grey feet. The lead ripens one
tree per note. From the second drop on, the tops are swapped to the next foot with every scene.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Upgrade - Original Mix", "artist": "Case & Point", "bpm": 128.0, "seconds": 371}
SWATCHES = {"root": "#5d6670", "blade": "#dff2ff", "tape": "#fff6e8", "plum": "#8a1cff", "quince": "#ffc400",
            "cherry": "#ff0a2a", "lime": "#7dff00"}
KNOBS = {"roots": Knob(0.35, 0.1, 0.8), "fruit": Knob(1.0, 0.3, 1.3)}
PADS = {"graft": Pad("fire", "blade")}
KINDS = ("plum", "quince", "cherry", "lime")
ORDER = (0, 1, 3, 2)  # which post is worked on next
TURNS = 8


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T
    legs = np.abs(x) > 0.95
    legs &= np.abs(z) > 0.95
    top = y > 0.95
    use = np.flatnonzero(legs | top)
    x, y, z, legs, top = (v[use] for v in (x, y, z, legs, top))
    lx, lz = (np.abs(x) - 1.15) / 0.18, (np.abs(z) - 1.15) / 0.18  # across a post, -1 to 1
    cut = np.where(legs, y + 0.17 * lx - 0.10 * lz, 9.0)  # metres above the slanting cut
    wrap = (y + 0.42) / 0.105 - np.arctan2(lz, lx) / (2 * np.pi)
    wrap = np.where(legs, wrap, 99.0)
    out = 1.3 - np.minimum(np.abs(x), np.abs(z))  # along a top edge, from its post to halfway
    sap = np.where(legs, y + 1.3, 2.35 + out)
    # fruit: where along the sap each kind sits, all with hard sides
    s = sap - 1.3
    fruit = np.stack([
        np.abs(s % 0.52 - 0.26) < 0.15,
        np.abs(s % 0.95 - 0.55) < 0.25,
        (np.abs(s % 0.62 - 0.16) < 0.06) | (np.abs(s % 0.62 - 0.38) < 0.06),
        s % 0.20 < 0.085,
    ])
    return {"hero": Hero("stab", 260, 1500), "score": Score(), "idx": use, "q": at.quarter[use], "y": y, "legs": legs, "cut": cut,
            "wrap": wrap, "sap": sap.astype(np.float32), "fruit": fruit, "grain": at.grain[use],
            "cell": np.floor(sap / 0.26).astype(int), "work": 0.0, "done": 0, "ripe": np.zeros(4), "nod": 0.0,
            "slam": 99.0, "next": 0, "grown": np.zeros(4), "flash": np.zeros(4), "knife": 0.0, "sapped": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = max(0.85, min(1.0, 4 * f.energy))  # in silence the stumps still stand there, and the knife still looks
    if f.discontinuity:
        st.update(work=0.0, done=0, slam=99.0)
        st["grown"][:], st["ripe"][:], st["flash"][:] = 0, 0, 0
    if s.drop or f.pad["graft"].pressed:
        st["slam"], st["work"], st["done"] = 0.0, 0.0, 4
        st["grown"][:], st["flash"][:], st["ripe"][:] = 0.15, 1.0, 1.0
    st["slam"] += beats
    st["nod"] = 1.0 if ear.beat else st["nod"] * np.exp(-beats / 0.38)
    st["ripe"] *= np.exp(-beats / 0.55)
    st["flash"] *= np.exp(-beats / 0.8)
    storm = s.storm > 0.45
    calm = s.calm > 3
    if calm and st["done"]:
        st["done"], st["work"] = 0, 0.0  # everything is cut back to the stump
        st["flash"][:] = 0.6
    if h.note:
        st["next"] = (st["next"] + 1) % 4
        st["ripe"][ORDER[st["next"]]] = 1.0

    # who stands on which foot
    shift = int(s.scene) if s.drops >= 2 and storm else 0
    if s.drops >= 2 and storm and shift != st.get("shift", 0):
        st["flash"][:] = 1.0
        st["grown"][:] = 0.15
    st["shift"] = shift

    # --- the work on one post, a step at a time over 32 beats --------------------------------
    busy = -1
    if not storm and not calm and s.drive > 0.4 and st["done"] < 4:
        busy = ORDER[st["done"]]
        st["work"] += beats
        if st["work"] >= 32:
            st["done"] += 1
            st["work"] = 0.0
    w = st["work"]
    good = [ORDER[i] for i in range(st["done"])]
    for i in range(4):
        goal = 4.0 if storm else 3.0 if i in good else 0.0
        st["grown"][i] += (goal - st["grown"][i]) * (1 - np.exp(-beats / (0.9 if storm else 2.5)))

    q, y, cut, sap, legs = st["q"], st["y"], st["cut"], st["sap"], st["legs"]
    out = np.zeros((len(q), 3), np.float32)
    below, line = cut < -0.05, np.abs(cut) < 0.05
    # --- the grey feet, always there, with the kick going up them -------------------------------
    st["sapped"] = 0.0 if ear.beat else st["sapped"] + beats
    pulse = np.abs(sap - 1.35 * st["sapped"]) < 0.13
    feet = legs * below * (0.18 + 0.82 * (st["grain"] > 0.5)) * f.knob["roots"]
    feet = feet + legs * below * pulse * 0.45 * s.drive
    if s.opened < 32 and not s.drops and not calm and not storm:  # just the one to begin with
        feet = feet * (q == ORDER[0])
    out += c["root"] * (feet * alive * (0.75 + 0.25 * s.drive))[:, None]

    press = float(np.clip(1 - s.togo / 16, 0, 1)) if s.calm > 4 else 0.0
    if calm:
        # the knife goes round the stumps, slower than the beat, then all four wait open
        st["knife"] += beats / 4
        here = ((q == int(st["knife"]) % 4) | (press > 0.3)) & (np.abs(cut - 0.35 * (1 - press) * np.sin(1.57 * st["knife"])) < 0.05)
        out += c["blade"] * (here * (0.35 + 0.5 * press + 0.3 * h.shine) * alive)[:, None]
        # and a slow drop of sap still climbs the stump it's at
        climb = legs * below * (q == int(st["knife"]) % 4) * (np.abs(y + 1.3 - 1.35 * (st["knife"] % 1.0)) < 0.12)
        out += c["tape"] * (climb * 0.6 * (1 - press) * alive)[:, None]
        wound = np.minimum(TURNS, TURNS * press)
        out += c["tape"] * ((st["wrap"] > 0) * (st["wrap"] < wound) * (st["wrap"] % 1 < 0.5) * 0.45 * alive * (press > 0))[:, None]
    if busy >= 0:
        me = legs & (q == busy)
        kind = c[KINDS[busy]]
        above = me & (cut > 0.05)
        if w < 12:  # whole and grey, then the top slides off upwards along the cut
            gone = max(0.0, w - 4) ** 2 * 0.05
            out += c["root"] * (above * (cut > 0.05 + gone) * f.knob["roots"] * alive)[:, None]
            slice_ = 1.0 if 4 <= w < 5 else 0.55 if w >= 5 else 0.0
            out += c["blade"] * (me * line * slice_ * alive)[:, None]
        else:  # the twig comes down in steps and sits on the cut
            left = 1.3 * (1 - min(1.0, (np.floor(w - 12) + min(1.0, 4 * (w % 1.0))) / 4))
            twig = above * (cut > left + 0.05) * (cut < left + 0.75)
            glow = 0.45 + 0.3 * st["ripe"].max()
            if w > 24:  # it takes, and the colour runs on up
                run = (w - 24) / 8 * 1.5
                twig = np.maximum(twig, above * (cut < 0.75 + run))
            out += kind * (twig * glow * alive)[:, None]
            turns = np.floor(np.clip(w - 15, 0, TURNS)) + min(1.0, 3 * (w % 1.0)) * (16 <= w < 15 + TURNS)
            tape = me * (st["wrap"] > 0) * (st["wrap"] < turns) * (st["wrap"] % 1 < 0.55)
            out = out * (1 - 0.85 * tape)[:, None] + c["tape"] * (tape * (0.6 if w < 24 else 0.25) * alive)[:, None]
            if w > 24:
                out += kind * (me * (np.abs(cut) < 0.25) * 0.8 * (0.5 + 0.5 * st["nod"]) * alive)[:, None]
    rgb[st["idx"]] += out * s.light

    # --- the fruit, last and brightest --------------------------------------------------------
    crop = np.zeros_like(out)
    for i in range(4):
        if st["grown"][i] < 0.1 or calm:
            continue
        k = (i + shift) % 4
        kind = c[KINDS[k]]
        on = (q == i) & (cut > 0.05) & (sap < 1.3 + st["grown"][i])
        hang = st["fruit"][k]
        # single fruits light up in turn on the beat, and the whole tree on its note
        pick = (st["cell"] + ear.beats + i) % 4 == 0
        amount = 0.42 + 0.28 * pick * st["nod"] + 0.58 * st["ripe"][i]
        amount = amount * (1.0 if storm else 0.55)
        tip = np.abs(sap - 1.3 - st["grown"][i]) < 0.10
        crop += kind * (on * hang * amount * alive * f.knob["fruit"])[:, None]
        if st["grown"][i] < 3.6 and storm:
            crop += c["tape"] * ((q == i) * tip * 0.8 * alive)[:, None]
        band = (q == i) & legs & line
        crop += c["blade"] * (band * (0.25 + 0.75 * st["flash"][i]) * alive)[:, None]
    if st["slam"] < 2:  # four cuts at once: the light leaves along the slant, both ways
        edge = np.abs(np.abs(cut) - 1.1 * st["slam"]) < 0.10
        crop += c["blade"] * (edge * legs * (1 - st["slam"] / 2))[:, None]
    rgb[st["idx"]] += crop * s.hero_light
    f.light("graft", c["blade"], 0.3 + 0.7 * st["nod"])
