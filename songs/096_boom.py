"""BOOM, as a comic book. Flat inks, fat halftone dots, black gutters, and drawings held for a
sixteenth of a beat at a time like cheap animation.

1. The BOOM is the bass: each note punches a jagged starburst out of a corner or a face. Yellow
   heart, black outline, red spikes, then it goes hollow and leaves a ring of dots.
2. The page: slanted panels with black gutters. Only one is printed, and the snare turns to the next.
3. The MC letters a caption along the top edge, one white block a syllable.
4. The fuse: before a drop a spark burns along seven edges and eats the line behind it. It reaches
   the last corner a beat early, the page goes black, and four stars spell B-O-O-M, a beat each.
5. Overprint: late in a chorus the inks come loose as flat sheets that turn through the cube and
   jump with the bass. Red on blue prints yellow. In the second drop there are three, and they mix
   the way ink does: blue, red and green where two cross, black where all three do.

The intro is an ink pen outlining an empty panel on one side while the opposite one is rubbed out;
after the first chorus it comes back in cyan and magenta. Between bangs two posts of the panel stand. Without the beat a stray spark hops about the
frame looking for the fuse, and before the second drop three do, and two fuses burn. The first drop is red, yellow and blue. In the
second the printing plates have slipped: every star is struck in cyan, magenta and yellow from
three places, one over the other. The end is dots of smoke, shrinking,
and two last sparks with nothing left to light.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, slab, turned

API = 1
SONG = {"title": "Boom (feat. Tonn Piper) (Original Mix)", "artist": "Andy C, Tonn Piper", "bpm": 174, "seconds": 242}
SWATCHES = {"yellow": "#ffd000", "red": "#ff1420", "blue": "#0050ff", "paper": "#fff2dc",
            "cyan": "#00c8ff", "magenta": "#ff0090", "green": "#00d838"}
KNOBS = {"boom": Knob(1.0, 0.3, 1.5), "dots": Knob(1.0, 0.0, 1.5)}
PADS = {"boom": Pad("fire", "yellow"), "plates": Pad("hold", "magenta")}

FUSE = (1, 0, 2, 3, 7, 6, 4, 5)  # every corner once, ending where the bomb is
FUSE_2 = (6, 4, 0, 2, 3, 1, 5)    # the other way round to the same bomb
SPELL = (5, 0, 6, 3)             # B, O, O, M: corners that never share an edge
HITS = (8, 3, 11, 4, 9, 6, 10, 1)  # faces and corners in turn


def setup(cube):
    rng, at = cube.rng, Place(cube)
    xyz = cube.xyz.astype(np.float32)
    faces = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]], np.float32) * 1.3
    stars = []  # how far out each light is, measured in spikes: one star is just a threshold on this
    for centre in np.concatenate((cube.corner_xyz, faces)):
        away = xyz - centre
        far = np.linalg.norm(away, axis=1)
        way = away / np.maximum(far, 1e-3)[:, None]
        points = rng.standard_normal((46, 3))
        points /= np.linalg.norm(points, axis=1)[:, None]
        spike = np.clip(((way @ points.T.astype(np.float32)).max(axis=1) - 0.80) / 0.19, 0, 1)
        stars.append((far / (0.58 + 0.62 * spike)).astype(np.float32))
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    along = np.take_along_axis(p, axis[:, None], 1)[:, 0]
    dot = np.abs((along * 5.5) % 1.0 - 0.5) * 2  # 0 in the middle of a printed dot, 1 between two
    pages = []
    for tilt_x, tilt_y, lean in ((0.15, -0.1, 0.35), (-0.25, 0.2, -0.4), (0.1, 0.3, 0.5)):
        a = at.x + 0.25 * at.z + lean * at.y - tilt_x
        b = at.y - 0.4 * lean * at.x - tilt_y
        d = at.z - 0.3 * at.x
        gutter = np.minimum(np.minimum(np.abs(a), np.abs(b)), np.abs(d)) > 0.07
        pages.append(((a > 0) * 1 + (b > 0) * 2 + (d > 0) * 4, gutter))
    high = [r for r in ((a, b) for a in range(8) for b in range(a + 1, 8) if a ^ b in (1, 2, 4))
            if cube.corner_xyz[r[0], 1] > 0 and cube.corner_xyz[r[1], 1] > 0]
    return {"boom": Hero("bass"), "mc": Hero("voice", 280, 1300), "score": Score(fade=False), "at": at, "stars": stars,
            "strays": Walkers(cube, 3), "trail": [], "hop": 0.0, "cut": {}, "small": cube.xyz.astype(np.float32), "sheets": np.zeros(3), "turning": np.zeros(3),
            "dot": dot.astype(np.float32), "pages": pages,
            "caption": [cube.route(*r) for r in high], "hits": [], "turn": 0, "panel": 0, "page": 0,
            "typed": 0, "line": 0, "fade": 0.0, "pen": 0.0, "smoke": 0.0, "wait": 9.0, "spell": 9, "clock": 0.0, "fused": 9.0}


def star(s, one, rgb, inks, power, slip):
    """One burst: heart, black outline, spikes, then hollow, then a ring of dots."""
    age = np.floor(one["age"] * 8) / 8  # held drawings
    r = one["size"] * (1 - np.exp(-(age + (0.40 if one["hold"] > 0.8 else 0.12)) * 5.5)) * one["growl"]
    hollow = one["size"] * np.clip((age - one["hold"]) / (one["life"] - 0.4 * one["hold"]) * 1.35, 0, 1)
    d = s["stars"][one["at"]]
    fade = np.clip(2.1 - 1.6 * age / one["life"], 0, 1) * power  # stays solid, the hole takes it away
    if slip:  # three plates, struck from slightly different places
        for k, ink in enumerate(inks):
            plate = s["stars"][(one["at"] + (0, 0, 4)[k]) % 8 if one["at"] < 8 else one["at"]]
            size = r * (0.80, 0.60, 0.50)[k]
            on = (plate < size) & (plate > hollow * (0.90, 0.70, 0.55)[k])
            if k == 0:
                on &= d > 0.62 * r  # cyan only shows as the spikes
            rgb[on] = rgb[on] * 0.2 + ink * fade
        return
    out = d < r * 1.06
    rgb[out] *= 0.12  # the ink outline knocks out whatever's under it
    heart = (d < 0.60 * r) & (d > hollow)
    spikes = (d > 0.70 * r) & (d < r) & (d > hollow)
    rgb[heart] += inks[0] * fade
    rgb[spikes] += inks[1] * fade
    ring = out & (d < hollow) & (d > hollow * 0.55) & (s["dot"] < 0.45 * fade)
    rgb[ring] += inks[1] * (0.45 * fade)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    s = st["score"].follow(f, st["boom"])
    boom, mc, ear, span = st["boom"], st["mc"], s.ear, s.span
    mc.hear(f.audio, ear, f.dt, span)
    beats = f.dt / span
    if f.discontinuity:
        st["hits"].clear()
        st["trail"].clear()
        st.update(spell=9, fused=9.0, typed=0, fade=0.0, turn=0)
    alive = min(1.0, 3 * f.energy)
    storm, dot, drive = s.storm, st["dot"], s.drive
    if s.drops and storm > 0.15 and s.calm < 10 and ear.drive > 0.5:  # a one-bar fill: come straight back in with the beat
        drive, storm = ear.drive, max(storm, 0.5)
    act = min(3, s.opened // 32)
    plates = f.pad["plates"].held
    second = s.drops >= 2 and storm > 0.3 or plates
    scene = s.scene % 4
    late = storm > 0.4 and s.scene % 6 >= 4
    sheets = plates or late or second and storm > 0.4 and scene == 1
    st["clock"] += beats
    st["wait"] += beats
    fusing = s.togo <= 16 and storm < 0.7

    st["fused"] = 0.0 if fusing else st["fused"] + beats
    hush = st["fused"] < 1  # nothing else is drawn from the fuse until the bang

    # --- the page: one printed panel at a time -------------------------------------
    if ear.snap:
        st["panel"] += 3  # to a panel that isn't next door
        if st["panel"] % 8 < 3:
            st["page"] += 1
    which, gutter = st["pages"][st["page"] % 3]
    here = (which == st["panel"] % 8) & gutter
    tone = 0.28 + 0.27 * ear.thump
    inks = (c["cyan"], c["magenta"], c["yellow"]) if second else (c["yellow"], c["red"], c["paper"])
    page_ink = (c["magenta"] if st["panel"] % 2 else c["cyan"]) if second else (c["red"] if st["panel"] % 4 == 3 else c["blue"])
    if drive > 0.3 and not hush and st["spell"] >= 4 and not sheets and (act >= 1 or s.drops):
        rgb[here & (dot < tone * f.knob["dots"])] += page_ink * (0.85 * alive)
        if storm > 0.4 and scene in (1, 3):  # and the panel across the page, solid ink
            there = (which == (st["panel"] + 7) % 8) & gutter
            rgb[there] += (c["yellow"] if second else c["red"]) * (0.45 + 0.35 * ear.thump)
        if storm > 0.4 and scene == 2:  # action lines: dashes rushing at the panel the snare chose
            aim = f.cube.corner_xyz[st["panel"] % 8]
            far = np.linalg.norm(f.cube.xyz - aim, axis=1)
            dash = ((far * 1.1 + st["clock"] * 0.5 + 0.5 * (g.lane > 0.5)) % 1.0 < 0.20) & (far > 0.8)
            rgb[dash] = c["paper"] * 0.55

        if storm > 0.4 and st["wait"] > 1.0:  # between two bangs the panel's own borders stand: two solid posts, corner to corner
            for q, ink in ((st["panel"] % 8, page_ink), (st["panel"] % 8 ^ 5, c["yellow"] if second else c["red"])):
                rgb[f.cube.route(q, q ^ 2)[0]] = ink * (0.70 + 0.20 * ear.thump)

    # --- overprint: loose sheets of ink that jump with the bass, drawn an eighth at a time -------
    if boom.note or ear.kick:
        st["turning"] += (0.42, -0.31, 0.36)
    st["turning"] += beats * np.array((0.07, -0.05, 0.06)) * (5 if plates else 1)
    st["sheets"] += (st["turning"] - st["sheets"]) * (1 - np.exp(-beats * 5))
    if plates or sheets and drive > 0.3 and st["spell"] >= 4 and not hush:  # the pad drops them in anywhere
        a, b, d = held = tuple(np.floor(st["sheets"] * 12) / 12)
        if st["cut"].get("at") != held:
            xyz = st["small"]
            st["cut"] = {"at": held, "by": [slab(turned(xyz, *way), 0.0) for way in (
                (a, 0.5 + 0.3 * a, 0.0, (0.35, -0.2, 0.2)), (b, 0.0, 1.1 + 0.4 * b, (-0.3, 0.3, 0.1)),
                (0.0, d, 0.7 * d + 0.8, (0.1, 0.1, -0.4)))]}
        thick = (0.24 if plates else 0.115 if second else 0.15) + 0.09 * boom.level
        one, two, three = (cut < thick for cut in st["cut"]["by"])
        ink = 0.55 + 0.25 * ear.thump
        if second:
            for where, name, level in ((one, "cyan", ink), (two, "magenta", ink), (three, "yellow", ink),
                                       (one & two, "blue", 1.0), (two & three, "red", 1.0), (one & three, "green", 0.9)):
                rgb[where] = c[name] * level
            rgb[one & two & three] = 0
        else:
            rgb[one] = c["red"] * ink
            rgb[two & (dot < 0.62)] = c["blue"]
            rgb[one & two] = c["yellow"]

    # --- the pen: outlines an empty panel, a side each beat, while the one opposite is rubbed out --------
    if storm < 0.6 and not hush and not fusing and s.drops < 2 and not plates:
        st["pen"] += beats
        for k, loop in enumerate((((0, 1), (1, 3), (3, 2), (2, 0)), ((4, 5), (5, 7), (7, 6), (6, 4)))):
            line = c[("cyan", "magenta")[k]] if s.drops else c["paper"]  # the plates start to slip
            now = (st["pen"] + 8 * k) % 16
            for i, (a, b) in enumerate(loop):
                idx, u = f.cube.route(a, b)
                done, gone = now - i, now - 4.3 - i
                rgb[idx[(u < done) & (u > gone)]] = line * ((0.60 if s.drops else 0.36 + 0.04 * act) * alive)
                rgb[idx[np.abs(u - done) < 0.08]] = c["paper"] * alive

    # --- smoke: what's left when the beat goes -----------------------------------------
    calm = (1 - drive) * alive * (s.calm > 1 and drive < 0.5)
    st["smoke"] += (calm - st["smoke"]) * (1 - np.exp(-beats / 3))
    if st["smoke"] > 0.02 and not hush:
        puff = np.sin(2.6 * g.x + 0.12 * st["clock"]) + np.sin(3.1 * g.y - 0.20 * st["clock"]) + np.sin(2.3 * g.z + 1.0)
        size = np.clip(0.30 * puff - 0.12, 0, 0.6)
        rgb[dot < size] += c["cyan" if s.drops >= 2 else "blue"] * ((0.8 if s.drops >= 2 else 0.5) * st["smoke"])

    # --- stray sparks, hopping about for a fuse to light --------------------------------------------
    if s.calm > 4 and drive < 0.5 and storm < 0.5 and not fusing and not hush:
        st["hop"] += beats
        if st["hop"] >= 0.25:
            st["hop"] %= 0.25
            st["strays"].move(np.array((0.125, 0.10, 0.15)))
            gaps = [np.square(st["small"] - at.astype(np.float32)).sum(axis=1) for at in st["strays"].at]
            st["trail"] = [gaps] + st["trail"][:4]
        for j in range((1, 3, 2)[min(s.drops, 2)]):
            for k, gaps in reversed(list(enumerate(st["trail"]))):
                size = (0.17 + 0.10 * ear.crack if k == 0 else 0.13 - 0.018 * k) * (1.5 if s.drops >= 2 else 1)
                tail = c[("cyan", "magenta", "yellow")[j]] if s.drops else c["red" if k > 2 else "yellow"]
                rgb[gaps[j] < size * size] = (c["paper"] if k == 0 else tail) * alive
    elif drive > 0.5 or fusing:
        st["trail"].clear()

    # --- the fuse --------------------------------------------------------------------------
    if fusing:
        paths = ((FUSE, "cyan"), (FUSE_2, "magenta")) if s.drops else ((FUSE, "red"),)
        for path, cord in paths:
            burnt = (16 - s.togo) / 15 * (len(path) - 1)
            for i in range(len(path) - 1):
                idx, u = f.cube.route(path[i], path[i + 1])
                left = i + u - burnt
                rgb[idx[(left > 0) & (u * 9 % 1 < 0.6)]] = c[cord] * 0.40
                rgb[idx[np.abs(left) < 0.07]] = c["paper"]
                spit = (left < 0) & (left > -0.45) & (dot[idx] < 0.5 * (1 + left / 0.45))
                rgb[idx[spit]] = c["yellow"] * 0.9
        # the bomb it's leading to swells as it gets close
        near = np.clip(1 - s.togo / 16, 0, 1)
        bomb = st["stars"][FUSE[-1]]
        rgb[(bomb < 0.25 + 0.45 * near) & (bomb > 0.15 + 0.35 * near)] = c["red"] * (0.4 + 0.6 * ear.thump)

    # --- the BOOM -----------------------------------------------------------------------------
    def hit(at, size, life, hold=0.4):
        st["hits"] = st["hits"][-3:] + [{"at": at, "size": size, "life": life, "hold": hold, "age": 0.0, "growl": 1.0}]
        st["wait"] = 0.0

    if s.drop or f.pad["boom"].pressed:
        st["hits"].clear()
        st["spell"], st["smoke"] = 1, 0.0
        hit(SPELL[0], 3.2 if second or s.drops >= 2 else 2.75, 1.9, 0.9)
    elif st["spell"] < 4:
        if st["wait"] >= 0.98:
            hit(SPELL[st["spell"]], 2.8 + 0.3 * st["spell"], 1.9 if st["spell"] < 3 else 3.0, 0.9)
            st["spell"] += 1
    elif drive > 0.3 and not hush and (boom.note and st["wait"] > (0.9 if storm > 0.4 else 1.9)
                                         or storm > 0.4 and (ear.kick or ear.beat and boom.on) and st["wait"] > 1.8):
        st["turn"] += 1
        big = storm > 0.4
        spot = SPELL[st["turn"] % 4] if scene == 3 or not big else HITS[st["turn"] % 8]
        hit(spot, (1.48 + 0.42 * boom.pitch) if big else 0.75 + 0.25 * act, 1.7 if big else 0.9, 0.7 if big else 0.4)
        if late and spot < 8:  # and an echo from the far corner
            hit(7 - spot, 1.3, 1.2)
    for one in st["hits"]:
        one["age"] += beats
        if one["hold"] < 0.8:  # a held bass note growls in the spikes
            one["growl"] = 0.84 + 0.22 * boom.level
    st["hits"] = [one for one in st["hits"] if one["age"] < one["life"] * 1.07]
    for one in st["hits"]:
        star(st, one, rgb, inks, f.knob["boom"] * min(1.0, alive + 0.2), second)

    # The last beat before the drop is black: the fuse has gone in
    if s.togo < 1:
        rgb *= 0
    # --- the caption: the MC, a white block a syllable ------------------------------------------
    if mc.note and st["spell"] >= 4:
        if st["typed"] >= 7 or st["fade"] < 0.1:
            st["typed"], st["line"] = 0, st["line"] + 1
        st["typed"] += 1
        st["fade"] = 1.0
    st["fade"] *= np.exp(-beats / 3)
    if st["fade"] > 0.05 and s.togo > 8:
        idx, u = st["caption"][st["line"] % 4]
        cell = (u - 0.1) / 0.8 * 7
        ink = (cell > 0) & (cell < st["typed"]) & (cell % 1 < 0.68)
        rgb[idx] *= 0.15
        rgb[idx[ink]] += c["paper"] * (min(1.0, 1.4 * st["fade"]) * alive * (0.75 if storm > 0.4 else 1))
    np.clip(rgb, 0, 1, out=rgb)
