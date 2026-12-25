"""A spot-the-difference puzzle, printed on a cube. The left and right halves are twins, folded along
a dark gutter: every shape on one is mirrored on the other. Except for one thing.

1. The difference is the bass. Each bass note picks one piece of the frame and gets it wrong: marker
   red on one side, while its twin on the other side stays plain paper white. It moves with every note.
2. The pictures are the drums: hard two-ink stamps, then twin pens drawing the outline, then hatching
   that pours out of the fold, then paper dolls clapping, then a cut sheet turning through a ball, paper
   white where the two overlap. Every eight bars is a new page.
3. The intro is a nearly blank page, one small matched pair at a time. The breakdown is a wet
   ink blot with torn edges. A bright dot walks round each half, and the left one falls out of step.
4. The first drop stamps a paper white gate with one post missing. A beat later the gate is gone and only
   the missing post stands there, in red. The second drop slaps one half, then the other. The third cuts
   the cube into alternate corners. From the second on one half is the negative of the other, and after the
   third the halves are strangers: two different pictures, with the red piece all they have in common.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, ball, inside, slab, turned

API = 1
SONG = {"title": "Similarities", "artist": "Waeys", "bpm": 172, "seconds": 242}
SWATCHES = {"paper": "#ffe9c4", "marker": "#ff1a08", "petrol": "#008c9e", "mustard": "#e09000",
            "plum": "#6a22c8", "wet": "#0b2f9c"}
KNOBS = {"difference": Knob(1.0, 0, 1.4), "picture": Knob(1.05, 0.1, 1.3)}
PADS = {"spot it": Pad("fire", "marker"), "negative": Pad("hold", "plum")}
# Which pictures follow each drop: 0 stamps, 1 pens, 2 hatching, 3 paper dolls, 4 sheet and ball
BOOK = ((2, 3, 2, 3), (0, 1, 3, 2), (4, 3, 0, 2, 1, 4), (4, 0, 3, 1, 2))
PAGES = (("petrol", "mustard"), ("plum", "petrol"), ("mustard", "plum"), ("petrol", "plum"))


def setup(cube):
    at = Place(cube)
    u, y, z = np.abs(at.x), at.y, at.z
    axis = np.abs(np.stack((at.x, y, z), 1)).argmin(axis=1)
    hi, front = (y > 0).astype(int), (z > 0).astype(int)
    # Big pieces of one half: 0-3 half posts, 4-7 half side rails, 8-11 stubs that meet at the fold
    piece = np.where(axis == 1, front * 2 + hi, np.where(axis == 2, 4 + hi * 2 + front, 8 + hi * 2 + front))
    # Finer cells for the stamps: every piece cut in two, and the four corners
    inner = np.where(axis == 1, np.abs(y) < 0.4, np.where(axis == 2, np.abs(z) < 0.4, u < 0.4)).astype(int)
    cell = np.where(at.corner, 24 + hi * 2 + front, piece * 2 + inner)
    # Six stamps, each a bold figure: which cells are ink one, and which are ink two
    def stamp(one, two):
        page = np.zeros((2, 28), np.float32)
        page[0, one], page[1, two] = 1, 1
        return page[:, cell]
    post = lambda i: [2 * i, 2 * i + 1]
    stamps = [
        stamp(post(0) + post(1) + [24, 26], post(6) + post(7)),                # back post, top rail
        stamp([24, 25, 26, 27, 0, 2, 4, 6], [17, 19, 21, 23]),                 # brackets and the fold
        stamp(post(2) + post(4) + post(5) + [25], post(1) + post(11)),          # an L and its hook
        stamp([1, 3, 5, 7, 9, 11, 13, 15], [24, 27]),                          # middles only
        stamp(post(8) + post(9) + post(10) + post(11), post(0) + post(3)),      # rungs, crossed posts
        stamp(post(2) + post(3) + post(6) + [27], post(4) + post(8)),           # front post, a step
    ]
    # A pen's way round one half: out from the fold, down, along, up and back
    way = np.full(cube.n, -9.0, np.float32)
    down, along = (1 - y) / 2, (1 - z) / 2
    for mask, start, part in (((axis == 0) & (hi == 1) & (front == 1), 0.0, u),
                              ((axis == 1) & (front == 1), 1.0, 2 * down),
                              ((axis == 2) & (hi == 0), 3.0, 2 * along),
                              ((axis == 1) & (front == 0), 5.0, 2 * (1 - down)),
                              ((axis == 0) & (hi == 1) & (front == 0), 7.0, 1 - u)):
        way[mask] = start + part[mask]
    mids = np.array([[np.median(v[piece == i]) for v in (u, y, z)] for i in range(12)])
    near = np.sqrt(sum(np.square(v[None] - mids[:, j:j + 1]) for j, v in enumerate((u, y, z)))).astype(np.float32)
    order = np.array([0, 7, 9, 3, 4, 10, 1, 6, 8, 2, 5, 11])  # a jump each time, never next door
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "u": u.astype(np.float32),
            "right": at.x > 0,
            "folded": np.abs(cube.xyz) * (1, 0, 0) + cube.xyz * (0, 1, 1),
            "odd": (at.x > 0) ^ (y > 0) ^ (z > 0), "piece": piece, "axis": axis, "stamps": np.array(stamps), "way": way,
            "near": near, "order": order, "gutter": np.exp(-np.square(u / 0.10)) * (axis == 0),
            "clock": 0.0, "found": 9.0, "from": 0, "marks": [], "count": 0, "lag": 0.0, "turned": 0.0}


def picture(s, page, beats, thump, crack, y, z):
    """One page of the puzzle on the folded cube, so both halves get the same. Two inks, 0 to 1.
    Where both inks are full they print as paper white."""
    u, axis = s["u"], s["axis"]
    if page == 0:  # stamps, a new one every two beats
        n = int(beats // 2)
        one, two = s["stamps"][n % 6]
        press = np.exp(-(beats % 2) / 1.1)
        return one * press, two * crack
    if page == 1:  # two pens on each half, half a lap apart, with long wet strokes
        behind = (beats - s["way"]) % 8
        other = (beats + 4 - s["way"]) % 8
        on = s["way"] > -1
        line = on * (behind < 1.5) * (1 - 0.55 * behind)
        dash = on * (other < 1.1) * (0.5 + 0.5 * thump)
        tip = on * ((behind < 0.16) | (other < 0.16))
        return np.maximum(line, tip), np.maximum(dash, tip)
    if page == 2:  # broad hatching pours out of the fold in jerks
        step = np.floor(beats) + min(1.0, 3 * (beats % 1))
        slope = (0.55 * u + 0.40 * y + 0.25 * z) * 1.5 - 0.25 * step
        return ((slope % 1.0) < 0.27) * (0.6 + 0.4 * thump), ((slope + 0.5) % 1.0 < 0.11) * 0.9
    if page == 4:  # a sheet turns a notch on every beat through a ball that rolls round the half
        notch = np.floor(beats) + min(1.0, 4 * (beats % 1))
        sheet = inside(slab(turned(s["folded"], pitch=notch * np.pi / 8, roll=0.5), 0.26))
        way = -notch * np.pi / 6
        round_ = inside(ball(s["folded"] - (0.95, 1.05 * np.sin(way), 1.05 * np.cos(way)), 0.85))
        return sheet * (0.55 + 0.45 * thump), round_ * (0.7 + 0.3 * crack)
    # paper dolls: posts reach from the waist while the rails clap shut at the fold
    who = int(beats // 1) % 2 == (z > 0)
    reach = 0.25 + 0.75 * np.exp(-(beats % 1) / 0.6)
    arms = (axis == 1) * who * (np.abs(y) < reach)
    hands = (axis == 0) * (u > 1 - 0.9 * crack - 0.1) + (axis == 2) * (np.abs(z) < 0.35) * 0.55
    return arms * 1.0, hands * (0.35 + 0.65 * crack)


def render(f, rgb):
    st, c, k, dt = f.state, f.colour, f.knob, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, y, z, right = s.ear, g.y, g.z, st["right"]
    if f.discontinuity:
        st["marks"].clear()
        st.update(found=9.0, lag=0.0)
    step = dt / s.span
    alive = min(1.0, 3 * f.energy)
    st["clock"] += step * (0 if f.freeze else 1)
    # Count beats as heard, with the fraction flowing between them
    st["turned"] = 0.0 if ear.beat else min(0.999, st["turned"] + step)
    beats = max(0, ear.beats - s._began) + st["turned"]
    storm, still = s.storm, 1 - s.drive
    book = BOOK[s.drops if s.drops < 4 else 2 + s.drops % 2]
    page = book[s.scene % len(book)]
    inks = PAGES[(s.scene + s.drops) % 4]
    turned_over = (s.drops >= 2 and s.scene % 2 == 0) or f.pad["negative"].held
    strangers = s.drops >= 3 and not turned_over
    busy = max(storm, 0.0)

    # --- the page: the same print on both halves, or a print and its negative -------------------
    if s.drive > 0.05:
        if not s.drops and storm < 0.5 and s.opened < 64:
            # Nearly blank: one matched pair a beat, and later a second pair answering it
            n = ear.beats
            one = (st["piece"] == st["order"][n // 2 % 12]) * ear.thump
            two = (g.corner & (st["piece"] % 4 == n % 4)) * ear.crack * (s.opened >= 32)
            level = 0.55
        else:
            one, two = picture(st, page, beats, ear.thump, ear.crack, y, z)
            level = 0.42 + 0.58 * busy
        one, two = one * 1.0, two * 1.0
        if turned_over:
            left = ~right
            full = np.maximum(one, two)
            one = np.where(left, 0.8 * (full < 0.12) * (g.post | g.corner) * (0.25 + 0.75 * ear.thump), one)
            two = np.where(left, 0, two)
        elif strangers:  # the left half has turned to another page, with the inks swapped
            other = picture(st, book[(s.scene + 2) % len(book)], beats + 1, ear.crack, ear.thump, y, z)
            one, two = np.where(right, one, other[1]), np.where(right, two, other[0])
        power = k["picture"] * alive * s.drive * level
        both = np.minimum(one, two)
        both = both * (both > 0.35)
        rgb += c[inks[0]] * ((one - both) * power)[:, None] + c[inks[1]] * ((two - both) * power)[:, None]
        rgb += c["paper"] * (both * power)[:, None]
        # The fold itself ticks with the snare: four short stitches
        rgb += c["paper"] * (st["gutter"] * ear.crack * 0.7 * s.drive * alive)[:, None]

    # --- the breakdown: a wet blot, folded. The left side dries later and later ---------------------
    st["lag"] = min(1.6, st["lag"] + 0.03 * step) if s.calm > 4 else st["lag"] * np.exp(-step)
    if still > 0.05:
        when = 0.11 * st["clock"] - np.where(right, 0.0, st["lag"])
        u = st["u"]
        blot = (np.sin(2.6 * u - 6 * when + 1.7 * y) + np.sin(2.9 * y + 3.1 * when - 2 * z)
                + np.sin(2.3 * z - 2.2 * when + 2.4 * u)) / 3
        wet = np.clip((blot - 0.40) * 14, 0, 1)
        rim = np.clip(1.5 - np.abs(blot - 0.40) / 0.05, 0, 1)
        soft = still * alive * (0.5 + 0.5 * ear.voice)
        rgb += c["wet"] * (wet * 0.60 * soft)[:, None] + c["plum"] * (wet * (y + 1) * 0.16 * soft)[:, None]
        rgb += c["petrol"] * (rim * 0.75 * soft)[:, None]
        # One dot walks each half. They set out together, and the left one drops behind
        lap = (st["clock"] / 2 - np.where(right, 0.0, 1.6 * st["lag"]) - st["way"]) % 8
        dot = (st["way"] > -1) * np.clip(1 - lap / 0.75, 0, 1) ** 1.5
        rgb *= (1 - (dot > 0.05) * still)[:, None]
        rgb += c["paper"] * (dot * still * alive)[:, None]

    # --- the drop: a stamp with one post missing, darkness, then that post alone in red ---------------
    gone, turn = s.since, (s.drops - 1) % 3
    alone = 1 if turn == 0 else 3  # the beat the red post arrives on
    if gone < alone + 1:
        missing = (g.quarter == (1, 3, 0)[turn]) & (g.post | g.corner)
        n, part = int(gone), gone % 1
        rgb *= 0
        if n < alone:
            if turn == 0:
                mine = (st["axis"] != 2) | g.corner
            else:
                half = right if turn == 1 else st["odd"]
                mine = half if n % 2 == 0 else ~half
            ink = c["marker"] * 1.2 if n == 1 else c["paper"]
            rgb += ink * (mine & ~missing)[:, None] * min(1.0, 2.6 * (1 - part))
        else:
            rgb += c["marker"] * (missing * 1.35)[:, None]

    # --- the hero: the one difference -------------------------------------------------------------------
    marks = st["marks"]
    if h.note and (not marks or marks[-1][3] > 0.45):
        st["count"] += 1
        n = st["count"]
        spot = int(st["order"][n * 5 % 12])
        marks.append([spot, n * 7 % 5 % 2 == 0, 0.0, 0.0])
        del marks[:-3]
    if f.pad["spot it"].pressed or marks and ear.beat and ear.beats % 16 == 12 and s.drive > 0.5:
        st["found"], st["from"] = 0.0, marks[-1][0] if marks else 0
    shown = min(1.0, k["difference"]) * alive * s.hero_light
    rgb *= (1 - 0.35 * h.shine * (gone > 4)) * s.light ** 2
    for m in marks:
        m[3] += step
        if not (h.on and m is marks[-1]):
            m[2] += step
        glow = np.exp(-m[2] / (0.35 if s.drive > 0.5 else 1.2))
        if glow < 0.03 or gone < alone + 1:
            continue
        where = st["piece"] == m[0]
        wrong, twin = where & (right == m[1]), where & (right != m[1])
        body = glow * (0.55 + 0.45 * h.level) * shown
        # Clear the paper under both, so the pair reads
        rgb[where] *= 1 - 0.9 * glow
        rgb[wrong] += c["marker"] * (1.35 * body * k["difference"])
        rgb[twin] += c["marker"] * (1.35 * body) if turned_over or strangers else c["paper"] * (0.45 * body)
    # Found it: the marker circles the spot, on the side that's wrong
    st["found"] += step
    if st["found"] < 3 and marks and gone > 4:
        ring = np.exp(-np.square((st["near"][st["from"]] - 0.9 * st["found"]) / 0.13))
        rgb += c["marker"] * (ring * (right == marks[-1][1]) * (1 - st["found"] / 3) * shown)[:, None]
    f.light("spot it", c["marker"], 0.2 + 0.8 * h.shine)
